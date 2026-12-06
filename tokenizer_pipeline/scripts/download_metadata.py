"""Acquire the complete official CV27 Persian train.tsv from a bounded prefix."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import signal
import tarfile
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

import requests

from common import (
    DEFAULT_OUTPUT, RECEIPT, TRANSCRIPTS, PipelineError, config, read_json,
    sha256, stage, write_json, write_text,
)

BASE = "https://mozilladatacollective.com/api"
SECRET_NAME = "Persian_ASR_SURT"
CONTROL_LIMIT = 1024 * 1024
TRANSIENT = {408, 429, 500, 502, 503, 504}
ATTEMPTS = 4
MAX_WAIT = 30


class HttpError(PipelineError):
    def __init__(self, label, status):
        self.status = status
        super().__init__(f"{label} returned HTTP {status}.")


def kaggle_key():
    try:
        from kaggle_secrets import UserSecretsClient

        key = UserSecretsClient().get_secret(SECRET_NAME)
    except Exception:
        raise PipelineError(
            f"Enable the Kaggle Secret {SECRET_NAME} for this private notebook "
            "and check that the notebook has Internet access."
        ) from None
    return clean_key(key, f"Kaggle Secret {SECRET_NAME}")


def clean_key(key, source):
    if isinstance(key, str):
        key = key.replace("\u200d", "").strip()
    if not key or not isinstance(key, str) or any(not 33 <= ord(char) <= 126 for char in key):
        raise PipelineError(f"{source} is empty or invalid.")
    return key


def local_key(path):
    try:
        name, separator, key = path.read_text(encoding="utf-8").strip().partition("=")
    except (OSError, UnicodeError):
        raise PipelineError("Cannot read the private local config. Use configs/.env with MDC_API_KEY set.") from None
    if separator != "=" or name != "MDC_API_KEY":
        raise PipelineError("Private local config must contain a single MDC_API_KEY assignment.")
    return clean_key(key, "MDC_API_KEY in the local config")


def request(session, method, url, label, consume, *, log, headers=None, reserve=None):
    for attempt in range(ATTEMPTS):
        delay = 2 ** attempt
        if reserve is not None:
            reserve()
        try:
            with session.request(method, url, headers=headers, stream=True,
                                 timeout=(10, 30), allow_redirects=False) as response:
                if response.status_code not in TRANSIENT:
                    return consume(response)
                reason = f"HTTP {response.status_code}"
                retry_after = response.headers.get("Retry-After")
                if retry_after and retry_after.isdecimal():
                    delay = max(delay, int(retry_after))
                elif retry_after:
                    try:
                        deadline = parsedate_to_datetime(retry_after)
                        if deadline.tzinfo is None:
                            deadline = deadline.replace(tzinfo=timezone.utc)
                        remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
                        delay = max(delay, int(remaining) + 1)
                    except (TypeError, ValueError, OverflowError):
                        if response.status_code == 429:
                            raise HttpError(label, 429) from None
                elif response.status_code == 429 and method == "POST":
                    raise HttpError(label, 429)
        except (requests.RequestException, OSError) as exc:
            reason = type(exc).__name__
        if attempt + 1 == ATTEMPTS or delay > MAX_WAIT:
            raise PipelineError(f"{label} stopped after {attempt + 1} attempt(s): {reason}.") from None
        log.warning("%s retry %s in %ss (%s)", label, attempt + 1, delay, reason)
        time.sleep(delay)


def json_response(response, label):
    if response.status_code != 200:
        raise HttpError(label, response.status_code)
    data = bytearray()
    for chunk in response.iter_content(16384):
        if len(data) + len(chunk) > CONTROL_LIMIT:
            raise PipelineError(f"{label} exceeded the control-response size limit.")
        data.extend(chunk)
    try:
        parsed = json.loads(data)
    except (ValueError, UnicodeError):
        raise PipelineError(f"{label} did not return valid JSON.") from None
    if not isinstance(parsed, dict):
        raise PipelineError(f"{label} did not return an object.")
    return parsed


def verify_fields(document, expected, label):
    for field, value in expected.items():
        if str(document.get(field)) != str(value):
            raise PipelineError(f"{label} field {field} differs from the pinned CV27 release.")


class RangePrefix:
    """Sequential signed-URL stream with a hard reservation limit across retries."""

    def __init__(self, session, url, size, limits, log):
        self.session = session
        self.url = url
        self.size = size
        self.limits = limits
        self.log = log
        self.position = 0
        self.buffer = b""
        self.reserved = 0
        self.received = 0

    def read(self, size):
        if size < 0:
            raise PipelineError("Unbounded archive reads are not allowed.")
        if size == 0:
            return b""
        data = bytearray()
        while len(data) < size:
            if not self.buffer:
                if len(data) >= 2:
                    break
                self.buffer = self.fetch()
            take = min(size - len(data), len(self.buffer))
            data.extend(self.buffer[:take])
            self.buffer = self.buffer[take:]
        return bytes(data)

    def fetch(self):
        amount = min(self.limits["range_bytes"],
                     self.limits["max_reserved_bytes"] - self.reserved)
        if amount <= 0:
            raise PipelineError("Compressed prefix limit reached before the full train.tsv.")
        start = self.position
        end = start + amount - 1
        if end >= self.size - 1:
            raise PipelineError("The prefix request would reach the end of the audio archive.")

        def reserve():
            if self.reserved + amount > self.limits["max_reserved_bytes"]:
                raise PipelineError("Compressed prefix retry would exceed the download limit.")
            self.reserved += amount

        def consume(response):
            if response.status_code != 206:
                raise HttpError("Archive range (body skipped)", response.status_code)
            if (response.headers.get("Content-Range") != f"bytes {start}-{end}/{self.size}"
                    or response.headers.get("Content-Length") != str(amount)
                    or response.headers.get("Content-Encoding", "identity").lower() != "identity"):
                raise PipelineError("Archive range headers do not match the request. Body skipped.")
            data = bytearray()
            for chunk in response.iter_content(16384):
                self.received += len(chunk)
                if len(data) + len(chunk) > amount:
                    raise PipelineError("Archive range returned more bytes than declared.")
                data.extend(chunk)
            if len(data) != amount:
                raise OSError("Truncated archive range")
            return bytes(data)

        result = request(self.session, "GET", self.url, "Archive range", consume,
                         log=self.log, reserve=reserve,
                         headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
        self.position += amount
        return result


class ExpandedPrefix:
    def __init__(self, stream, limit):
        self.stream = stream
        self.remaining = limit

    def read(self, size):
        if not 0 <= size <= self.remaining:
            raise PipelineError("Expanded tar prefix limit reached before the full train.tsv.")
        data = self.stream.read(size)
        self.remaining -= len(data)
        return data


def extract_metadata(prefix, dataset, expanded_limit):
    member_path = PurePosixPath(dataset["release"], dataset["locale"], dataset["member"])
    try:
        with gzip.GzipFile(fileobj=prefix) as expanded:
            with tarfile.open(fileobj=ExpandedPrefix(expanded, expanded_limit), mode="r|",
                              bufsize=512) as archive:
                for member in archive:
                    path = PurePosixPath(member.name)
                    is_audio = path.suffix.lower() in {".mp3", ".wav", ".flac", ".ogg", ".m4a"}
                    if is_audio or ("clips" in path.parts and not member.isdir()):
                        raise PipelineError("An audio member precedes train.tsv. Stopped at its header.")
                    if path != member_path:
                        continue
                    if not member.isfile() or member.size != dataset["member_bytes"]:
                        raise PipelineError("The train.tsv member type or length differs from Phase 1 evidence.")
                    with archive.extractfile(member) as stream:
                        data = stream.read()
                    if hashlib.sha256(data).hexdigest() != dataset["member_sha256"]:
                        raise PipelineError("train.tsv SHA-256 differs from the complete Phase 1 source.")
                    return data
    except (tarfile.TarError, OSError, EOFError):
        raise PipelineError("Invalid or truncated gzip/tar metadata prefix.") from None
    raise PipelineError("The pinned train.tsv member was not found in the tar prefix.")


def extract_sentences(data, dataset):
    try:
        transcript_column = dataset["transcript_column"]
        text = data.decode("utf-8-sig", errors="strict")
        reader = csv.reader(io.StringIO(text, newline=""), delimiter="\t",
                            quoting=csv.QUOTE_NONE, strict=True)
        headers = next(reader, [])
        required = {transcript_column, "locale", "sentence_id", "path", "client_id"}
        if len(set(headers)) != len(headers) or not required.issubset(headers):
            raise PipelineError("train.tsv header lacks unique official clip TSV columns.")
        sentence_idx, locale_idx = headers.index(transcript_column), headers.index("locale")
        rows = []
        for number, row in enumerate(reader, 2):
            if len(row) != len(headers) or row[locale_idx] != dataset["locale"]:
                raise PipelineError(f"Unexpected TSV structure or locale at row {number}.")
            rows.append(row[sentence_idx])
    except (UnicodeError, csv.Error):
        raise PipelineError("train.tsv is not a valid UTF-8 TSV.") from None
    if len(rows) != dataset["expected_records"]:
        raise PipelineError(f"Expected {dataset['expected_records']} train rows, parsed {len(rows)}.")
    return headers, rows


def acquire(out, log, *, local_config=None):
    cfg = config()
    dataset = cfg["dataset"]
    if (out / TRANSCRIPTS).exists():
        if not (out / RECEIPT).is_file():
            raise PipelineError("Text checkpoint has no receipt; preserve it and start a new attempt.")
        saved = read_json(out / RECEIPT)
        if (saved.get("status") == "success" and saved.get("dataset") == dataset
                and saved.get("transcripts_sha256") == sha256(out / TRANSCRIPTS)):
            log.info("Reusing verified text-only acquisition checkpoint.")
            return saved["records"]
        raise PipelineError("Text checkpoint or receipt differs from its pin; preserve the attempt and investigate.")
    status = {"dataset": dataset, "status": "failed",
              "step": "local_config" if local_config is not None else "kaggle_secret", "records": 0,
              "limits": cfg["acquisition"], "requests_version": requests.__version__}
    commit_file = out / ".work/project-commit.txt"
    if commit_file.is_file():
        commit = commit_file.read_text(encoding="ascii").strip()
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise PipelineError("Missing pinned project revision in the run provenance.")
        status["project_commit"] = commit
    snapshot_file = out / ".work/source-snapshot-sha256.txt"
    if snapshot_file.is_file():
        snapshot = snapshot_file.read_text(encoding="ascii").strip()
        if not re.fullmatch(r"[0-9a-f]{64}", snapshot):
            raise PipelineError("Invalid source snapshot hash in the run provenance.")
        status["source_snapshot_sha256"] = snapshot

    def expire(_signum, _frame):
        raise PipelineError("Acquisition time limit reached; no full archive was read.")

    previous_handler = signal.signal(signal.SIGALRM, expire)
    signal.alarm(cfg["acquisition"]["wall_seconds"])
    try:
        key = local_key(local_config) if local_config is not None else kaggle_key()
        with requests.Session() as session:
            session.trust_env = False
            endpoint = f"{BASE}/datasets/{dataset['id']}"

            def get_json(method, url, label, headers=None):
                return request(session, method, url, label,
                               lambda response: json_response(response, label),
                               log=log, headers=headers)

            status["step"] = "catalog"
            details = get_json("GET", endpoint, "MDC dataset details")
            verify_fields(details, {
                "id": dataset["id"], "name": dataset["name"], "locale": dataset["locale"],
                "filename": dataset["filename"], "sizeBytes": dataset["archive_bytes"],
                "checksum": dataset["archive_sha256"],
            }, "MDC catalog")
            status["catalog_http_status"] = 200
            status["step"] = "download_authorization"
            link = get_json("POST", f"{endpoint}/download", "MDC download authorization",
                            {"Authorization": f"Bearer {key}"})
            verify_fields(link, {"filename": dataset["filename"],
                                 "sizeBytes": dataset["archive_bytes"],
                                 "checksum": dataset["archive_sha256"]}, "MDC download response")
            status["download_authorization_http_status"] = 200
            url = link.get("downloadUrl")
            parsed = urlsplit(url) if isinstance(url, str) else None
            if (parsed is None or parsed.scheme != "https" or not parsed.hostname
                    or parsed.username or parsed.password):
                raise PipelineError("MDC did not return a valid HTTPS storage URL.")
            status["step"] = "metadata_prefix"
            prefix = RangePrefix(session, url, dataset["archive_bytes"], cfg["acquisition"], log)
            try:
                data = extract_metadata(prefix, dataset, cfg["acquisition"]["max_expanded_bytes"])
            finally:
                status.update(compressed_bytes_received=prefix.received,
                              compressed_bytes_reserved=prefix.reserved)
            status["step"] = "tsv_schema"
            headers, rows = extract_sentences(data, dataset)
        write_text(out / TRANSCRIPTS, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        status.update(status="success", step="complete", records=len(rows),
                      member=f"{dataset['release']}/{dataset['locale']}/{dataset['member']}",
                      tsv_columns=headers, transcript_column=dataset["transcript_column"],
                      transcripts_sha256=sha256(out / TRANSCRIPTS),
                      archive_sha256_scope="reported by MDC, not computed over the archive",
                      method="authorized MDC archive Range prefix, stops at complete train.tsv")
        log.info("Verified train.tsv | rows=%s | compressed bytes received=%s",
                 len(rows), status["compressed_bytes_received"])
        return len(rows)
    except PipelineError as exc:
        status["error"] = str(exc)
        if isinstance(exc, HttpError):
            status["http_status"] = exc.status
        raise
    except Exception as exc:
        status["error"] = type(exc).__name__
        raise PipelineError(f"Metadata acquisition failed at {status['step']}: {type(exc).__name__}.") from None
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)
        status["retrieved_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(out / RECEIPT, status)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--local-config", type=Path)
    args = parser.parse_args(argv)
    out = args.out.resolve()
    return stage(out, "download_metadata", lambda log: acquire(out, log, local_config=args.local_config))


if __name__ == "__main__":
    try:
        main()
    except PipelineError as exc:
        raise SystemExit(1) from exc
