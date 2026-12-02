"""Kaggle-only bounded public asset acquisition; never load a checkpoint/model."""
import argparse
import fcntl
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

from eval_common import budget, kaggle_only, read, sha256, write


def reserve(stream, asset, amount, cap):
    """Reserve the full body ceiling BEFORE a request; failures keep the charge."""
    stream.seek(0)
    used, previous = 0, '0' * 64
    for line in stream:
        record = json.loads(line)
        digest = record.pop('entry_sha256')
        if record['previous_sha256'] != previous or hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest() != digest:
            raise RuntimeError('Corrupt weight ledger; restore private restart, never delete it')
        used += record['reserved_payload_bytes']
        previous = digest
    if used + amount > cap:
        raise RuntimeError('Cumulative weight payload reservation cap exhausted; preserve ledger/partial files')
    record = dict(asset=asset, reserved_payload_bytes=amount, previous_sha256=previous,
                  time_ns=time.time_ns())
    record['entry_sha256'] = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    stream.seek(0, 2)
    stream.write(json.dumps(record, sort_keys=True) + '\n')
    stream.flush()
    os.fsync(stream.fileno())
    return used + amount


def acquire(run):
    pins = read(run / 'base-pins.json')
    cfg = read(run / 'model-download.json')
    cache = run.parent.parent / 'cache'
    model = cache / 'model'
    ledger_path = cache / 'weight-download-ledger.jsonl'
    marker = cache / 'weight-download-initialized.json'
    if marker.exists() and not ledger_path.exists():
        raise RuntimeError('Missing weight ledger; recover restart instead of resetting budget')
    if not marker.exists() and (ledger_path.exists() or model.exists()):
        # A recovered cache may predate this downloader: hash verification below
        # still permits reuse, but never invent a zero-transfer download history.
        if not ledger_path.exists():
            if not all((model / rel).is_file() and sha256(model / rel) == digest for rel, digest in pins['assets'].items()):
                raise RuntimeError('Untracked/incomplete preexisting model cache; preserve and inspect it')
    if set(cfg['asset_bytes']) != set(pins['assets']):
        raise ValueError('Asset size/hash contract differs')
    if pins['model_repo'] != 'desh2608/icefall-surt-libricss-dprnn-zipformer' or pins['model_revision'] != '5413ea7aac8d667d36127260ce5fa54253d74270':
        raise ValueError('Only the unchanged official 1A model revision is authorized')
    ledger_mode = 'a+' if ledger_path.exists() else 'x+'
    with ledger_path.open(ledger_mode) as ledger:
        fcntl.flock(ledger, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not marker.exists():
            write(marker, dict(scope=cfg['scope'], prior_acquisition_bytes=None,
                               policy='reservations retained after failure; no automatic retry/range resume'))
        begin = time.monotonic()
        downloaded, reused, received = 0, 0, 0
        for rel, digest in pins['assets'].items():
            target = model / rel
            if target.exists():
                if sha256(target) != digest:
                    raise RuntimeError('Existing target hash mismatch; refusing overwrite: ' + rel)
                reused += 1
                continue
            remaining = cfg['invocation_seconds'] - (time.monotonic() - begin)
            if remaining <= 0:
                raise TimeoutError('Weight download wall time cap reached')
            size = cfg['asset_bytes'][rel]
            budget(run, size + 4096)
            reserved = reserve(ledger, rel, size + 1, cfg['cumulative_payload_reservation_bytes'])
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + f'.partial-{time.time_ns()}')
            # Only the permanent public resolve URL is constructed; redirects,
            # cookies, headers and exception URLs are never stored or printed.
            url = f'https://huggingface.co/{pins["model_repo"]}/resolve/{pins["model_revision"]}/{rel}'
            count = 0
            with urllib.request.urlopen(url, timeout=min(cfg['request_timeout_seconds'], remaining)) as response, partial.open('xb') as output:
                while True:
                    if time.monotonic() - begin > cfg['invocation_seconds']:
                        raise TimeoutError('Weight download wall time cap reached')
                    block = response.read(min(1024 * 1024, size + 1 - count))
                    if not block:
                        break
                    count += len(block)
                    received += len(block)
                    if count > size:
                        raise RuntimeError('Response exceeds pinned asset byte count: ' + rel)
                    output.write(block)
                output.flush()
                os.fsync(output.fileno())
            if count != size or sha256(partial) != digest:
                raise RuntimeError('Downloaded size/SHA256 mismatch; partial evidence retained: ' + rel)
            os.link(partial, target)  # fail rather than overwrite any existing file
            partial.unlink()  # verified bytes now have their permanent cache name
            downloaded += 1
            print(f'Verified {rel}: {count} bytes; cumulative reserved payload={reserved}')
        report = run / f'model-download-{time.time_ns()}.json'
        write(report, dict(downloaded=downloaded, reused=reused, received_payload_bytes=received,
              model_directory=str(model), model_revision=pins['model_revision'],
              assets_sha256=pins['assets'], ledger_sha256=sha256(ledger_path),
              download_config_sha256=sha256(run / 'model-download.json'),
              ledger=str(ledger_path), wall_seconds=time.monotonic() - begin,
              accounting='full payload size+1 reserved before each request, including failures; excludes HTTP/TLS overhead',
              dataset_network_bytes=0))
        print(f'Official assets ready: {downloaded} downloaded, {reused} reused; {model}; report: {report}')


def main():
    kaggle_only()
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    try:
        acquire(args.run)
    except Exception as error:
        # Some urllib exceptions contain signed redirect URLs: retain only type
        # and a public-safe error category, never their repr/traceback.
        safe = str(error) if isinstance(error, (RuntimeError, TimeoutError)) else 'Network/filesystem/contract failure; cache and ledger preserved'
        write(args.run / f'model-download-failure-{time.time_ns()}.json',
              dict(error_type=type(error).__name__, reason=safe, http_status=getattr(error, 'code', None)))
        raise SystemExit(f'Model download failed ({type(error).__name__}): {safe}') from None


if __name__ == '__main__':
    main()
