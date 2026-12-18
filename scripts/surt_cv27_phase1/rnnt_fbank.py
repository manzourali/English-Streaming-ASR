"""Private, unpadded FP32 features for fixed clean CV27 train and validation audio."""
import hashlib
import math
import os
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from corpus import DATASET, PREFIX
from fit import Frontend
from phase_common import CFG, atomic, read, sha, verify, write


def available(out, budget):
    # The filesystem may advertise more space than the notebook output quota.
    used = 0
    for root, _, names in os.walk("/kaggle/working"):
        for name in names:
            path = Path(root, name)
            if not path.is_symlink() and path.is_file():
                used += path.stat().st_size
    return min(shutil.disk_usage(out).free, budget - used)


def frames(row):
    rate = row["source_rate"]
    samples = (row["decoded_frames"] * 16000 + rate - 1) // rate
    return (samples + 80) // 160


class CachedFrontend:
    def __init__(self, root, index, options):
        self.options = options
        self.index = index
        self.data = np.memmap(root / "features.f32", mode="r", dtype="<f4").reshape(-1, 80)

    def batch(self, records):
        spans = [self.index[r["source_id"]] for r in records]
        xs = [torch.from_numpy(self.data[i:i+n].copy()) for i, n in spans]
        x = pad_sequence(xs, batch_first=True, padding_value=math.log(1e-10)).to("cuda")
        lengths = torch.tensor([n for _, n in spans], device="cuda")
        return x, lengths


def from_archive(archive, wanted, scratch):
    print("Fbank | verifying CV27 and reading selected MP3s in bounded scratch space", flush=True)
    verify(archive, DATASET["archive_sha256"])
    pending = set(wanted)
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            path = Path(member.name.removeprefix("./"))
            if path.parent.as_posix() != f"{PREFIX}/clips" or path.name not in pending:
                continue
            if not member.isfile() or not 0 < member.size <= CFG["data"]["max_clip_bytes"]:
                raise ValueError("Invalid selected audio member")
            dest = scratch / path.name
            with source.extractfile(member) as blob, dest.open("xb") as sink:
                shutil.copyfileobj(blob, sink)
            yield wanted[path.name]
            dest.unlink()
            pending.remove(path.name)
            if not pending:
                return
    raise ValueError("Missing selected audio in CV27 archive")


def compare(live, cached, rows):
    # Compare identical inputs, including padding. Measure warm local reads separately from creation.
    batches = [rows[i:i+3] for i in range(0, len(rows), 3)]
    elapsed = {"live": 0., "cached": 0.}
    for i, batch in enumerate(batches):
        values = {}
        for label in (("live", "cached") if i % 2 else ("cached", "live")):
            torch.cuda.synchronize()
            start = time.perf_counter()
            values[label] = (live if label == "live" else cached).batch(batch)
            torch.cuda.synchronize()
            elapsed[label] += time.perf_counter() - start
        if not all(torch.equal(x, y) for x, y in zip(values["live"], values["cached"], strict=True)):
            raise ValueError("Cached Fbank differs from the original frontend")
    print(f"Fbank | exact parity on {len(rows)} clips | live {elapsed['live']:.3f}s | cached {elapsed['cached']:.3f}s",
          flush=True)
    return dict(exact_clips=len(rows), seconds=elapsed)


def build(args, root, wanted, train, contract, count):
    root.mkdir()
    parent = args.rnnt if args.rnnt.is_dir() else args.rnnt.parent
    clips = next((p for p in (parent / "PRIVATE-clips", args.clips)
                  if p.is_dir() and all((p / name).is_file() for name in wanted)), None)
    index, sample = {}, []
    digest = hashlib.sha256()
    deadline = time.monotonic() + CFG["data"]["preparation_seconds"]
    with TemporaryDirectory(dir=root) as tmp:
        scratch = Path(tmp)
        origin = clips or scratch
        live = Frontend(origin)
        stream = wanted.values() if clips else from_archive(args.archive, wanted, scratch)

        def save(sink):
            for row in stream:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Feature preparation exceeded its time budget")
                name = row["source_id"]
                # Use the pinned decoder, waveform hash, resampler and Kaldifeat frontend.
                x, lengths = live.batch([row])
                n = lengths.item()
                if n != frames(row) or x.shape != (1, n, 80) or x.dtype != torch.float32:
                    raise ValueError("Unexpected FP32 feature shape")
                index[name] = [sink.tell() // 320, n]
                data = x[0].cpu().numpy().astype("<f4", copy=False).tobytes()
                digest.update(data)
                sink.write(data)
                if name in train and len(sample) < count:
                    sample.append(row)
                    shutil.copyfile(origin / name, scratch / ("sample-" + name))
                if len(index) % 1000 == 0 or len(index) == len(wanted):
                    print(f"Fbank | {len(index)}/{len(wanted)} clips | {sink.tell()/2**30:.2f} GiB", flush=True)

        atomic(root / "features.f32", save)
        if len(sample) != count:
            raise ValueError("Insufficient cache verification clips")
        for r in sample:
            (scratch / ("sample-" + r["source_id"])).rename(scratch / r["source_id"])
        probe = compare(Frontend(scratch), CachedFrontend(root, index, live.options), sample)
    write(root / "index.json", index)
    return dict(contract=contract, index_sha256=sha(root / "index.json"), data_sha256=digest.hexdigest(),
                parity=probe, source="existing_clips" if clips else "mounted_archive")


def prepare(args, train, validation, report):
    start = time.monotonic()
    spec, identity = report["policy"], report["identity"]
    cfg = spec["fbank"]
    wanted = {r["source_id"]: r for r in [*train, *validation]}
    if (len(wanted) != len(train) + len(validation) or any(Path(k).name != k or not k.endswith(".mp3") for k in wanted)
            or identity["archive_sha256"] != DATASET["archive_sha256"]):
        raise ValueError("Unexpected frozen audio identity")
    options = Frontend(args.clips).options
    contract = {k: identity[k] for k in ("project_sha", "versions", "archive_sha256", "train_sha256",
                                        "validation_sha256", "frozen_sha256", "tokenizer_sha256")}
    contract.update(format="unpadded-f32le-80-v1", feature_options=options)
    root = args.cache or args.out / "PRIVATE-fbank"
    needed = sum(frames(row) for row in wanted.values()) * 320
    free = available(args.out, cfg["working_budget_bytes"])
    reserve = spec["min_free_bytes"] + (0 if args.cache else needed + 128 * 2**20)
    print(f"Fbank | {free/2**30:.2f} GiB available | {reserve/2**30:.2f} GiB required including reserve", flush=True)
    if free < reserve:
        raise OSError("Use a fresh session with private mounted inputs. Previous files are preserved.")
    if args.cache:
        if not args.cache_sha256:
            raise ValueError("Set FBANK_SHA256 from the original report's fbank.ready_sha256")
        metadata = read(verify(root / "ready.json", args.cache_sha256))
        if metadata["contract"] != contract:
            raise ValueError("Cache manifest, feature or runtime mismatch")
    else:
        metadata = build(args, root, wanted, {r["source_id"] for r in train}, contract, cfg["check_train_clips"])
    verify(root / "features.f32", metadata["data_sha256"])
    index = read(verify(root / "index.json", metadata["index_sha256"]))
    offset = 0
    for name, (i, n) in index.items():
        if i != offset or n != frames(wanted[name]) or n <= 0:
            raise ValueError("Invalid Fbank span")
        offset += n
    if set(index) != set(wanted) or offset * 320 != needed or (root / "features.f32").stat().st_size != needed:
        raise ValueError("Incomplete feature cache")
    if not args.cache:
        write(root / "ready.json", metadata)
    remaining = available(args.out, cfg["working_budget_bytes"])
    report["fbank"] = dict(reused=bool(args.cache), clips=len(index), data_bytes=needed, free_bytes_after=remaining,
                           ready_sha256=sha(root / "ready.json"), data_sha256=metadata["data_sha256"],
                           preparation_seconds=time.monotonic()-start, original_build_probe=metadata["parity"])
    print(f"Fbank | verified {root} | ready SHA-256 {report['fbank']['ready_sha256']}", flush=True)
    if remaining < spec["min_free_bytes"]:
        raise OSError("Insufficient storage after feature preparation")
    return root, CachedFrontend(root, index, options)
