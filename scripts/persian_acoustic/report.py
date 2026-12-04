"""Evidence summaries; never equate finite English logits with Persian ASR."""
from pathlib import Path
import time

from common import ROOT, read, sha256, verify, verify_seal, write


def report(run):
    verify(run)
    summary = dict(run=str(run), repository=read(run / "repository.json"),
                   dataset=read(ROOT / "configs/surt_pilot/pilot-v1.json")["source"],
                   alignment_backend=read(run / "config.json")["alignment"], stages={},
                   actual_persian_recognition="not established; no Persian text loss or WER calculated",
                   full_generation_user_approval_required=True)
    lines = ["# Persian acoustic feasibility — observed run evidence", "",
             f"Run: `{run.name}`", "", "No adaptation. Original English checkpoint/tokenizer.\n"]
    for name in ("audit", "acquisition", "alignment", "simulation", "inference", "calibration", "production", "full-inference"):
        path = run / f"{name}-completed.json"
        if path.exists():
            observed = read(path)
            verify_seal(run, observed["files"])
            summary["stages"][name] = {k: v for k, v in observed.items() if k != "files"}
            lines.extend([f"## {name}", "", f"Status: {observed['status']}; receipt: `{path.name}`.", ""])
        else:
            summary["stages"][name] = dict(status="not passed / not executed to completion")
            lines.extend([f"## {name}", "", "No successful completion receipt. Inspect retained failure/status files.", ""])
    if (run / "alignment-completed.json").exists():
        a = read(run / "alignment-completed.json")
        lines += [f"Aligned {a['aligned_clips']} clips / {a['speakers']} speakers; rejected {a['failed_clips']}; "
                  f"unique source duration {a['unique_source_seconds']:.3f}s.", ""]
    if (run / "production-completed.json").exists():
        p = read(run / "production-completed.json")
        lines += [f"Mixture duration {p['total_mixture_seconds'] / 3600:.4f} hours; "
                  f"{p['unique_source_clips']} unique source clips, {p['source_placements']} placements.", "",
                  "| Target timeline overlap | Measured timeline overlap | Mixture seconds | Meetings |",
                  "| --- | --- | --- | --- |"]
        for target, group in p["overlap_distribution"].items():
            lines.append(f"| {float(target):.0%} | {group['realized_overlap_timeline_ratio']:.2%} | {group['mixture_seconds']:.3f} | {group['meetings']} |")
        lines += ["", f"All target errors within configured tolerance: {p['overlap_targets_supported']}.", ""]
    lines += ["## Interpretation", "", "Successful acoustic feature extraction, valid feature masks and finite CTC/joint outputs are separate technical findings. "
              "They do not demonstrate Persian recognition. Feature masks cannot be compared to source waveforms as separation estimates. "
              "Consecutive tensor-window statistics describe numerical behavior; live incremental streaming, state parity and recognition quality are untested here.", "",
              "Activity is the union of aligned word intervals per speaker. D2/T is simultaneous activity over the mixture timeline. "
              "D2/A divides overlap time by total speaker activity A; 2D2/A counts both active speakers in two-speaker overlap. "
              "Utterance-extent overlap is reported separately. Target and measured ratios are never interchangeable.", ""]
    stem = f"report-{time.time_ns()}"
    write(run / f"{stem}.json", summary)
    (run / f"{stem}.md").write_text("\n".join(lines))
    print(f"Observed report: {run / (stem + '.md')}")


def bundle(run):
    """Small PRIVATE review ZIP; full production audio stays in its run tree."""
    verify(run)
    import zipfile
    files = [p for p in run.glob("*.json") if p.is_file()]
    for folder in ("acquisition", "alignment", "inference", "calibration", "production", "full-inference"):
        # Aggregate report only, not the original CV27 rows or the full corpus.
        path = run / folder / "report.json"
        if path.is_file():
            files.append(path)
    if (run / "inference").is_dir():
        files.extend((run / "inference").glob("meeting-*.json"))
    if (run / "smoke").is_dir():
        files.extend(p for p in (run / "smoke").glob("*") if p.is_file())
        if (run / "simulation-completed.json").exists():
            gate = read(run / "simulation-completed.json")
            verify_seal(run, gate["files"])
            selected = (run / gate["meeting"]).resolve()
            if not selected.is_relative_to((run / "smoke").resolve()):
                raise ValueError("Selected smoke meeting escapes smoke directory")
            # Include only the selected audio, plus all small trial summaries.
            if selected.parent != run / "smoke":
                files.extend(p for p in selected.parent.glob("*") if p.is_file())
    if sum(p.stat().st_size for p in files) > 32 * 1024**2:
        raise ValueError("Private review bundle exceeds 32MiB cap")
    target = run / f"review-PRIVATE-{time.time_ns()}.zip"
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(set(files)):
            archive.write(path, str(path.relative_to(run)))
    write(target.with_suffix(".index.json"), dict(archive=target.name, sha256=sha256(target),
         bytes=target.stat().st_size, private=True, restart_bundle=False,
         excludes="weights, model cache, original CV27 audio, production audio, environment; seals may reference files outside this review subset"))
    print(f"Private review bundle: {target}; not a restart or dataset export")
