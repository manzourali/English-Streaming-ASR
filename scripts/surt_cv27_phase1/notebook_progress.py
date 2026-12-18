"""Launch the staged training process and display progress from the notebook kernel."""
from collections import deque
from html import escape
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

from IPython.display import HTML, display


def run_with_progress(launch_file):
    job = json.loads(launch_file.read_text())
    out = Path(job["out"])
    log = out / job["log"]
    env = dict(os.environ, **job["environment"])
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE"):
        env.pop(key, None)
    if log.exists():
        raise RuntimeError("Run the staging cell again for a new attempt. The previous log is preserved.")
    print("Training log", log, flush=True)
    try:
        view = display(HTML("<b>Starting the pinned trainer...</b>"), display_id=True)
    except Exception:
        view = None
        print("Using text progress only.", flush=True)
    started = time.monotonic()
    tail = deque(maxlen=18)
    status, metrics, update = "Starting trainer", "Waiting for baseline validation", ""
    percent, last_text, last_panel = 0., 0., 0.
    with log.open("xb") as writer, log.open("rb") as reader:
        proc = subprocess.Popen(job["argv"], cwd=job["project"], env=env, stdin=subprocess.DEVNULL,
                                stdout=writer, stderr=subprocess.STDOUT, start_new_session=True, umask=0o077)
        pending = b""
        try:
            while True:
                finished = proc.poll() is not None
                chunk = pending + reader.read()
                lines = chunk.split(b"\n")
                pending = lines.pop()
                if finished and pending:
                    lines.append(pending)
                for raw in lines:
                    line = raw.decode("utf-8", "replace").strip()
                    tail.append(line)
                    progress = re.search(r"\] ([0-9.]+)% \| step (\d+)/(\d+) \| (.+)", line)
                    if progress:
                        percent = float(progress[1])
                        update = f"Step {progress[2]} / {progress[3]} | {progress[4]}"
                        status = "Training"
                    elif line.startswith(("Verified inputs", "Verifying ", "Checking the clip cache", "Restoring ",
                                          "Free storage", "Validating step", "Baseline reproduced", "Step ",
                                          "Strict reload", "Exporting ", "Output collapse", "Stopped after",
                                          "Status ", "Private recovery", "Share only", "Fbank |", "Batch probe |",
                                          "Batch plan |", "Train monitor |")):
                        if line.startswith("Step "):
                            metrics = line
                        status = line
                        print(line, flush=True)
                now = time.monotonic()
                elapsed = time.strftime("%H:%M:%S", time.gmtime(now-started))
                if finished or now-last_panel >= 3:
                    if view is not None:
                        panel = HTML(
                            f"<div style='padding:8px;font:14px/1.6 sans-serif'><b>{escape(status)}</b>"
                            f"<br><progress style='width:75%;height:20px' max='100' value='{percent}'></progress>"
                            f" <b>{percent:.1f}%</b> | elapsed {elapsed}"
                            f"<br>{escape(update)}<br>{escape(metrics)}</div>")
                        try:
                            view.update(panel)
                        except Exception:
                            view = None
                            print("Switched to text progress. Training continues.", flush=True)
                    last_panel = now
                if finished or now-last_text >= (45 if view is not None else 15):
                    print(f"[{elapsed}] {percent:.1f}% | {status} | {update}", flush=True)
                    last_text = now
                if finished:
                    break
                time.sleep(1)
        except BaseException:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            raise
    print(f"Training exit {proc.returncode} | {log}", flush=True)
    if proc.returncode:
        print("\n".join(tail), flush=True)
        raise subprocess.CalledProcessError(proc.returncode, job["argv"])
    return out
