"""Refresh or check the deterministic source snapshot in notebook 16."""

import argparse
import base64
import hashlib
import io
import json
import re
import textwrap
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT.parent / "notebooks/16_persian_surt_tokenizer_kaggle.ipynb"


def snapshot():
    paths = [ROOT / "README.md", ROOT / "requirements.txt", *ROOT.glob("configs/*.yaml"),
             *ROOT.glob("scripts/*.py"), *ROOT.glob("tests/test_*.py")]
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as bundle:
        for path in sorted(paths):
            member = zipfile.ZipInfo(path.relative_to(ROOT.parent).as_posix())
            bundle.writestr(member, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    return payload.getvalue()


def refresh():
    payload = snapshot()
    content = NOTEBOOK.read_text(encoding="utf-8")
    notebook = json.loads(content)
    cell = next(cell for cell in notebook["cells"] if cell.get("id") == "embedded-source")
    source = "".join(cell["source"])
    chunks = textwrap.wrap(base64.b64encode(payload).decode("ascii"), 100)
    encoded = "SOURCE_BASE64 = (\n" + "\n".join(f'    "{chunk}"' for chunk in chunks) + "\n)"
    source, digest_count = re.subn(r'^SOURCE_SHA256 = ".*"$',
                                   f'SOURCE_SHA256 = "{hashlib.sha256(payload).hexdigest()}"',
                                   source, flags=re.M)
    source, data_count = re.subn(r'^SOURCE_BASE64 = (?:"[^"\n]*"|\([\s\S]*?^\))',
                                 encoded, source, flags=re.M)
    if (digest_count, data_count) != (1, 1):
        raise SystemExit("Notebook source markers missing or ambiguous.")
    cell["source"] = source.splitlines(keepends=True)
    return json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--stdout", action="store_true")
    args = parser.parse_args()
    updated = refresh()
    if args.check:
        if json.loads(NOTEBOOK.read_text(encoding="utf-8")) != json.loads(updated):
            raise SystemExit("Notebook source is out of sync.")
    elif args.stdout:
        print(updated, end="")
    else:
        NOTEBOOK.write_text(updated, encoding="utf-8")


if __name__ == "__main__":
    main()
