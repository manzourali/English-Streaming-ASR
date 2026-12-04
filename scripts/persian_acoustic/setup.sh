#!/usr/bin/env bash
# Kaggle only. Base ML stack is never installed or changed by this script.
set -euo pipefail
test -d /kaggle/working
test "$(python -c 'import sys; print(sys.version.split()[0])')" = 3.12.10
python "$PROJECT/scripts/surt_base/dependencies.py" --report "$RUN/logs/base-before-$(date -u +%s)-$$.json"
python -m pip check
export PIP_DISABLE_PIP_VERSION_CHECK=1
if [ ! -d "$ACOUSTIC/simulation-overlay" ]; then
  # Never upgrade Torch/torchaudio/k2/Lhotse to satisfy upstream install_requires.
  if [ ! -d "$ACOUSTIC/fastmss-source/.git" ]; then
    test ! -e "$ACOUSTIC/fastmss-source"
    git clone --filter=blob:none --no-checkout https://github.com/popcornell/FastMSS.git "$ACOUSTIC/fastmss-source"
    git -C "$ACOUSTIC/fastmss-source" fetch --no-tags origin 43cdb64fe9ffd2b1b844009ab8ad7eaf7cd1fd80
    git -C "$ACOUSTIC/fastmss-source" checkout --detach 43cdb64fe9ffd2b1b844009ab8ad7eaf7cd1fd80
  fi
  test "$(git -C "$ACOUSTIC/fastmss-source" rev-parse HEAD)" = 43cdb64fe9ffd2b1b844009ab8ad7eaf7cd1fd80
  python -m pip install --no-deps --no-build-isolation --target "$ACOUSTIC/simulation-overlay" \
    -r "$PROJECT/configs/persian_acoustic/requirements-simulation.txt" "$ACOUSTIC/fastmss-source"
fi
if ! python -c 'import pyroomacoustics,importlib.metadata as m; assert m.version("pyroomacoustics")=="0.8.6"'; then
  # A failed native build can be retried without deleting the overlay, source,
  # data cache or any previous run. Existing protected packages are inherited.
  CMAKE_BUILD_PARALLEL_LEVEL=1 python -m pip install --no-deps --no-build-isolation \
    --target "$ACOUSTIC/simulation-overlay" -r "$PROJECT/configs/persian_acoustic/requirements-native.txt"
fi
if [ ! -x "$ALIGN_ENV/bin/python" ]; then
  python -m venv --system-site-packages "$ALIGN_ENV"
fi
# A nested venv inherits the interpreter's BASE installation, not the packages
# in the parent SURT venv. Append that exact venv's site-packages explicitly;
# child-local alignment packages retain precedence. Repair existing envs too.
python - "$ALIGN_ENV" <<'PY'
import json, pathlib, subprocess, sys, sysconfig
base_site = pathlib.Path(sysconfig.get_path('purelib')).resolve()
if sys.prefix == sys.base_prefix:
    raise RuntimeError('Activate the pinned SURT venv before linking alignment dependencies')
child_python = pathlib.Path(sys.argv[1]) / 'bin/python'
child = json.loads(subprocess.check_output([str(child_python), '-I', '-c',
    'import json,sys,sysconfig; print(json.dumps(dict(prefix=sys.prefix,site=sysconfig.get_path("purelib"),version=list(sys.version_info[:3]))))'], text=True))
if child['version'] != [3, 12, 10] or pathlib.Path(child['prefix']).resolve() == pathlib.Path(sys.prefix).resolve():
    raise RuntimeError('Expected a separate Python 3.12.10 alignment venv')
link = pathlib.Path(child['site']) / 'surt_base_site_packages.pth'
content = str(base_site) + '\n'
if link.exists() and link.read_text() != content:
    raise RuntimeError('Existing SURT site-packages link differs; preserve and inspect it')
if not link.exists():
    with link.open('x') as stream:
        stream.write(content)
print(f'Alignment dependency link verified: {link} -> {base_site}')
PY
if ! "$ALIGN_ENV/bin/python" -c 'import transformers,tokenizers,safetensors,huggingface_hub; assert transformers.__version__=="4.44.2" and tokenizers.__version__=="0.19.1" and safetensors.__version__=="0.4.5" and huggingface_hub.__version__=="0.24.7"'; then
  "$ALIGN_ENV/bin/python" -m pip install --no-deps -r "$PROJECT/configs/persian_acoustic/requirements-alignment.txt"
fi
# Both package graphs must be consistent. Do not waive errors or install with -U.
"$ALIGN_ENV/bin/python" -m pip check
"$ALIGN_ENV/bin/python" "$PROJECT/scripts/surt_base/dependencies.py" --report "$RUN/logs/alignment-inherits-base-$(date -u +%s)-$$.json"
python "$PROJECT/scripts/surt_base/dependencies.py" --report "$RUN/logs/base-after-$(date -u +%s)-$$.json"
python -m pip check
python -m pip freeze > "$RUN/logs/simulation-freeze-$(date -u +%s)-$$.txt"
"$ALIGN_ENV/bin/python" -m pip freeze > "$RUN/logs/alignment-freeze-$(date -u +%s)-$$.txt"
python "$PROJECT/scripts/persian_acoustic/run.py" audit "$RUN"
