#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
  echo '此发行包面向 Linux x86_64。' >&2
  exit 1
fi
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS="${PORTRAIT_BLAS_THREADS:-1}"
export OMP_NUM_THREADS="${PORTRAIT_OMP_THREADS:-6}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
mkdir -p assets configs/annotations configs/optical-targets
for arg in "$@"; do
  if [[ "$arg" == --offline ]]; then export PORTRAIT_OFFLINE=1; fi
done
if [[ "${PORTRAIT_OFFLINE:-0}" == 1 ]]; then export UV_OFFLINE=1; fi
export PATH="$PWD/.tools/uv/bin:$PATH"
ensure_uv() {
  if command -v uv >/dev/null; then return; fi
  if [[ "${UV_OFFLINE:-0}" == 1 ]]; then
    echo '缺少 uv 或已准备的环境。请先联网运行 bash run_pipeline.sh --setup。' >&2
    exit 1
  fi
  if ! command -v python3 >/dev/null || ! python3 -m venv .tools/uv; then
    echo '请安装 python3 和 python3-venv，或预先安装 uv。详见 README.md。' >&2
    exit 1
  fi
  .tools/uv/bin/python -m pip install --disable-pip-version-check 'uv==0.12.1'
}
if [[ ! -x .venv/bin/python ]]; then
  ensure_uv
  uv venv --python 3.11 .venv
fi
if ! cmp -s requirements.lock .venv/.portrait-lock || ! cmp -s requirements-iris.txt .venv/.portrait-iris-lock; then
  ensure_uv
  uv pip install --python .venv/bin/python -r requirements.lock -r requirements-iris.txt
  cp requirements.lock .venv/.portrait-lock
  cp requirements-iris.txt .venv/.portrait-iris-lock
fi
exec .venv/bin/python -u -m scripts.engine "$@"
