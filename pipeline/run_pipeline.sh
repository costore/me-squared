#!/usr/bin/env bash
set -eu -o pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export OPENBLAS_NUM_THREADS="${PORTRAIT_BLAS_THREADS:-1}"
export OMP_NUM_THREADS="${PORTRAIT_OMP_THREADS:-6}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
for arg in "$@"; do
  if [[ "$arg" == --offline ]]; then export PORTRAIT_OFFLINE=1; fi
done
if [[ "${PORTRAIT_OFFLINE:-0}" == 1 ]]; then export UV_OFFLINE=1; fi
if [[ ! -x .venv/bin/python ]]; then
  uv venv --python 3.11 .venv
fi
if [[ ! -f .venv/.portrait-lock ]] || ! cmp -s requirements.lock .venv/.portrait-lock; then
  uv pip install --python .venv/bin/python -r requirements.lock
  cp requirements.lock .venv/.portrait-lock
fi
if [[ ! -f .venv/.portrait-iris-lock ]] || ! cmp -s requirements-iris.txt .venv/.portrait-iris-lock; then
  uv pip install --python .venv/bin/python -r requirements-iris.txt
  cp requirements-iris.txt .venv/.portrait-iris-lock
fi
exec .venv/bin/python -u -m scripts.engine "$@"
