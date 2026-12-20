#!/usr/bin/env bash
# Optional, post-selection, local CPU audit of registered renders.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ "${1:-}" == "--offline" ]]; then
    export PORTRAIT_OFFLINE=1
    shift
fi
if [[ "$#" != 0 ]]; then
    printf '%s\n' 'Usage: bash scripts/check_identity.sh [--offline]' >&2
    exit 2
fi
if [[ "${PORTRAIT_OFFLINE:-0}" == 1 ]]; then
    export UV_OFFLINE=1
fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ ! -x .tools/independent/bin/python ]]; then
    uv venv .tools/independent --python .venv/bin/python
fi
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
export CMAKE_ARGS="-DDLIB_USE_CUDA=OFF -DUSE_AVX_INSTRUCTIONS=ON" UV_CONCURRENT_BUILDS=1
uv pip install --python .tools/independent/bin/python --default-index https://pypi.org/simple --require-hashes -r requirements-check.lock
.tools/independent/bin/python -u -m scripts.independent_weights
export PORTRAIT_OFFLINE=1
.tools/independent/bin/python -u -m scripts.independent_identity
.tools/independent/bin/python -u -m scripts.independent_report
