#!/usr/bin/env bash
set -euo pipefail
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
cd -- "$repo_dir"
if [[ $# -eq 0 ]]; then set -- neuroscience; fi
if [[ -z ${EUREKA_PYTHON:-} ]] && command -v eurekabench >/dev/null 2>&1; then
  exec eurekabench build "$@"
fi
runtime_python=${EUREKA_PYTHON:-"$HOME/miniconda3/envs/eureka-env/bin/python"}
if [[ ! -x "$runtime_python" ]]; then
  runtime_python=$(command -v python3)
fi
export PATH="$(dirname -- "$runtime_python"):$PATH"
exec "$runtime_python" -m eurekabench.launch build "$@"
