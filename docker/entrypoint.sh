#!/usr/bin/env bash
set -euo pipefail

cmd="${1:-repl}"
if [[ $# -gt 0 ]]; then
  shift
fi

case "${cmd}" in
  generate)
    exec python generate_signals.py "$@"
    ;;
  train)
    exec python train.py "$@"
    ;;
  visualize|viz)
    exec python analysis/visualize_data.py "$@"
    ;;
  shell|bash)
    exec /bin/bash "$@"
    ;;
  repl)
    exec /bin/bash
    ;;
  *)
    exec "${cmd}" "$@"
    ;;
esac


