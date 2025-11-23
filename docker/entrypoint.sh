#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 0 && "$1" == -* ]]; then
  set -- demo "$@"
fi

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
  parse)
    exec python parse.py "$@"
    ;;
  demo)
    exec python demo.py "$@"
    ;;
  train_parsed)
    exec python train_parsed.py "$@"
    ;;
  infer)
    exec python infer.py "$@"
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


