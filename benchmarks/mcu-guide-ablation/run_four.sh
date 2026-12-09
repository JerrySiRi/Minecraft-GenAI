#!/usr/bin/env bash
set -euo pipefail
kit=$(cd "$(dirname "$0")" && pwd)
if (( $# < 2 )); then
  echo "Usage: bash $0 OUTPUT (--scene ID | --rounds N ... | --all) [--tasks TASK ...]" >&2
  exit 2
fi
out=$1
shift
for player in base sparse; do
  for condition in none guide; do
    guide=()
    if [[ $condition == guide ]]; then guide=(--guides "$kit/guides.json"); fi
    python "$kit/selected.py" --archive "$kit/archive" --player "$player" \
      "${guide[@]}" --output "$out/$player-$condition" "$@"
  done
done
python "$kit/mcu-sparse/paired.py" "$out"
