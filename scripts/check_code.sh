#!/usr/bin/env bash
# CPU-only contract tests; no live Minecraft or model downloads.
set -euo pipefail
cd "$(dirname "$0")/.."
selection=(-k 'not test_native_settings_seed_and_invalid_action_history')
if [[ ${1:-} == --with-simulator ]]; then
  selection=()
elif (( $# )); then
  echo 'Usage: bash scripts/check_code.sh [--with-simulator]' >&2
  exit 2
else
  echo 'CPU suite: full MCU decoder integration requires --with-simulator and the simulator environment.'
fi
python -m pytest -q \
  "${selection[@]}" \
  experiments/effect_control/tests \
  experiments/frozen_guidance/test_contracts.py \
  experiments/frozen_guidance/test_process_reward.py \
  experiments/adaptive_guidance \
  experiments/effect_control/replication/test_mcu_pilot.py \
  experiments/effect_control/replication/test_mcu_subset.py
# These standalone tools use sibling imports and their documented discovery path.
python -m unittest discover -s experiments/effect_control/curation -p 'test_*.py'
