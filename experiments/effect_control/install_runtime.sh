#!/usr/bin/env bash
# Run as the minestudio user after bootstrap_linux.sh.
set -euo pipefail
TASK_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
TASK_PYTHON=${MINESTUDIO_PYTHON:-/opt/minestudio-runtime/venv/bin/python}
bash "${TASK_REPO}/experiments/effect_control/sync_runtime.sh"
TASK_REPO=/opt/minestudio-runtime/source
"${TASK_PYTHON}" -m pip install --no-cache-dir 'pip==25.0.1' 'setuptools<81' wheel
"${TASK_PYTHON}" -m pip install --no-cache-dir torch==2.6.0 torchvision==0.21.0 \
    --index-url https://download.pytorch.org/whl/cu124 \
    -c "${TASK_REPO}/experiments/effect_control/requirements.txt"
"${TASK_PYTHON}" -m pip install --no-cache-dir \
    -r "${TASK_REPO}/experiments/effect_control/requirements.txt" \
    -c "${TASK_REPO}/experiments/effect_control/requirements.txt" \
    -c "${TASK_REPO}/experiments/effect_control/requirements-linux.lock.txt" -e "${TASK_REPO}"
"${TASK_PYTHON}" -m pip check
