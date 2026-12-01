#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "$here/../../../.." && pwd)
python_bin=${PYTHON_BIN:-python3.10}
venv=${GAME_SCALING_VENV:-"$root/.venv-gamescaling"}
overlay=${GAME_SCALING_HF5:-"$root/.gamescaling-hf5"}
"$python_bin" -m venv "$venv"
"$venv/bin/python" -m pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cu124 -r "$here/requirements-base.lock.txt"
"$venv/bin/python" -m pip install --no-deps --target "$overlay" -r "$here/requirements-overlay.lock.txt"
chmod +x "$root/minestudio/simulator/minerl/env/launchClient.sh"
printf 'Python: %s\nInference overlay: %s\n' "$venv/bin/python" "$overlay"
