#!/usr/bin/env bash
# Copy the checkout into the dedicated Linux filesystem; keep runtime output separate.
set -euo pipefail
TASK_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
TASK_DEST=/opt/minestudio-runtime/source
if [[ "${TASK_REPO}" == "${TASK_DEST}" ]]; then
    exit 0
fi
mkdir -p "${TASK_DEST}"
if [[ $(realpath "${TASK_DEST}") != /opt/minestudio-runtime/source ]]; then
    echo "Refusing to synchronize outside the dedicated source directory." >&2
    exit 1
fi
# Only this disposable source mirror is synchronized. Assets, weights, and runs live outside it.
rsync -rt --delete --exclude='.git/' --exclude='*.egg-info/' --exclude='__pycache__/' \
    --exclude='.venv/' --exclude='output/' --exclude='outputs/' --exclude='logs/' \
    "${TASK_REPO}/" "${TASK_DEST}/"
# Windows Git may check out upstream launchers with CRLF, which breaks Linux shebangs.
find "${TASK_DEST}" -type f -name '*.sh' -exec sed -i 's/\r$//' {} +
find "${TASK_DEST}" -type f -name '*.sh' -exec chmod u+x {} +
git --no-optional-locks -c safe.directory="${TASK_REPO}" -C "${TASK_REPO}" rev-parse HEAD > "${TASK_DEST}/.source-commit"
git --no-optional-locks -c safe.directory="${TASK_REPO}" -c core.autocrlf=true \
    -C "${TASK_REPO}" status --porcelain > "${TASK_DEST}/.source-status"
echo "Runtime source synchronized to ${TASK_DEST}"
