#!/usr/bin/env bash
# Run as root only in the dedicated MineStudio Ubuntu 22.04 distribution.
set -euo pipefail
if [[ ${EUID} -ne 0 ]]; then
    echo "Run this script as root in the dedicated development distribution." >&2
    exit 1
fi
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends python3.10-venv python3-pip \
    openjdk-8-jdk-headless xvfb xauth mesa-utils libegl1 libgl1-mesa-dri \
    libglu1-mesa libgl1-mesa-glx git curl ffmpeg ca-certificates rsync
if ! id minestudio >/dev/null 2>&1; then
    useradd --create-home --shell /bin/bash minestudio
fi
install -d -o minestudio -g minestudio /opt/minestudio-runtime
runuser -u minestudio -- python3.10 -m venv /opt/minestudio-runtime/venv
echo "System dependencies and /opt/minestudio-runtime/venv are ready."
