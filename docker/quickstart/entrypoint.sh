#!/usr/bin/env bash
set -euo pipefail
mkdir -p "$QUICKSTART_DATA/runs" "$MODEL_ROOT"
case "${QUICKSTART_POLICY:-vpt}" in
    vpt)
        python -m experiments.quickstart.download_assets --root "$QUICKSTART_DATA" --models-root "$MODEL_ROOT" --model "${VPT_VARIANT:-3x}"
        ;;
    qwen)
        python -m experiments.quickstart.download_assets --root "$QUICKSTART_DATA" --engine-only
        python -m experiments.quickstart.download_qwen --models-root "$MODEL_ROOT"
        ;;
    *) echo "QUICKSTART_POLICY must be vpt or qwen" >&2; exit 2 ;;
esac
if [[ "${1:-desktop}" == desktop ]]; then
    exec python -m experiments.quickstart.desktop --host 0.0.0.0 --state "$QUICKSTART_DATA/desktop"
fi
if [[ "$1" == demo ]]; then
    python -m experiments.quickstart.desktop --host 0.0.0.0 --state "$QUICKSTART_DATA/desktop" &
    DESKTOP_PID=$!
    trap 'kill -TERM "$DESKTOP_PID" 2>/dev/null || true; wait "$DESKTOP_PID" 2>/dev/null || true' EXIT
    python - <<'PY'
import time, urllib.request
for attempt in range(100):
    try:
        with urllib.request.urlopen('http://127.0.0.1:6080/vnc.html', timeout=1):
            break
    except OSError:
        time.sleep(0.2)
else:
    raise RuntimeError('Desktop did not become ready')
PY
    RUN_DIR=$(mktemp -d "$QUICKSTART_DATA/runs/gui-XXXXXXXX")
    if [[ "${QUICKSTART_POLICY:-vpt}" == qwen ]]; then
        python -m experiments.quickstart.qwen --gui --hold-gui --steps "${DEMO_STEPS:-600}" --task "${QWEN_TASK:-collect_dirt}" --output "$RUN_DIR/qwen"
    else
        python -m experiments.quickstart.run --gui --hold-gui --steps "${DEMO_STEPS:-12000}" --output "$RUN_DIR/episode"
    fi
    exit
fi
exec "$@"
