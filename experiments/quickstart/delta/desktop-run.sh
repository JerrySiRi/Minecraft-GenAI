#!/usr/bin/env bash
# Run a simulator command on a private TigerVNC desktop on an allocated Delta node.
set -euo pipefail
: "${QUICKSTART_OUTPUT:?Source the Minecraft environment first}"
: "${1:?Supply the command to run}"
umask 077
mkdir -p "$QUICKSTART_OUTPUT/desktops"
state=$(mktemp -d "$QUICKSTART_OUTPUT/desktops/session-XXXXXXXX")
image=/sw/oodimages/desktop-rhel9.sif
number=$((100 + RANDOM % 900))
export DISPLAY=:$number XAUTHORITY="$state/Xauthority"
rfb=$((5900 + number))
web=$((7900 + number))
container=(apptainer exec --cleanenv --bind "$state" "$image")
touch "$XAUTHORITY"
xauth -f "$XAUTHORITY" add "$DISPLAY" . "$(mcookie)"
openssl rand -hex 4 > "$state/password.txt"
"${container[@]}" vncpasswd -f < "$state/password.txt" > "$state/password.vnc"
pids=()
cleanup() {
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    wait || true
}
trap cleanup EXIT
"${container[@]}" Xvnc "$DISPLAY" -geometry 1440x900 -depth 24 -nolisten tcp -auth "$XAUTHORITY" -localhost -rfbport "$rfb" -SecurityTypes VncAuth -PasswordFile "$state/password.vnc" >"$state/xvnc.log" 2>&1 &
pids+=($!)
for ((i=0; i<100; i++)); do
    xdpyinfo >/dev/null 2>&1 && break
    kill -0 "${pids[0]}" || { cat "$state/xvnc.log" >&2; exit 1; }
    sleep .1
done
xdpyinfo >/dev/null
"${container[@]}" websockify --web=/opt/noVNC-1.5.0 "127.0.0.1:$web" "127.0.0.1:$rfb" >"$state/novnc.log" 2>&1 &
pids+=($!)
for ((i=0; i<100; i++)); do
    curl -fsS --silent "http://127.0.0.1:$web/vnc.html" -o /dev/null 2>/dev/null && break
    sleep .1
done
curl -fsS "http://127.0.0.1:$web/vnc.html" -o /dev/null
echo "SSH tunnel: ssh -N -J $USER@login.delta.ncsa.illinois.edu -L 6080:127.0.0.1:$web $USER@$(hostname -f)"
echo "Desktop: http://localhost:6080/vnc.html  Password file: $state/password.txt"
"$@"
