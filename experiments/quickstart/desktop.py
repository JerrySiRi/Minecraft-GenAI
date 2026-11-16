"""Serve the native X11 GUI through password-protected noVNC."""

import argparse
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=Path(os.environ.get("QUICKSTART_DATA", "/datah")) / "desktop")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6080)
    parser.add_argument("--display", default=":99")
    args = parser.parse_args()
    args.state.mkdir(parents=True, exist_ok=True)
    os.chmod(args.state, 0o700)
    passwd = args.state / "password.txt"
    if not passwd.exists():
        passwd.write_text(secrets.token_urlsafe(6)[:8] + "\n")
        os.chmod(passwd, 0o600)
    auth = args.state / "vnc.passwd"
    subprocess.run(["x11vnc", "-storepasswd", passwd.read_text().strip(), str(auth)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.chmod(auth, 0o600)
    env = dict(os.environ, DISPLAY=args.display, LIBGL_ALWAYS_SOFTWARE="1")
    children = []
    logs = []
    stop = False

    def shutdown(*_):
        nonlocal stop
        stop = True

    def launch(name, command):
        log = (args.state / (name + ".log")).open("a")
        logs.append(log)
        child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        children.append(child)
        return child

    def wait_port(port):
        for _ in range(100):
            if any(p.poll() is not None for p in children):
                raise RuntimeError("Desktop process exited; inspect logs in " + str(args.state))
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                    return
            except OSError:
                time.sleep(0.1)
        raise RuntimeError(f"Port {port} did not become ready")

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    try:
        # Fail on an occupied display; never terminate another session's display.
        number = args.display.removeprefix(":")
        if Path(f"/tmp/.X11-unix/X{number}").exists():
            raise RuntimeError(f"Display {args.display} is already occupied")
        launch("xvfb", ["Xvfb", args.display, "-screen", "0", "1440x900x24", "-nolisten", "tcp", "-ac"])
        for _ in range(100):
            if Path(f"/tmp/.X11-unix/X{number}").exists():
                break
            time.sleep(0.1)
        launch("openbox", ["openbox"])
        launch("x11vnc", ["x11vnc", "-display", args.display, "-rfbport", "5900", "-localhost",
                          "-rfbauth", str(auth), "-forever", "-shared", "-noxdamage"])
        wait_port(5900)
        launch("novnc", ["/usr/bin/websockify", "--web=/usr/share/novnc", f"{args.host}:{args.port}", "127.0.0.1:5900"])
        wait_port(args.port)
        launch("terminal", ["xterm", "-title", "MineStudio terminal", "-geometry", "100x20+20+650"])
        print(f"READY: http://{args.host}:{args.port}/vnc.html?autoconnect=true&resize=scale", flush=True)
        print(f"Password file: {passwd}; DISPLAY={args.display}", flush=True)
        while not stop:
            # The terminal can be closed without stopping the display.
            if any(p.poll() is not None for p in children[:4]):
                raise RuntimeError("A desktop service exited; inspect logs")
            time.sleep(0.5)
    finally:
        for child in reversed(children):
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
        for child in children:
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        for log in logs:
            log.close()


if __name__ == "__main__":
    main()
