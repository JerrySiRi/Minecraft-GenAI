"""Local runtime isolation and persistent native diagnostics for the visual experiment."""

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import shlex


def runtime_root():
    value = os.environ.get("MINESTUDIO_DIR")
    if not value:
        raise RuntimeError("Set MINESTUDIO_DIR to the dedicated simulator assets directory")
    return Path(value).resolve()


@contextmanager
def exclusive_runtime():
    """One model/simulator worker at a time on the local 8 GB GPU runtime."""
    import fcntl
    root = runtime_root()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".effect-control-session.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another effect-control worker is using this runtime") from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def prepare_runtime():
    """Mute before Minecraft starts, before the mission thread shuts down sound streams.

    MineStudio copies assets/runtime into each fresh instance. Audio is not part of
    the policy input, and the engine already mutes it at mission initialization.
    Starting muted avoids creating menu audio streams that can race with that shutdown.
    """
    root = runtime_root()
    template = root / "runtime"
    template.mkdir(parents=True, exist_ok=True)
    options = template / "options.txt"
    old = options.read_text() if options.exists() else ""
    settings = {"soundCategory_master": "0.0", "soundCategory_music": "0.0"}
    lines = [line for line in old.splitlines() if line.partition(":")[0] not in settings]
    lines += [f"{key}:{value}" for key, value in settings.items()]
    text = "\n".join(lines) + "\n"
    if old != text:
        backup = root / "effect-control-options-before-mute.txt"
        if not backup.exists():
            backup.write_text(old)
        temporary = options.with_suffix(".tmp")
        temporary.write_text(text)
        temporary.replace(options)
    diagnostics = Path(os.environ.get("MINESTUDIO_DIAGNOSTICS_DIR", root / "diagnostics")).resolve()
    diagnostics.mkdir(parents=True, exist_ok=True)
    # Keep reports outside the disposable instance directory, which upstream removes on close.
    flags = shlex.split(os.environ.get("JAVA_TOOL_OPTIONS", ""))
    flags = [flag for flag in flags if not flag.startswith("-XX:ErrorFile=")]
    flags.append(f"-XX:ErrorFile={diagnostics}/hs_err_pid%p.log")
    os.environ["JAVA_TOOL_OPTIONS"] = shlex.join(flags)
    return {"startup_audio_muted": True, "options_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "native_diagnostics": str(diagnostics)}
