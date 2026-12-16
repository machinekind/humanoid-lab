"""Measurement identity and atomic JSON output for the battery and courses."""

import hashlib
import json
import os
import secrets
from pathlib import Path


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def checkpoint_sha256(ckpt_dir: Path) -> str:
    """sha256 over every file of a checkpoint dir: one line per file, its
    path relative to the dir and its own sha256, sorted by path."""
    ckpt_dir = Path(ckpt_dir)
    files = sorted(
        (p.relative_to(ckpt_dir).as_posix(), p) for p in ckpt_dir.rglob("*") if p.is_file()
    )
    h = hashlib.sha256()
    for rel, p in files:
        h.update(f"{rel}\0{_file_sha256(p)}\n".encode())
    return h.hexdigest()


def config_sha256(run: dict) -> str:
    """The run inputs used to rebuild the measurement env and policy.

    Use the migrated record. Moving a run or writing its final training
    metrics does not change how a saved checkpoint is measured.
    """
    hydra = run["hydra_config"]
    ppo = run["ppo_config"]
    inputs = {
        "task": run["task"],
        "robot": hydra["robot"],
        "actuators": hydra["actuators"],
        "env": (hydra.get("task") or {}).get("env") or {},
        "network_factory": ppo.get("network_factory"),
        "normalize_observations": ppo.get("normalize_observations", True),
    }
    text = json.dumps(inputs, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def write_json(path: Path, doc: dict) -> None:
    """Write `doc` atomically. The text goes to a temp file in the same
    directory, is synced to disk, and then replaces `path`, so a crash or a
    power loss leaves the previous file or the new one, never a partial one.
    The file mode follows the umask, as a plain open's does. A NaN or inf
    fails the write (allow_nan=False) instead of producing invalid JSON."""
    path = Path(path)
    text = json.dumps(doc, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    # O_EXCL: a name collision raises here, before the cleanup below could
    # delete a file this call did not create.
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
