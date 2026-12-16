"""Record the hardware and software used to measure a course catalogue."""

import platform
import subprocess
import sys
from importlib import metadata

from humanoid_lab.paths import REPO_ROOT

# Version keys in `provenance.versions` -> the distribution that reports them.
DISTRIBUTIONS = {
    "jax": "jax",
    "jaxlib": "jaxlib",
    "mujoco": "mujoco",
    "mujoco_mjx": "mujoco-mjx",
    "warp_lang": "warp-lang",
    "brax": "brax",
    "playground": "playground",
}


def _versions() -> dict:
    out = {}
    for key, dist in DISTRIBUTIONS.items():
        try:
            out[key] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            out[key] = None
    return out


def _git(*args: str) -> str | None:
    try:
        done = subprocess.run(["git", "-C", str(REPO_ROOT), *args],
                              capture_output=True, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout


# The /proc/cpuinfo fields that name an arm64 core, in the order recorded.
ARM_CPUINFO_FIELDS = (
    ("CPU implementer", "implementer"),
    ("CPU variant", "variant"),
    ("CPU part", "part"),
    ("CPU revision", "revision"),
)


def _cpuinfo_model(text: str) -> str | None:
    """The CPU model in a /proc/cpuinfo text, read from its first processor
    block. x86 kernels print a `model name`. arm64 kernels print no model
    name; the implementer, variant, part and revision identify the core.
    LLVM picks the CPU that XLA:CPU compiles for from the implementer and
    the part."""
    first: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            if first:
                break
            continue
        key, sep, value = line.partition(":")
        if sep:
            first.setdefault(key.strip(), value.strip())
    if first.get("model name"):
        return first["model name"]
    arm = [(label, first[key]) for key, label in ARM_CPUINFO_FIELDS if key in first]
    if not arm:
        return None
    return "arm64 " + " ".join(f"{label} {value}" for label, value in arm)


def cpu_model() -> str | None:
    """The CPU's model string. XLA:CPU compiles for the host's instruction
    set, so bit-identical reruns are expected on the same model only."""
    try:
        if sys.platform == "darwin":
            done = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True, check=True, timeout=10)
            return done.stdout.strip() or None
        with open("/proc/cpuinfo") as f:
            model = _cpuinfo_model(f.read())
        if model is not None:
            return model
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or None


def provenance(run: dict, started_at: str) -> dict:
    """What produced the measurement: this checkout's git commit and whether
    its tree was dirty, the package versions, the jax device (backend, kind,
    count), the start time, and the seed in run.json's hydra_config."""
    import jax

    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no") if commit else None
    devices = jax.devices()
    return {
        "git_commit": commit.strip() if commit else None,
        "git_dirty": None if status is None else bool(status.strip()),
        "versions": _versions(),
        "device": {
            "backend": jax.default_backend(),
            "kind": devices[0].device_kind if devices else None,
            "count": len(devices),
        },
        "started_at": started_at,
        "run_json_seed": (run.get("hydra_config") or {}).get("seed"),
    }
