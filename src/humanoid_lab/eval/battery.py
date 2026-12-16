"""Fixed evaluation battery for a biped locomotion policy: one number-table
per run so iterations are comparable. Run: ./run.sh battery --run runs/<name>

--set BLOCK.KEY=VALUE (repeatable, requires --out) re-scores the checkpoint
under a changed task.env block, e.g. --set obs_noise.joint_vel=1.75 measures
a policy under a different observation noise than it trained with. Each item
is merged one level deep over the measurement env (merged_env_overrides) and
recorded in the written json under `env_overrides`.

--checkpoint STEP measures the checkpoint saved at that step instead of the
latest. battery.json's `checkpoint` field names the one measured.

Shape: load_checkpoint_policy -> rollout -> scenario_result -> run_battery.
rollout's record follows RECORD_FIELDS.
The env is rebuilt through this repo's env contract (registry.make_env with
robot_dir/preset_name/task.env read back from run.json's hydra_config,
the same reconstruction as sizing/collect.py's make_env_for_run). run.json
is read through run_record.load_run, which also migrates a legacy Torch run.

There is no diagonal or lateral foot-pair correlation, no per-leg-joint-group
splay or saturation, and no commanded-height concept: those are quadruped
metrics, and asimov has no height command (see envs/joystick.py's module
docstring).

Scenarios are all scripted, fixed seed (rollout()'s default seed=0), one
episode each. Magnitudes are fractions of the run's own command envelope
(the resolved task.env.command box), so a robot is always probed inside
what it trained under; durations are specified in seconds and converted to
steps at the caller's ctrl_dt (see battery_scenarios), so a run with a
non-default ctrl_dt still gets scenarios of the documented wall-clock
length:
  stand         -- zero command, 6 s.
  walk_ramp     -- vx ramps 0 -> 0.75*vx_max over the first 4 s, then
                    holds. 6 s total.
  turn          -- constant vx=0.4*vx_max, wz=0.65*wz_max. 6 s.
  strafe        -- constant vy=0.5*vy_max. 4 s.
  walk_to_stop  -- vx=0.6*vx_max for the first 3 s, then zero for the
                    remaining 3 s. 6 s total.
  spin_left     -- pure spin, wz=+0.8*wz_max held. 6 s.
  spin_right    -- pure spin, wz=-0.8*wz_max held. 6 s.

"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jp
import numpy as np
import yaml
from ml_collections import config_dict

from humanoid_lab import sim_budget
from humanoid_lab.eval.gait import foot_sides, gait_metrics, gait_shape
from humanoid_lab.eval.results import checkpoint_sha256, config_sha256, write_json

# -- the rollout record schema ---------------------------------------------


class RecordField(NamedTuple):
    """One rollout record key. `shape` is the per-step shape. Its entries
    are ints or the symbols "F" (feet), "nu" (actuators) and "n_act"
    (actuated joints)."""

    shape: tuple
    dtype: str
    frame: str
    quat: str | None
    done_row: str
    optional: bool = False


# Row i of every field is the state after control step i.
#
# done_row "kept": the record includes the row of the step that tripped done.
# A metric that needs a standing robot scores rec[settle:fell_at].
#
# quat "imu": the value is read through env._quat. That is the robot's quat
# sensor, or the free joint's qpos when the robot declares none. In MJX the
# sensor lags qpos by one physics substep (up to 1.5e-3 rad measured on
# roboto). The env's own yaw and gravity read the same sensor.
#
# base_pos is xpos of the free-joint body. That is the same forward-kinematics
# stage as the sensor quaternion and site_xpos. qpos runs one substep ahead.
#
# foot_pos is site_xpos of the foot sites, in the world frame.
#
# knee_q is each foot's knee angle, foot-ordered. It is absent on a robot with
# no knee group or no side tokens. Its sign is robot-specific (asimov's right
# knee flexes negative), so metrics take abs.
#
# Per-run constants travel in rollout's meta dict. A nested dict cannot go
# through the per-key np.asarray.
RECORD_FIELDS: dict[str, RecordField] = {
    "cmd": RecordField((3,), "float32", "command", None, "kept"),
    "vx": RecordField((), "float64", "body", "imu", "kept"),
    "vy": RecordField((), "float64", "body", "imu", "kept"),
    "wz": RecordField((), "float64", "body", None, "kept"),
    "height": RecordField((), "float64", "world", None, "kept"),
    "qvel": RecordField(("n_act",), "float32", "joint", None, "kept"),
    "contact": RecordField(("F",), "bool", "foot", None, "kept"),
    "foot_speed": RecordField(("F",), "float32", "world", None, "kept"),
    "tau": RecordField(("nu",), "float32", "actuator", None, "kept"),
    "foot_clear": RecordField(("F",), "float32", "world", None, "kept"),
    "foot_vz": RecordField(("F",), "float32", "world", None, "kept"),
    "ctrl": RecordField(("nu",), "float32", "actuator", None, "kept"),
    "qpos": RecordField(("n_act",), "float32", "joint", None, "kept"),
    "base_pos": RecordField((3,), "float32", "world", None, "kept"),
    "base_quat": RecordField((4,), "float32", "world", "imu", "kept"),
    "foot_pos": RecordField(("F", 3), "float32", "world", None, "kept"),
    "knee_q": RecordField(("F",), "float32", "joint", None, "kept", optional=True),
}


def field_shape(field: RecordField, dims: dict) -> tuple[int, ...]:
    """`field.shape` with the symbols "F", "nu" and "n_act" read from `dims`."""
    return tuple(dims[s] if isinstance(s, str) else int(s) for s in field.shape)


def record_dims(env) -> dict:
    """The sizes behind RECORD_FIELDS' shape symbols, read from `env`."""
    return {
        "F": int(env._n_feet),
        "nu": int(env.mj_model.nu),
        "n_act": len(np.asarray(env._qadr)),
    }


def check_record(rec: dict, dims: dict) -> None:
    """Check `rec` against RECORD_FIELDS.

    T is the length of rec["cmd"]. Every problem is collected: a missing
    required key, a key RECORD_FIELDS does not know, a wrong shape and a
    wrong dtype. Raises one ValueError that names each problem and its key.
    """
    problems = []
    for key, field in RECORD_FIELDS.items():
        if key not in rec and not field.optional:
            problems.append(f"{key}: missing")
    for key in rec:
        if key not in RECORD_FIELDS:
            problems.append(f"{key}: not in RECORD_FIELDS")
    t = len(rec["cmd"]) if "cmd" in rec else None
    for key, value in rec.items():
        field = RECORD_FIELDS.get(key)
        if field is None:
            continue
        value = np.asarray(value)
        if t is not None:
            want = (t, *field_shape(field, dims))
            if value.shape != want:
                problems.append(f"{key}: shape {value.shape}, expected {want}")
        if value.dtype != np.dtype(field.dtype):
            problems.append(f"{key}: dtype {value.dtype}, expected {field.dtype}")
    if problems:
        raise ValueError("rollout record does not match RECORD_FIELDS: " + "; ".join(problems))


def _knee_index(env):
    """Each foot's knee column in the actuated-joint arrays, foot-ordered.
    None when the robot has no knee group or its names carry no side token."""
    try:
        return np.asarray(env._foot_ordered_group_qidx("knee"))
    except (ValueError, KeyError):
        return None


# -- pure metric functions -------------------------------------------------
# numpy arrays in, float/dict out -- no env, jax rollout or checkpoint
# needed, so these are unit-tested directly in tests/unit/test_battery.py
# (mirrors sizing/report.py's own pure-reducer pattern).

# The reset transient the spin probes, gait KPIs and tracking error exclude.
# rollout() starts recording on the first step after reset, and the opening
# steps are the robot falling into its pose against a command it has not had
# time to answer -- charging those to a KPI measures the reset, not the
# policy. A duration, converted at the caller's ctrl_dt (settle_steps), so a
# non-default ctrl_dt keeps the same wall-clock window. The older metrics
# keep scoring the whole record: changing what they average over would
# change what an existing battery.json field means.
SETTLE_SEC = 1.0


def settle_steps(dt: float) -> int:
    """`SETTLE_SEC` in control steps at `dt`."""
    return max(1, round(SETTLE_SEC / dt))


def _round_or_none(value: float | None, nd: int) -> float | None:
    """`round(value, nd)`, passing a None (nothing measured) straight through."""
    return None if value is None else round(value, nd)


def vibration_index(qvel_hist, dt: float, cutoff_hz: float = 5.0) -> float:
    """Fraction of joint-velocity FFT power above `cutoff_hz`.

    A gait that tracks velocity but vibrates (fast motor oscillation) is a
    reward problem, and this is its number: buzzing concentrates
    joint-velocity power well above the stride harmonics, so the
    high-frequency fraction separates a smooth gait from a buzzing one by
    an order of magnitude. The 5 Hz default assumes stride harmonics below
    it; re-derive the cutoff for a gait whose stride rate approaches it.
    Works on a (T,) single-joint signal or a (T, n_joints) array pooled
    across joints.
    """
    v = np.asarray(qvel_hist, dtype=float)
    v = v - v.mean(axis=0, keepdims=True)
    power = np.abs(np.fft.rfft(v, axis=0)) ** 2
    freqs = np.fft.rfftfreq(v.shape[0], d=dt)
    total = power[freqs > 0.0].sum()
    return float(power[freqs > cutoff_hz].sum() / max(total, 1e-12))


def foot_slip(foot_speed, contact) -> float:
    """Mean horizontal foot-site speed (m/s), pooled over every (step,
    foot) sample where `contact` is True (planted). Slip is a sliding-on-
    the-ground question, so only planted-foot samples count -- a swinging
    foot moving fast is normal gait, not slip. 0.0 (not NaN) if no foot is
    ever planted in the recorded window (e.g. a scenario that falls before
    any footfall)."""
    speed = np.asarray(foot_speed, dtype=float)
    c = np.asarray(contact, dtype=bool)
    if not c.any():
        return 0.0
    return float(speed[c].mean())


def torque_saturation_fraction(tau, cap, frac: float = 0.95) -> float | None:
    """Fraction of (step, joint) samples where |tau| exceeds `frac * cap`.

    `cap` broadcasts against `tau`'s last axis (per-joint effort limit,
    N*m). Returns None (not a spurious 0.0) when every cap entry is <= 0 --
    an unknown/unset cap should not silently read as "never saturates"."""
    t = np.abs(np.asarray(tau, dtype=float))
    c = np.asarray(cap, dtype=float)
    if c.size == 0 or not np.any(c > 0):
        return None
    return float((t > frac * c).mean())


def mech_power_mean(tau, omega) -> float:
    """Mean instantaneous mechanical power (W): sum_j |tau_j * omega_j| per
    step, averaged over steps. Same |tau*omega| construction as
    rewards/terms.py's energy() term and sizing/report.py's mech_power
    reducer, reimplemented here as a plain numpy array reducer (this
    module's pure-metric functions take arrays, not per-step jax scalars)."""
    t = np.asarray(tau, dtype=float)
    o = np.asarray(omega, dtype=float)
    per_step = np.abs(t * o)
    if per_step.ndim > 1:
        per_step = per_step.sum(axis=-1)
    return float(per_step.mean()) if per_step.size else 0.0


def antiphase_score(contact_left, contact_right) -> float:
    """Phase-opposition score for a 2-foot gait, in [0, 1]: 1.0 = perfectly
    alternating (antiphase -- the expected walking gait), 0.0 = perfectly
    in-phase (both feet up/down together, e.g. hopping or a frozen
    double-stance). Correlation of the two raw contact sequences is
    already -1 for perfect alternation and +1 for perfect unison, so the
    score is simply 0.5*(1 - corr): the simplest honest mapping onto
    [0, 1], no lag search needed for a 2-foot clock. A zero-variance
    sequence (e.g. `stand`'s always-both-planted contacts) has undefined
    correlation; by convention that returns 0.5 (neither pattern detected)
    rather than raising or returning NaN."""
    a = np.asarray(contact_left, dtype=float)
    b = np.asarray(contact_right, dtype=float)
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    if denom < 1e-9:
        return 0.5
    corr = float((a * b).sum() / denom)
    return 0.5 * (1.0 - corr)


def yaw_progress_deg(wz, dt: float, settle: int | None = None) -> float | None:
    """Signed yaw swept over the post-settle window, in degrees.

    `wz` is the BODY-frame yaw rate (rollout() records the gyro's z channel,
    which is what a body-mounted gyro reads and what the deployed robot would
    have). Integrating it gives the yaw turned about the robot's own vertical
    axis; for a robot that stays upright that is world yaw, and for one that
    does not, the body-frame number is the honest one -- a policy cannot spin
    about an axis it is not standing on.

    Positive is CCW (left), so the sign carries the chirality: a spin_right
    row whose progress comes out positive turned the wrong way, and one near
    zero did not turn at all. Summing the rate rather than differencing yaw
    angles also needs no unwrapping, so a multi-turn spin cannot alias.

    Returns None (not 0.0) when the record does not outlive the settle
    window: nothing was measured, and a 0.0 there would read as "did not
    turn". `settle` defaults to `settle_steps(dt)`.
    """
    if settle is None:
        settle = settle_steps(dt)
    w = np.asarray(wz, dtype=float)[settle:]
    if w.size == 0:
        return None
    return float(np.degrees(w.sum() * dt))


def tracking_error(ctrl_hist, qpos_hist, settle: int) -> dict:
    """RMS and p95 of |ctrl - qpos| over the post-settle window, rad.

    `ctrl` is the setpoint the servo was asked to hold and `qpos` the angle
    the joint reached, both (steps, actuated joints) in canonical order. This
    is the servo error that actuator stiffness work targets, and it is
    invisible to the velocity-tracking metrics: a policy can hit its
    commanded body velocity while every joint sags behind its setpoint.

    Both numbers pool over steps and joints. The p95 is what says whether the
    error is spread evenly or lives in a few joints -- an RMS over twelve
    joints hides one that has given up.

    Returns {"rms": None, "p95": None} when nothing outlives `settle`.

    Only a position-servo preset makes this a servo error: under
    `ideal_torque`, ctrl is a torque in Nm and the subtraction is
    dimensionally meaningless. run.json's `actuator_gains.model` is what
    tells a reader which one produced the run.
    """
    c = np.asarray(ctrl_hist, dtype=float)[settle:]
    q = np.asarray(qpos_hist, dtype=float)[settle:]
    if c.size == 0:
        return {"rms": None, "p95": None}
    err = np.abs(c - q)
    return {
        "rms": float(np.sqrt((err**2).mean())),
        "p95": float(np.percentile(err, 95)),
    }


def peak_over(values) -> int | None:
    """Largest of `values`, ignoring the unmeasured ones, or None if none was.

    The battery's per-step budget readings are None wherever the backend has
    no counter for them (every step, for the constraint rows on jax). None has
    to survive as None: reported as 0 it would read as a measured peak of
    zero, which is the one reading that can never happen while the robot is
    standing on a floor.
    """
    seen = [int(v) for v in values if v is not None]
    return max(seen) if seen else None


def scenario_result(
    name: str,
    rec: dict,
    fell_at: int | None,
    dt: float,
    torque_cap,
    n_steps: int,
    meta: dict | None = None,
) -> dict:
    """One scenario's battery.json entry, computed from its rollout().

    `meta` is rollout's meta dict. Its foot_sides name the per-foot keys.
    Without it the feet are named foot0, foot1, and so on.
    """
    missing = [k for k, f in RECORD_FIELDS.items() if not f.optional and k not in rec]
    if missing:
        raise ValueError(f"rollout record lacks RECORD_FIELDS keys: {', '.join(missing)}")
    steps = len(rec["vx"])
    r = {
        "fell": fell_at is not None,
        "fell_at": fell_at,
        "steps": steps,
        # Held the whole scripted duration. Written from the step budget
        # rather than from `fell` because rollout()'s early exit is not
        # guaranteed to stay the only one: today a scenario ends short only
        # by terminating, so completed == not fell, and a future exit (a
        # completion cut, a step cap) reports honestly with no schema change.
        "completed": fell_at is None and steps >= n_steps,
    }
    if steps < 10:
        # Too few samples for FFT/percentile metrics to mean anything
        # (an almost-instant fall) -- fell/fell_at/steps already say enough.
        return r

    cmd = rec["cmd"]
    achieved = np.stack([rec["vx"], rec["vy"], rec["wz"]], axis=-1)
    err = np.abs(cmd - achieved).mean(axis=0)
    r["vel_err_vx"] = round(float(err[0]), 4)
    r["vel_err_vy"] = round(float(err[1]), 4)
    r["vel_err_wz"] = round(float(err[2]), 4)

    # Yaw actually swept against yaw asked for, over the post-settle
    # window. Reported on every row, not just the two spin probes:
    # it is a raw reading of the same body gyro every row already records,
    # and `turn`'s yaw budget is worth the same look. The pair is what makes
    # a spin row diagnosable -- progress alone cannot say whether a policy
    # under-turned or was barely asked to turn.
    r["yaw_progress_deg"] = _round_or_none(yaw_progress_deg(rec["wz"], dt), 2)
    r["yaw_cmd_deg"] = _round_or_none(yaw_progress_deg(cmd[:, 2], dt), 2)

    r["height_mean"] = round(float(rec["height"].mean()), 4)
    r["height_std"] = round(float(rec["height"].std()), 4)

    r["vibration"] = round(vibration_index(rec["qvel"], dt), 3)
    r["foot_slip"] = round(foot_slip(rec["foot_speed"], rec["contact"]), 4)

    sat = torque_saturation_fraction(rec["tau"], torque_cap)
    r["torque_sat_frac"] = round(sat, 4) if sat is not None else None

    r["mech_power_mean"] = round(mech_power_mean(rec["tau"], rec["qvel"]), 3)

    if rec["contact"].ndim == 2 and rec["contact"].shape[1] >= 2:
        r["antiphase_score"] = round(
            antiphase_score(rec["contact"][:, 0], rec["contact"][:, 1]), 3
        )

    # Gait KPIs. Raw metrics, folded into nothing: they are
    # here because velocity tracking error scores a skimming gait and a
    # stand-and-lift farm as healthy.
    r.update(gait_metrics(rec, settle_steps=settle_steps(dt)))
    # Gait shape, scored up to the fall row. Every key is always present.
    r.update(
        gait_shape(
            rec,
            dt=dt,
            settle_steps=settle_steps(dt),
            fell_at=fell_at,
            sides=(meta or {}).get("foot_sides"),
        )
    )

    # Servo error, also raw.
    track = tracking_error(rec["ctrl"], rec["qpos"], settle_steps(dt))
    r["tracking_err_rms"] = _round_or_none(track["rms"], 4)
    r["tracking_err_p95"] = _round_or_none(track["p95"], 4)

    return r


# -- scenario command builders ----------------------------------------------

# Scenario magnitudes as fractions of the run's command envelope. Fractions,
# not absolutes: the envelope is per robot (a robot overlay moves it), and a
# probe outside the trained box would measure a refusal the training never
# priced. All below 1.0 with headroom -- a probe pinned to the corner of the
# envelope would confound "cannot do this" with "was never trained this
# close to the edge".
_RAMP_FRAC = 0.75   # walk_ramp target, of vx_max
_TURN_VX_FRAC = 0.4
_TURN_WZ_FRAC = 0.65
_STRAFE_FRAC = 0.5  # of vy_max
_STOP_VX_FRAC = 0.6
_SPIN_FRAC = 0.8    # of wz_max


def battery_scenarios(dt: float, command) -> dict:
    """name -> (cmd_at(i) -> np.ndarray([vx, vy, wz]), n_steps).

    Split out (rather than inlined in run_battery) so eval/video.py's
    --scenario can reuse the exact same scripted trajectories the battery
    measures. `dt` is the env's ctrl_dt: durations are given in seconds
    below and converted to steps here, so a run with a non-default ctrl_dt
    still gets scenarios of the documented wall-clock length. `command` is
    the resolved task.env.command box (any mapping with vx/vy/wz ranges);
    magnitudes are fractions of its positive limits.
    """
    vx_max = float(command["vx"][1])
    vy_max = float(command["vy"][1])
    wz_max = float(command["wz"][1])

    def n_steps(seconds: float) -> int:
        return max(1, round(seconds / dt))

    def stand(_i):
        return np.array([0.0, 0.0, 0.0])

    ramp_s, ramp_hold_s = 4.0, 2.0
    ramp_steps = n_steps(ramp_s)
    ramp_vx = _RAMP_FRAC * vx_max

    def walk_ramp(i):
        vx = ramp_vx * min(1.0, i / ramp_steps) if ramp_steps else ramp_vx
        return np.array([vx, 0.0, 0.0])

    def turn(_i):
        return np.array([_TURN_VX_FRAC * vx_max, 0.0, _TURN_WZ_FRAC * wz_max])

    def strafe(_i):
        return np.array([0.0, _STRAFE_FRAC * vy_max, 0.0])

    stop_s, stop_hold_s = 3.0, 3.0
    stop_switch = n_steps(stop_s)
    stop_vx = _STOP_VX_FRAC * vx_max

    def walk_to_stop(i):
        vx = stop_vx if i < stop_switch else 0.0
        return np.array([vx, 0.0, 0.0])

    # Spin probes. One held pure-yaw command per direction, no translation,
    # so the two rows differ in exactly one sign and a chirality bug has
    # nowhere to hide. Same 6 s as the other held scenarios; multi-turn
    # spins cannot alias because yaw_progress_deg sums the rate rather than
    # differencing angles.
    spin_wz = _SPIN_FRAC * wz_max

    def spin_left(_i):
        return np.array([0.0, 0.0, spin_wz])

    def spin_right(_i):
        return np.array([0.0, 0.0, -spin_wz])

    return {
        "stand": (stand, n_steps(6.0)),
        "walk_ramp": (walk_ramp, n_steps(ramp_s + ramp_hold_s)),
        "turn": (turn, n_steps(6.0)),
        "strafe": (strafe, n_steps(4.0)),
        "walk_to_stop": (walk_to_stop, n_steps(stop_s + stop_hold_s)),
        "spin_left": (spin_left, n_steps(6.0)),
        "spin_right": (spin_right, n_steps(6.0)),
    }


# -- checkpoint rollout (needs env + jax + a trained policy) ---------------


def _find_checkpoint(run: dict, run_dir: Path, step: int | None = None) -> Path:
    """Return the run's checkpoint dir saved at `step`.

    Step dirs are zero-padded numbers, e.g. 000000102400. With step None
    this returns the largest step. A step with no matching dir raises
    FileNotFoundError, which lists the steps that exist.
    """
    ckpt_dir = Path(run["checkpoint_dir"])
    if not ckpt_dir.exists():
        ckpt_dir = (run_dir / "checkpoints").resolve()
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"no checkpoints dir found for run {run_dir} (tried {ckpt_dir})")
    steps = [p for p in ckpt_dir.iterdir() if p.is_dir() and p.name.isdigit()]
    if not steps:
        raise FileNotFoundError(f"{ckpt_dir} has no <step> checkpoint subdirectories")
    if step is None:
        return max(steps, key=lambda p: int(p.name))
    for p in steps:
        if int(p.name) == step:
            return p
    have = sorted(int(p.name) for p in steps)
    raise FileNotFoundError(f"{ckpt_dir} has no checkpoint at step {step}; available steps: {have}")


def _measurement_env_overrides(run: dict) -> dict:
    """The run's own task.env overrides, plus four measurement-only
    changes: pushes disabled (they contaminate vibration/slip/stand
    metrics -- robustness is trained, not measured here), the
    command auto-resample effectively disabled (envs/joystick.py's
    step() resamples a random command every `command.resample_steps`
    control steps; left at its default that would clobber this battery's
    own scripted command trajectories mid-scenario, since rollout() drives
    the command by mutating state.info["command"] every step rather than
    through the env's own sampler), and the no-progress cut disabled.

    The cut is off for two reasons. A probabilistic termination is not a
    fall, and rollout() reports every `done` as one (`fell_at`), so a run
    trained with the cut on would have scenarios scored as falls that never
    happened -- on exactly the under-delivering checkpoints the battery
    exists to diagnose. And the battery drives the command from outside the
    sampler, so neither of the cut's two safety valves works here: the
    grace window and the EMA reseed both hang off the resample branch that
    the override above has just disabled, so a scripted command change
    (walk_ramp's ramp, walk_to_stop's switch) re-arms nothing and the meter
    keeps a seed taken from the env's own random reset command. A battery
    that ever wants to MEASURE the cut has to reseed info["progress_ema"]
    and zero info["steps_since_cmd"] itself whenever cmd_at changes the
    command.

    The symmetry augmentation is off too: a mirrored env would hand the
    policy a mirrored world, and every signal the battery records reads the
    real one. Off, the env presents the real world to every scenario.

    The command ramp is off too. rollout() writes the scripted command into
    info["command"], and a ramp would slew it back toward info["cmd_target"],
    the random command drawn at reset."""
    hydra = run.get("hydra_config") or {}
    overrides = dict((hydra.get("task") or {}).get("env") or {})
    overrides["push"] = {**(overrides.get("push") or {}), "enable": False}
    overrides["command"] = {
        **(overrides.get("command") or {}),
        "resample_steps": 10_000_000,
        "ramp": {"lin": 0.0, "yaw": 0.0},
    }
    overrides["no_progress"] = {**(overrides.get("no_progress") or {}), "enable": False}
    overrides["symmetry"] = {**(overrides.get("symmetry") or {}), "enable": False}
    return overrides


def merged_env_overrides(run: dict, extra: dict | None = None) -> dict:
    """`_measurement_env_overrides(run)` with `extra` merged one level deep
    over it.

    One level, not recursive: every measurement-only change is a flat
    `{block: {key: value}}` edit, and a caller that wants to put a push back
    (`{"push": {"enable": True}}`) has to keep the run's own `interval_steps`
    and `vel` around it -- which a one-level merge does and a wholesale
    replacement would not.

    This is the seam `eval/video.py` uses to re-enable pushes for a render
    (see its `--push`), and the one the battery's own `--set` uses (see
    parse_env_set). Without `--set` the battery passes no `extra`.
    """
    overrides = _measurement_env_overrides(run)
    for key, block in (extra or {}).items():
        current = overrides.get(key)
        overrides[key] = {**current, **block} if isinstance(current, dict) else block
    return overrides


def load_checkpoint_policy(
    run_dir: Path, extra_env_overrides: dict | None = None, step: int | None = None
):
    """Load a run's measurement env + checkpoint policy.

    It loads the checkpoint saved at `step`, or the latest when step is
    None. The returned ckpt_path's name says which checkpoint loaded.

    Rebuilds the env exactly as train.py did: registry.make_env with the
    run's own robot/preset/task from run.json's hydra_config (the same
    reconstruction sizing/collect.py's make_env_for_run uses), plus the
    measurement-only overrides in _measurement_env_overrides. The PPO
    params come from run.json's own recorded ppo_config verbatim (not a
    replayed build_ppo_params + overrides), matching sizing/collect.py's
    _ppo_params_from_run: the network shape that produced this checkpoint
    can't drift from what train.py actually used.

    `extra_env_overrides` is merged one level deep over those measurement
    overrides (see merged_env_overrides). The battery passes it only under
    `--set`; eval/video.py's `--push` passes it too.

    Returns (run, env, ckpt_path, inf) where inf = jax.jit(policy).
    """
    from humanoid_lab import paths, run_record
    from humanoid_lab.policy_io import load_policy
    from humanoid_lab.registry import make_env

    run = run_record.load_run(run_dir)
    hydra = run["hydra_config"]
    robot_dir = paths.REPO_ROOT / hydra["robot"]["dir"]
    preset_name = hydra["actuators"]["name"]
    actuator_overrides = hydra["actuators"].get("overrides") or {}
    env_overrides = merged_env_overrides(run, extra_env_overrides)
    env = make_env(run["task"], robot_dir, preset_name, env_overrides, actuator_overrides)

    ckpt = _find_checkpoint(run, run_dir, step)
    ppo_params = config_dict.ConfigDict(run["ppo_config"])
    policy = load_policy(ckpt, env, ppo_params, deterministic=True)
    return run, env, ckpt, jax.jit(policy)


def rollout(env, reset, step, inf, cmd_at, n_steps: int, seed: int = 0):
    """Roll `n_steps` of `cmd_at` under `inf` in `env`.

    `reset`/`step` are jax.jit(env.reset)/jax.jit(env.step) -- passed in
    (rather than jitted here) so callers compile once and reuse the same
    jitted callables across every scenario.

    Returns (rec, meta, fell_at, budget). `rec` follows RECORD_FIELDS: it
    maps signal name -> np.ndarray over the steps taken, through and
    including the step that trips `done`, if any. `meta` holds the per-run
    constants: the control step `dt` and the `foot_sides` tokens. `fell_at`
    is the index of the step that tripped `done`, or None if the scenario
    completed without falling. `budget` is the (contacts, rows) peak of this
    scenario, either of which is None where the backend has no counter for
    it. The record is checked with check_record before it is returned.
    """
    meta = {"dt": float(env.dt), "foot_sides": foot_sides(env.robot_spec.foot_sites)}
    dims = record_dims(env)
    knee_idx = _knee_index(env)
    rng = jax.random.PRNGKey(seed)
    state = reset(rng)
    rec = {k: [] for k in RECORD_FIELDS if not (k == "knee_q" and knee_idx is None)}
    nacon_seen, nefc_seen = [], []
    fell_at = None
    for i in range(n_steps):
        cmd = jp.array(cmd_at(i))
        state.info["command"] = cmd
        rng, act_rng = jax.random.split(rng)
        act, _ = inf(state.obs, act_rng)
        state = step(state, act)
        d = state.data

        linvel = np.asarray(env._local_linvel(d))
        gyro = np.asarray(env._gyro(d))
        contact = np.asarray(env._foot_contact(d))
        foot_vel = np.asarray(env._foot_linvel(d))
        foot_speed = np.hypot(foot_vel[:, 0], foot_vel[:, 1])
        qpos = np.asarray(d.qpos)
        qpos_act = qpos[np.asarray(env._qadr)]

        rec["cmd"].append(np.asarray(cmd))
        rec["vx"].append(float(linvel[0]))
        rec["vy"].append(float(linvel[1]))
        rec["wz"].append(float(gyro[2]))
        rec["height"].append(float(qpos[env._base_qadr + 2]))
        rec["qvel"].append(np.asarray(d.qvel[env._vadr]))
        rec["contact"].append(contact)
        rec["foot_speed"].append(foot_speed)
        rec["tau"].append(np.asarray(d.actuator_force))
        # Per-foot clearance and vertical velocity, for the gait KPIs.
        # foot_vel is already in hand for foot_speed above, so
        # its z channel costs nothing extra. Both are WORLD frame: clearance
        # is a height above the ground and touchdown speed is how hard the
        # foot hits it, and the ground does not rotate with the robot. (See
        # eval/gait.py on what _foot_clearance is referenced to -- the reset
        # keyframe, not the floor.)
        rec["foot_clear"].append(np.asarray(env._foot_clearance(d)))
        rec["foot_vz"].append(foot_vel[:, 2])
        # Setpoint and angle over the actuated joints, for the servo KPI.
        # d.ctrl is nu-long and env._qadr is the same
        # canonical actuated-joint order (robot/build.py injects actuators in
        # robot_spec.actuated_joints order), so the two line up column for
        # column.
        rec["ctrl"].append(np.asarray(d.ctrl))
        rec["qpos"].append(qpos_act)
        # The base pose and the foot positions, all read at the
        # forward-kinematics stage (see the RECORD_FIELDS comment).
        rec["base_pos"].append(np.asarray(d.xpos)[env._root_body])
        rec["base_quat"].append(np.asarray(env._quat(d)))
        rec["foot_pos"].append(np.asarray(d.site_xpos)[env._foot_site_ids])
        if knee_idx is not None:
            rec["knee_q"].append(qpos_act[knee_idx])

        # Warp's contact and constraint-row budgets, sampled every step. The
        # rollout is a plain Python loop, so this is a numpy read per step and
        # costs nothing worth avoiding.
        nacon, nefc = sim_budget.observed_peaks(d)
        nacon_seen.append(nacon)
        nefc_seen.append(nefc)

        if bool(state.done):
            fell_at = i
            break
    budget = (peak_over(nacon_seen), peak_over(nefc_seen))
    # The reshape keeps an empty record's per-step shape.
    out = {}
    for k, v in rec.items():
        f = RECORD_FIELDS[k]
        out[k] = np.asarray(v, dtype=f.dtype).reshape((len(v), *field_shape(f, dims)))
    check_record(out, dims)
    return out, meta, fell_at, budget


def run_battery(
    run_dir: Path, extra_env_overrides: dict | None = None, step: int | None = None
) -> dict:
    """Run the fixed scenario battery against `run_dir`'s checkpoint.

    `extra_env_overrides` (`{block: {key: value}}`, from `--set`) is
    forwarded to load_checkpoint_policy and recorded under `env_overrides`,
    so a re-scored table says what it was measured under. Without it the
    result has no `env_overrides` key at all.

    `step` picks the checkpoint saved at that step (from `--checkpoint`).
    None measures the latest. The result's `checkpoint` field names the
    one measured.

    Returns the same dict main() writes (minus the `timestamp` main() adds
    at write time).
    """
    run, env, ckpt, inf = load_checkpoint_policy(run_dir, extra_env_overrides, step=step)
    reset, env_step = jax.jit(env.reset), jax.jit(env.step)

    torque_cap = np.asarray(env.mj_model.actuator_forcerange[:, 1])

    results = {
        "run": run["run_name"],
        "checkpoint": ckpt.name,
        "checkpoint_sha256": checkpoint_sha256(ckpt),
        "config_sha256": config_sha256(run),
    }
    if extra_env_overrides:
        results["env_overrides"] = extra_env_overrides
    nacon_seen, nefc_seen = [], []
    for name, (cmd_at, n_steps) in battery_scenarios(env.dt, env._config.command).items():
        rec, meta, fell_at, (nacon, nefc) = rollout(env, reset, env_step, inf, cmd_at, n_steps)
        results[name] = scenario_result(
            name, rec, fell_at, env.dt, torque_cap, n_steps, meta=meta
        )
        nacon_seen.append(nacon)
        nefc_seen.append(nefc)

    # One warp budget block for the whole battery, same schema as run.json's
    # (sim_budget.budget_report_for_env is the single writer of both). Peaks
    # are over every scenario: which one touched the ceiling does not change
    # what the ceiling has to be.
    results["contacts"] = sim_budget.budget_report_for_env(
        env, peak_over(nacon_seen), peak_over(nefc_seen)
    )
    return results


# YAML 1.1 (PyYAML) reads an exponent without a decimal point, `1e-4`, as a
# string. A --set value spelled that way is still a number.
_EXPONENT_FLOAT = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)[eE][+-]?\d+")


def parse_env_set(items: list[str]) -> dict:
    """Parse `--set BLOCK.KEY=VALUE` items into `{block: {key: value}}`.

    BLOCK is a top-level task.env block (`obs_noise`, `push`, ...) and KEY
    one field inside it: exactly two segments, because merged_env_overrides
    merges one level deep and a deeper path would replace a whole sub-block.
    VALUE goes through `yaml.safe_load`, so `1.75` is a float, `true` a bool
    and `[0.5, 1.0]` a list; `1e-4` is also read as a float. Later items win
    on the same BLOCK.KEY. A malformed item (no `=`, not two path segments,
    an empty VALUE) raises ValueError.
    """
    result: dict = {}
    for item in items:
        path, sep, value_str = item.partition("=")
        if not sep:
            raise ValueError(f"--set item {item!r} is not BLOCK.KEY=VALUE")
        segments = path.split(".")
        if len(segments) != 2 or not all(seg.strip() for seg in segments):
            raise ValueError(
                f"--set path {path!r} is not BLOCK.KEY: exactly one block and one key"
            )
        block, key = (seg.strip() for seg in segments)
        if not value_str.strip():
            raise ValueError(f"--set item {item!r} has an empty VALUE")
        value = yaml.safe_load(value_str)
        if isinstance(value, str) and _EXPONENT_FLOAT.fullmatch(value.strip()):
            value = float(value)
        result.setdefault(block, {})[key] = value
    return result


def is_current(out: Path, run: dict, ckpt: Path) -> bool:
    """Check a full battery without building the environment or loading the policy."""
    try:
        doc = json.loads(out.read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(doc, dict) or doc.get("env_overrides"):
        return False
    if doc.get("checkpoint") != ckpt.name or doc.get("config_sha256") != config_sha256(run):
        return False
    # Only the scenario names matter here. They are independent of dt and speed.
    scenarios = battery_scenarios(0.02, dict.fromkeys(("vx", "vy", "wz"), (-1, 1)))
    for name in scenarios:
        row = doc.get(name)
        if not isinstance(row, dict) or type(row.get("steps")) is not int or row["steps"] < 1:
            return False
        if type(row.get("fell")) is not bool or type(row.get("completed")) is not bool:
            return False
        if row["fell"] and row["completed"]:
            return False
    return doc.get("checkpoint_sha256") == checkpoint_sha256(ckpt)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument(
        "--out", default=None, type=Path,
        help="write here instead of <run>/battery.json",
    )
    ap.add_argument(
        "--set",
        dest="set_",
        action="append",
        default=None,
        metavar="BLOCK.KEY=VALUE",
        help="re-score under a changed task.env value, e.g. obs_noise.joint_vel=1.75; "
        "repeatable, requires --out, recorded under env_overrides",
    )
    ap.add_argument(
        "--checkpoint", type=int, default=None, metavar="STEP",
        help="measure the checkpoint saved at this step instead of the latest; "
        "battery.json's checkpoint field names the one measured",
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="exit 3 if the default battery is stale")
    mode.add_argument("--skip-if-current", action="store_true", help="reuse a current default battery")
    args = ap.parse_args()
    if args.check or args.skip_if_current:
        from humanoid_lab import run_record

        if args.set_ or args.out is not None or args.checkpoint is not None:
            ap.error("--check and --skip-if-current apply only to the default battery")
        run = run_record.load_run(args.run)
        ckpt = _find_checkpoint(run, args.run)
        out = args.run / "battery.json"
        if (ckpt / "ppo_network_config.json").is_file() and is_current(out, run, ckpt):
            print(f"current: {out} for checkpoint {ckpt.name}")
            return
        if args.check:
            print(f"not current: {out} for checkpoint {ckpt.name}")
            raise SystemExit(3)


    extra = None
    if args.set_:
        own = args.run / "battery.json"
        # samefile catches a differently cased --out on a case-insensitive
        # filesystem (the Mac default), where resolve() compares unequal.
        if (
            args.out is None
            or args.out.resolve() == own.resolve()
            or (args.out.exists() and own.exists() and args.out.samefile(own))
        ):
            ap.error(
                "--set requires an --out other than <run>/battery.json: that file is the "
                "run's own measurement and must not be overwritten by a re-scored variant"
            )
        try:
            extra = parse_env_set(args.set_)
        except ValueError as exc:
            ap.error(str(exc))

    results = run_battery(args.run, extra_env_overrides=extra, step=args.checkpoint)
    out = args.out or (args.run / "battery.json")
    stamped = dict(results, timestamp=datetime.now().isoformat(timespec="seconds"))
    write_json(out, stamped)
    print(json.dumps(stamped, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
