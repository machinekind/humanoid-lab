"""Build-order step 10 gate (part 2): eval/report.py's markdown rendering
from a synthetic battery.json-shaped dict -- no checkpoint, no battery
rollout, no env needed. Mirrors test_sizing_report.py's pattern.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from humanoid_lab.eval.report import (
    _HEIGHT_STD_ATTENTION,
    _TORQUE_SAT_ATTENTION,
    _VEL_ERR_ATTENTION,
    _VIBRATION_ATTENTION,
    build_report,
    render_markdown,
    scenario_flags,
)

# Synthetic battery.json shape, mirroring eval/battery.py's run_battery()
# output: {"run", "checkpoint", "timestamp", <scenario>: {...}, ...}.
GOOD_ROW = {
    "fell": False, "fell_at": None, "steps": 300,
    "vel_err_vx": 0.05, "vel_err_vy": 0.02, "vel_err_wz": 0.01,
    "height_mean": 0.72, "height_std": 0.01,
    "vibration": 0.15, "foot_slip": 0.01,
    "torque_sat_frac": 0.0, "mech_power_mean": 40.0,
    "antiphase_score": 0.9,
}

BAD_ROW = {
    "fell": True, "fell_at": 42, "steps": 43,
    "vel_err_vx": 0.9, "vel_err_vy": 0.4, "vel_err_wz": 0.7,
    "height_mean": 0.3, "height_std": 0.2,
    "vibration": 0.97, "foot_slip": 0.5,
    "torque_sat_frac": 0.3, "mech_power_mean": 500.0,
    "antiphase_score": 0.1,
}

BATTERY = {
    "run": "smoke_test_run",
    "checkpoint": "000000102400",
    "timestamp": "2026-07-15T00:00:00",
    "stand": GOOD_ROW,
    "walk_ramp": BAD_ROW,
    "turn": GOOD_ROW,
    "strafe": GOOD_ROW,
    "walk_to_stop": GOOD_ROW,
}


def test_render_markdown_contains_scenario_names():
    md = render_markdown(BATTERY)
    for name in ("stand", "walk_ramp", "turn", "strafe", "walk_to_stop"):
        assert name in md


def test_render_markdown_contains_run_and_checkpoint():
    md = render_markdown(BATTERY)
    assert "smoke_test_run" in md
    assert "000000102400" in md


def test_scenario_flags_empty_for_good_row():
    assert scenario_flags("walk_ramp", GOOD_ROW) == []


def test_scenario_flags_nonempty_for_bad_row():
    flags = scenario_flags("walk_ramp", BAD_ROW)
    assert flags
    assert any("vibration" in f for f in flags)


def test_scenario_flags_any_fall_in_stand_is_attention():
    row = {**GOOD_ROW, "fell": True, "fell_at": 5}
    flags = scenario_flags("stand", row)
    assert any("stand" in f for f in flags)


def test_scenario_flags_fall_in_moving_scenario_still_reported():
    row = {**GOOD_ROW, "fell": True, "fell_at": 5}
    flags = scenario_flags("walk_ramp", row)
    assert any("fell at step 5" in f for f in flags)


def test_render_markdown_has_pass_and_attention_lines():
    md = render_markdown(BATTERY)
    assert "PASS" in md
    assert "ATTENTION" in md

    walk_ramp_line = next(line for line in md.splitlines() if line.startswith("- **walk_ramp"))
    assert "ATTENTION" in walk_ramp_line

    stand_line = next(line for line in md.splitlines() if line.startswith("- stand"))
    assert "PASS" in stand_line


def test_render_markdown_documents_thresholds():
    md = render_markdown(BATTERY)
    assert str(_VIBRATION_ATTENTION) in md
    assert str(_VEL_ERR_ATTENTION) in md
    assert str(_TORQUE_SAT_ATTENTION) in md
    assert str(_HEIGHT_STD_ATTENTION) in md


def test_build_report_reads_battery_json(tmp_path):
    run_dir = tmp_path / "runs" / "fake_run"
    run_dir.mkdir(parents=True)
    (run_dir / "battery.json").write_text(json.dumps(BATTERY))

    md = build_report(run_dir)

    assert "smoke_test_run" in md
    assert "stand" in md


def test_build_report_missing_battery_json_raises(tmp_path):
    run_dir = tmp_path / "runs" / "no_battery"
    run_dir.mkdir(parents=True)

    with pytest.raises(FileNotFoundError):
        build_report(run_dir)


# -- the contacts block ------------------------------------------------------

_CONTACTS = {
    "backend": "warp",
    "nacon_max": 31,
    "naconmax_per_env": 224,
    "num_envs": 1,
    "pool": 224,
    "overflow": False,
    "nefc_max": 160,
    "njmax": 1120,
    "rows_overflow": False,
}


def test_the_contacts_block_is_not_rendered_as_a_scenario():
    """battery.json carries a `contacts` block alongside the scenarios. It has
    none of a scenario's fields, so a renderer that mistook it for one would
    emit a row of dashes and a bogus PASS line for it."""
    md = render_markdown({**BATTERY, "contacts": _CONTACTS})

    assert "| contacts |" not in md
    assert "- contacts: PASS" not in md


def test_the_contacts_block_is_reported_with_its_budgets():
    md = render_markdown({**BATTERY, "contacts": _CONTACTS})

    assert "31" in md and "224" in md and "1120" in md


def test_an_overflowed_budget_is_flagged():
    """Warp drops both overflows silently, so the report is the only place a
    reader can find out that the numbers above it were measured on a
    simulation missing contacts."""
    over = {**_CONTACTS, "nacon_max": 224, "overflow": True}
    md = render_markdown({**BATTERY, "contacts": over})

    assert "ATTENTION" in md
    assert "naconmax_per_env" in md


def test_a_battery_without_a_contacts_block_still_renders():
    """battery.json files written before the block existed."""
    md = render_markdown(BATTERY)
    assert "# Eval report" in md


# -- the spin probes ---------------------------------------------------------

_SPIN_LEFT = {
    **GOOD_ROW, "completed": True,
    "yaw_progress_deg": 138.4, "yaw_cmd_deg": 143.2,
}
_SPIN_RIGHT = {
    **GOOD_ROW, "completed": False, "fell": True, "fell_at": 120,
    "yaw_progress_deg": -11.7, "yaw_cmd_deg": -143.2,
}
_SPIN_BATTERY = {**BATTERY, "spin_left": _SPIN_LEFT, "spin_right": _SPIN_RIGHT}


def _section(md: str, heading: str) -> list[str]:
    """The lines of one `## ...` section of the rendered report."""
    lines = md.splitlines()
    rest = lines[lines.index(heading) + 1 :]
    end = next((i for i, line in enumerate(rest) if line.startswith("## ")), len(rest))
    return rest[:end]


def test_the_spin_section_reports_each_direction_separately():
    """The whole point of the pair: a chirality bug is invisible in an
    average over both directions."""
    section = _section(render_markdown(_SPIN_BATTERY), "## Spin probes")

    left = next(line for line in section if line.startswith("| spin_left |"))
    right = next(line for line in section if line.startswith("| spin_right |"))
    assert "138.4" in left and "143.2" in left
    assert "-11.7" in right and "-143.2" in right


def test_the_spin_section_reports_yaw_asked_for_next_to_yaw_delivered():
    section = _section(render_markdown(_SPIN_BATTERY), "## Spin probes")
    header = next(line for line in section if line.startswith("| scenario |"))

    assert "yaw_progress_deg" in header and "yaw_cmd_deg" in header


def test_a_battery_without_spin_rows_renders_no_spin_section():
    """battery.json files written before the spin probes existed."""
    md = render_markdown(BATTERY)
    assert "## Spin probes" not in md


# -- the gait KPIs -----------------------------------------------------------

_WALKED = {
    **GOOD_ROW,
    "swings": 14, "swing_apex_med_m": 0.0312, "swing_apex_p90_m": 0.0455,
    "touchdown_v_med": 0.221, "touchdown_softness_med": 0.283,
}
_STOOD = {
    **GOOD_ROW,
    "swings": 0, "swing_apex_med_m": None, "swing_apex_p90_m": None,
    "touchdown_v_med": None, "touchdown_softness_med": None,
}
_GAIT_BATTERY = {**BATTERY, "stand": _STOOD, "walk_ramp": _WALKED}


def test_the_gait_section_shows_the_apex_and_touchdown_numbers():
    section = _section(render_markdown(_GAIT_BATTERY), "## Gait KPIs")
    row = next(line for line in section if line.startswith("| walk_ramp |"))

    assert "0.031" in row  # median apex
    assert "0.046" in row or "0.045" in row  # p90 apex
    assert "0.28" in row  # touchdown softness


def test_the_gait_section_shows_the_swing_count_behind_each_median():
    """A median over three swings and one over ninety are not the same
    reading, and only the count says which one this is."""
    section = _section(render_markdown(_GAIT_BATTERY), "## Gait KPIs")
    header = next(line for line in section if line.startswith("| scenario |"))
    row = next(line for line in section if line.startswith("| walk_ramp |"))

    assert "swings" in header
    assert "14" in row


def test_a_scenario_that_never_swung_renders_dashes_not_zeros():
    section = _section(render_markdown(_GAIT_BATTERY), "## Gait KPIs")
    row = next(line for line in section if line.startswith("| stand |"))

    assert "| 0 |" in row  # zero swings, stated
    assert "0.000" not in row  # but no apex or speed invented for them


def test_a_battery_without_gait_kpis_renders_no_gait_section():
    """battery.json files written before the gait KPIs existed."""
    assert "## Gait KPIs" not in render_markdown(BATTERY)


# -- the servo tracking error ------------------------------------------------

_TRACKED = {**GOOD_ROW, "tracking_err_rms": 0.0412, "tracking_err_p95": 0.0930}
_UNTRACKED = {**GOOD_ROW, "tracking_err_rms": None, "tracking_err_p95": None}
_TRACK_BATTERY = {**BATTERY, "walk_ramp": _TRACKED, "stand": _UNTRACKED}


def test_the_servo_section_shows_rms_and_p95_per_scenario():
    section = _section(render_markdown(_TRACK_BATTERY), "## Servo tracking")
    header = next(line for line in section if line.startswith("| scenario |"))
    row = next(line for line in section if line.startswith("| walk_ramp |"))

    assert "tracking_err_rms" in header and "tracking_err_p95" in header
    assert "0.0412" in row and "0.0930" in row


def test_a_scenario_that_never_settled_renders_a_dash():
    section = _section(render_markdown(_TRACK_BATTERY), "## Servo tracking")
    row = next(line for line in section if line.startswith("| stand |"))

    assert "| - |" in row
    assert "0.0000" not in row


def test_a_battery_without_a_tracking_error_renders_no_servo_section():
    """battery.json files written before the tracking error existed."""
    assert "## Servo tracking" not in render_markdown(BATTERY)


# -- the gait shape ----------------------------------------------------------

_SHAPED = {
    **GOOD_ROW,
    "speed_frac": 0.912, "heading_drift_deg": -3.45, "lateral_drift_m": 0.0812,
    "support_frac_0": 0.0, "support_frac_1": 0.62, "support_frac_2": 0.38,
    "roll_std_deg": 1.87, "pelvis_sway_cm": 1.42, "step_length_m": 0.1834,
    "landing_x_m_left": 0.21, "landing_y_m_left": 0.0912, "knee_td_rad_left": 0.412,
    "landing_x_m_right": 0.19, "landing_y_m_right": -0.0887, "knee_td_rad_right": 0.398,
}
_UNSHAPED = {
    **GOOD_ROW,
    "speed_frac": None, "heading_drift_deg": None, "lateral_drift_m": None,
    "support_frac_0": None, "support_frac_1": None, "support_frac_2": None,
    "roll_std_deg": None, "pelvis_sway_cm": None, "step_length_m": None,
    "landing_x_m_left": None, "landing_y_m_left": None, "knee_td_rad_left": None,
    "landing_x_m_right": None, "landing_y_m_right": None, "knee_td_rad_right": None,
}
_SHAPE_BATTERY = {**BATTERY, "walk_ramp": _SHAPED, "stand": _UNSHAPED}


def _gait_shape_cells(battery: dict) -> dict[str, dict[str, str]]:
    """The gait shape tables as {scenario: {column: cell}}.

    A column is named by the first word of its header cell. Cells from both
    tables of the section land in one dict per scenario."""
    cells: dict[str, dict[str, str]] = {}
    columns: list[str] = []
    for line in _section(render_markdown(battery), "## Gait shape"):
        if not line.startswith("|") or line.startswith("|---"):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if parts[0] == "scenario":
            columns = [p.split()[0] for p in parts]
            continue
        cells.setdefault(parts[0], {}).update(zip(columns[1:], parts[1:]))
    return cells


def _numbers(cell: str) -> list[float]:
    return [float(v) for v in cell.split("/")]


def test_the_gait_shape_section_shows_the_travel_numbers():
    row = _gait_shape_cells(_SHAPE_BATTERY)["walk_ramp"]

    expected = {
        "speed_frac": [0.912], "heading_drift_deg": [-3.45], "lateral_drift_m": [0.0812],
        "support": [0.0, 0.62, 0.38], "roll_std_deg": [1.87], "pelvis_sway_cm": [1.42],
        "step_length_m": [0.1834],
    }
    for column, want in expected.items():
        assert _numbers(row[column]) == pytest.approx(want, abs=5e-4), column


def test_the_gait_shape_section_shows_left_and_right_side_by_side():
    row = _gait_shape_cells(_SHAPE_BATTERY)["walk_ramp"]

    # Each cell holds the left value, then the right one.
    assert _numbers(row["landing_x_m"]) == pytest.approx([0.21, 0.19], abs=5e-4)
    assert _numbers(row["landing_y_m"]) == pytest.approx([0.0912, -0.0887], abs=5e-4)
    assert _numbers(row["knee_td_rad"]) == pytest.approx([0.412, 0.398], abs=5e-4)


def test_an_unmeasured_gait_shape_value_renders_a_dash():
    section = _section(render_markdown(_SHAPE_BATTERY), "## Gait shape")
    rows = [line for line in section if line.startswith("| stand |")]

    assert len(rows) == 2
    assert all("| - |" in r or "- / -" in r for r in rows)
    assert not any("0.000" in r for r in rows)


def test_a_battery_without_gait_shape_renders_no_gait_shape_section():
    """battery.json files written before the gait-shape metrics existed."""
    assert "## Gait shape" not in render_markdown(BATTERY)


def test_gait_shape_sides_follow_the_keys():
    """A robot whose foot sites carry no side token gets foot0, foot1 keys."""
    row = {
        k.replace("_left", "_foot0").replace("_right", "_foot1"): v
        for k, v in _SHAPED.items()
    }
    section = _section(render_markdown({**BATTERY, "walk_ramp": row}), "## Gait shape")
    header = next(line for line in section if line.startswith("| scenario | landing_x_m"))

    assert "landing_x_m (foot0 / foot1)" in header
    assert "left" not in header


# -- the courses section -----------------------------------------------------

# A courses.json, schema 1, cut to the fields the section reads. Same run and
# checkpoint as BATTERY.
COURSES = {
    "schema": 1,
    "ground_class": "flat",
    "run": "smoke_test_run",
    "checkpoint": "000000102400",
    "checkpoint_step": 102400,
    "robot": "roboto_origin",
    "seeds": 8,
    "seed_base": 0,
    "canonical": True,
    "env_overrides": None,
    "catalogue": {"version": 1, "fingerprint": "ab" * 32, "params_source": "pinned"},
    "warnings": [],
    "timestamp": "2026-07-15T00:00:00+02:00",
    "courses": {
        "straight_10m": {
            "kind": "path", "score_median": 1.919, "score_worst": 1.919, "binding": "tracking",
            "seeds": 8, "completed": 8, "falls": 0,
            "raw_median": {"xte_rms_m": 0.0362, "speed_ratio": 1.041},
            "perfect_unicycle": {"tracking": 1000.0}, "vs_baseline": None,
            "nonfinite": 0, "timeouts": 0,
            "per_seed": [{"seed": i, "outcome": "completed", "score": 1.919} for i in range(8)],
        },
    },
}


def _run_with(tmp_path, *, battery=None, courses=None):
    run_dir = tmp_path / "runs" / "fake_run"
    run_dir.mkdir(parents=True)
    if battery is not None:
        (run_dir / "battery.json").write_text(json.dumps(battery))
    if courses is not None:
        (run_dir / "courses.json").write_text(json.dumps(courses))
    return run_dir


def test_the_report_appends_the_courses_section_when_courses_json_exists(tmp_path):
    md = build_report(_run_with(tmp_path, battery=BATTERY, courses=COURSES))
    assert md.index("## Battery") < md.index("## Attention") < md.index("## Courses")
    assert "| straight_10m | 1.919 | 1.919 | tracking |" in md
    assert "checkpoint mismatch" not in md
    assert build_report(_run_with(tmp_path / "b", battery=BATTERY)) == render_markdown(BATTERY)


def test_the_report_renders_courses_alone_without_battery_json(tmp_path):
    md = build_report(_run_with(tmp_path, courses=COURSES))
    assert md.startswith("# Eval report: smoke_test_run")
    assert "- checkpoint: 000000102400" in md
    assert "no battery.json" in md
    assert "## Courses" in md and "## Battery" not in md and "## Attention" not in md


def test_the_report_warns_when_the_two_checkpoints_differ(tmp_path):
    older = {**BATTERY, "checkpoint": "000000051200"}
    md = build_report(_run_with(tmp_path, battery=older, courses=COURSES))
    assert "checkpoint mismatch" in md
    assert "courses measured 000000102400, battery.json measured 000000051200" in md


def test_eval_report_imports_no_jax():
    code = (
        "import sys, humanoid_lab.eval.report\n"
        "print(sorted(m for m in sys.modules if m == 'jax' or m.startswith('jax.')))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


@pytest.mark.parametrize("field", ["checkpoint_sha256", "config_sha256"])
def test_report_rejects_different_measurements_at_the_same_step(tmp_path, field):
    hashes = {"checkpoint_sha256": "a" * 64, "config_sha256": "b" * 64}
    root = _run_with(tmp_path, battery={**BATTERY, **hashes},
                     courses={**COURSES, **hashes, field: "c" * 64})
    with pytest.raises(ValueError, match=field):
        build_report(root)
