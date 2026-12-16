"""Course results shared by scoring, cache checks and the model-free report."""

import math
from statistics import median

OUTCOMES = ("nonfinite", "settle_fell", "fell", "completed", "timed_out")


def score_summary(seeds: list[dict]) -> dict:
    scores = [s["score"] for s in seeds]
    return {
        "score_median": round(float(median(scores)), 3),
        "score_worst": round(float(min(scores)), 3),
        "seeds": len(seeds),
        "completed": sum(s["outcome"] == "completed" for s in seeds),
        # Settle falls included.
        "falls": sum(s["outcome"] in ("fell", "settle_fell") for s in seeds),
        "timeouts": sum(s["outcome"] == "timed_out" for s in seeds),
        "nonfinite": sum(s["outcome"] == "nonfinite" for s in seeds),
    }


def validate_rows(doc: dict) -> None:
    """Check the recorded scores without loading a model or starting JAX."""
    rows = doc.get("courses")
    count, base = doc.get("seeds"), doc.get("seed_base")
    if not isinstance(rows, dict) or not rows:
        raise ValueError("missing course rows")
    if type(count) is not int or count < 1 or type(base) is not int:
        raise ValueError("invalid course seed range")
    for name, row in rows.items():
        seeds = row.get("per_seed") if isinstance(row, dict) else None
        if not isinstance(seeds, list) or len(seeds) != count:
            raise ValueError(f"{name}: expected {count} seed results")
        for i, seed in enumerate(seeds, start=base):
            if not isinstance(seed, dict) or seed.get("seed") != i or seed.get("outcome") not in OUTCOMES:
                raise ValueError(f"{name}: missing or invalid seed {i}")
            score = seed.get("score")
            if type(score) not in (int, float) or score < 0 or not math.isfinite(score):
                raise ValueError(f"{name}: invalid score for seed {i}")
            if seed["outcome"] != "completed" and score != 0:
                raise ValueError(f"{name}: seed {i} did not complete but scored {score}")
        for key, value in score_summary(seeds).items():
            if row.get(key) != value:
                raise ValueError(f"{name}: {key} disagrees with per_seed")
