"""Exact Reality Check Run Rules V7 scoring & 60-min submission cooldown gate."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class RepetitionResult:
    task_id: str
    is_hidden: bool
    rep_idx: int
    finished: bool
    precision: float = 0.0  # [0, 1] seating precision
    elapsed_s: float = 60.0  # (0, 60]
    partial_progress: float = 0.0  # [0, 1] if not finished
    act_compute_s: float = 0.0  # must stay <= 60s


def score_repetition(r: RepetitionResult) -> float:
    """Finished: 70 + precision * (5 + 10 * log2(60 / time)). Unfinished: < 15."""
    if r.finished:
        p = min(max(float(r.precision), 0.0), 1.0)
        t = min(max(float(r.elapsed_s), 0.25), 60.0)
        return 70.0 + p * (5.0 + 10.0 * math.log2(60.0 / t))
    return min(14.99, min(max(float(r.partial_progress), 0.0), 1.0) * 14.99)


def score_suite(results: Sequence[RepetitionResult]) -> dict[str, float | bool]:
    """Total = (sum(2 public tasks) + 1.5 * sum(4 hidden tasks)) / 8."""
    by_task: dict[str, list[RepetitionResult]] = {}
    for r in results:
        by_task.setdefault(r.task_id, []).append(r)

    pub = [
        sum(score_repetition(x) for x in reps) / len(reps)
        for reps in by_task.values()
        if not reps[0].is_hidden
    ]
    hid = [
        sum(score_repetition(x) for x in reps) / len(reps)
        for reps in by_task.values()
        if reps[0].is_hidden
    ]
    total = (sum(pub) + 1.5 * sum(hid)) / 8.0
    pub_avg = sum(pub) / len(pub) if pub else 0.0
    hid_avg = sum(hid) / len(hid) if hid else 0.0
    max_act_s = max((r.act_compute_s for r in results), default=0.0)
    return {
        "total_points": total,
        "public_mean": pub_avg,
        "hidden_mean": hid_avg,
        "ood_gap": hid_avg - pub_avg,
        "max_act_s": max_act_s,
        "act_budget_ok": max_act_s <= 60.0,
    }


class SubmissionGate:
    """Prevents burning the 60-min shared team cooldown on regressions or slow runs."""

    def __init__(self, *, cooldown_s: float = 3600.0, min_gain_pts: float = 3.0) -> None:
        self.cooldown_s = cooldown_s
        self.min_gain_pts = min_gain_pts
        self.last_submit_s: float | None = None
        self.best_submitted_pts: float = -1.0

    def allow(self, *, now_s: float, score_pts: float, act_budget_ok: bool) -> tuple[bool, str]:
        if not act_budget_ok:
            return False, "blocked: /act exceeded 60s budget"
        if self.last_submit_s is not None and (now_s - self.last_submit_s) < self.cooldown_s:
            rem = int(self.cooldown_s - (now_s - self.last_submit_s))
            return False, f"blocked: cooldown active ({rem}s left)"
        if self.best_submitted_pts >= 0 and (score_pts - self.best_submitted_pts) < self.min_gain_pts:
            return False, f"blocked: gain {score_pts - self.best_submitted_pts:+.2f} < {self.min_gain_pts}"
        return True, "approved"

    def record(self, *, now_s: float, score_pts: float) -> None:
        self.last_submit_s = now_s
        self.best_submitted_pts = max(self.best_submitted_pts, score_pts)
