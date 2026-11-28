"""Checks over cycle tables: Tier A invariants, regression diffs against a baseline, Tier B primitives.

Every check returns `CheckResult`s, one per scope (a branch, or the whole run), so a review
can list exactly what failed. Thresholds are arguments: nothing here knows about case
families, and the defaults only encode generic invariants (finite numbers, a converged solve).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from ..report import BranchResult, ExperimentReport
from ..results import SavedRun
from .tables import DEFAULT_NORM_ESTIMATORS, Table, _finite, _number, cycle_zero, fit_convergence_rate

__all__ = [
    "DEFAULT_ALLOWED_WARNINGS",
    "CheckResult",
    "Status",
    "check_convergence_rate",
    "check_effectivity_stability",
    "check_invariants",
    "check_monotone",
    "check_threshold",
    "diff_runs",
    "summarize_checks",
    "worst_status",
]

Status = Literal["pass", "warn", "fail"]
_ORDER = {"pass": 0, "warn": 1, "fail": 2}

DEFAULT_ALLOWED_WARNINGS: tuple[str, ...] = ("boundary_error_bound",)
"""Warning substrings (or regexes) that are expected and do not count as anomalies."""

DEFAULT_FINITE_COLUMNS: tuple[str, ...] = (
    "n_nodes", "n_elements", "eta_total", "l2_error", "h1_error", "energy_error", "l2_exact",
    "energy_exact", "max_error", "mean_ratio_min", "mean_ratio_p05", "solve_residual",
)


@dataclass(frozen=True)
class CheckResult:
    """The outcome of one check on one scope (e.g. `"case=planar refiner=red_green"` or `"run"`)."""

    name: str
    status: Status
    scope: str
    message: str = ""
    details: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["details"] = dict(self.details)
        return d


def worst_status(results: Iterable[CheckResult]) -> Status:
    worst: Status = "pass"
    for r in results:
        if _ORDER[r.status] > _ORDER[worst]:
            worst = r.status
    return worst


def summarize_checks(results: Iterable[CheckResult]) -> dict[str, dict[str, Any]]:
    """Per check name: counts of pass / warn / fail and the non-passing results, in input order."""
    out: dict[str, dict[str, Any]] = {}
    for r in results:
        s = out.setdefault(r.name, {"pass": 0, "warn": 0, "fail": 0, "status": "pass", "issues": []})
        s[r.status] += 1
        if _ORDER[r.status] > _ORDER[s["status"]]:
            s["status"] = r.status
        if r.status != "pass":
            s["issues"].append(r)
    return out


def _scope(table: Table, key: tuple[str, ...]) -> str:
    return " ".join(f"{k}={v}" for k, v in zip(table.keys, key)) or "run"


def _matches(warning: str, allowed: Sequence[str | re.Pattern[str]]) -> bool:
    for pattern in allowed:
        if isinstance(pattern, re.Pattern):
            if pattern.search(warning):
                return True
        elif pattern in warning:
            return True
    return False


def _fmt(v: Any) -> str:
    f = _number(v)
    if f is None:
        return str(v)
    if math.isnan(f):
        return "nan"
    if math.isinf(f):
        return "inf" if f > 0 else "-inf"
    if abs(f) < 1e15 and f == int(f):
        return str(int(f))
    return f"{f:.4g}"


def _is_finite(v: Any) -> bool:
    f = _number(v)
    return f is not None and math.isfinite(f)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _non_negative(name: str, v: Any) -> None:
    _require(_is_finite(v) and v >= 0, f"{name} must be a finite number >= 0, got {v!r}")


def _status_arg(name: str, v: Any) -> None:
    _require(v in _ORDER, f"{name} must be one of {sorted(_ORDER)}, got {v!r}")


def _select_rows(group: list[dict[str, Any]], cycle: Literal["all", "first", "final"] | int) -> list[dict[str, Any]]:
    if cycle == "all":
        return group
    if cycle == "first":
        zero = cycle_zero(group)
        return [zero] if zero is not None else []   # type: ignore[list-item]
    if cycle == "final":
        return group[-1:]
    return [r for r in group if r.get("cycle") == cycle]


# ---------------------------------------------------------------------------------------------
# Tier A: invariants every run should satisfy
# ---------------------------------------------------------------------------------------------


def check_invariants(
    table: Table,
    *,
    saved: SavedRun | ExperimentReport | None = None,
    evaluation: ExperimentReport | None = None,
    finite_columns: Sequence[str] = DEFAULT_FINITE_COLUMNS,
    residual_tolerance: float = 1e-8,
    allowed_warnings: Sequence[str | re.Pattern[str]] = DEFAULT_ALLOWED_WARNINGS,
    quality_warn: float = 0.7,
    quality_fail: float = 0.3,
    min_quality_warn: float = 0.5,
    min_quality_fail: float = 0.1,
    require_cycles: bool = True,
) -> list[CheckResult]:
    """Tier A checks of a `cycle_table`, one result per branch (plus one per failed saved branch).

    - `branch_succeeded`: every branch of `saved` (when given) finished without an error.
    - `cycles_present` (with `require_cycles`): every successful branch gave at least one
      cycle (`table.meta["empty_branches"]`; a cycle extractor that does not fit the saved
      layout gives none).
    - `evaluation_succeeded`: no evaluation branch failed (`evaluation`, when given, or
      `table.meta["evaluation_failures"]`).
    - `evaluation_complete`: when the table was built with an evaluation, every cycle has
      each measurement `ok`, or explicitly `disabled` / `not_applicable`; `failed`,
      `missing_input` and `absent` fail.
    - `finite_values`: the `finite_columns` that are present are finite (missing values are skipped).
    - `solver_residual`: `solve_residual <= residual_tolerance` where reported.
    - `no_unexpected_warnings` (warn): stage warnings not matching `allowed_warnings`
      (substrings or compiled regexes).
    - `mesh_growth`: a cycle whose adapt status is `adapted` has more tets in the next cycle.
    - `quality_retention`: final `mean_ratio_p05` / cycle 0 at least `quality_warn` (warn) and
      `quality_fail` (fail); the same for `mean_ratio_min` with `min_quality_warn` / `min_quality_fail`.
    """
    _non_negative("residual_tolerance", residual_tolerance)
    for warn_name, warn_at, fail_name, fail_at in (("quality_warn", quality_warn, "quality_fail", quality_fail),
                                                   ("min_quality_warn", min_quality_warn, "min_quality_fail", min_quality_fail)):
        _non_negative(warn_name, warn_at)
        _non_negative(fail_name, fail_at)
        _require(fail_at <= warn_at, f"{fail_name} ({fail_at}) must not exceed {warn_name} ({warn_at})")

    results: list[CheckResult] = []
    if saved is not None:
        branches: list[BranchResult] = list(saved.branches)
        failed = [b for b in branches if not b.ok]
        for b in failed:
            labels = " ".join(f"{k}={v}" for k, v in b.choice_labels.items())
            results.append(CheckResult("branch_succeeded", "fail", labels or f"branch {b.index}", str(b.error or "")[:300]))
        if not failed:
            results.append(CheckResult("branch_succeeded", "pass", "run", f"{len(branches)} branches"))

    if require_cycles:
        empty = table.meta.get("empty_branches") or []
        for e in empty:
            labels = " ".join(f"{k}={v}" for k, v in (e.get("labels") or {}).items())
            results.append(CheckResult("cycles_present", "fail", labels or f"branch {e.get('branch')}",
                                       "the branch succeeded but gave no cycles (does the cycle extractor fit its outputs?)"))
        if not empty and "empty_branches" in table.meta:
            results.append(CheckResult("cycles_present", "pass", "run"))

    eval_failures: dict[str, str] = dict(table.meta.get("evaluation_failures") or {})
    if evaluation is not None:
        from ..results import SOURCE_BRANCH

        for eb in evaluation.branches:
            if not eb.ok:
                eval_failures.setdefault(eb.choice_labels.get(SOURCE_BRANCH, str(eb.index)), str(eb.error or "failed"))
    if evaluation is not None or table.meta.get("evaluated"):
        for source, error in sorted(eval_failures.items()):
            results.append(CheckResult("evaluation_succeeded", "fail", f"source_branch={source}", error[:300]))
        if not eval_failures:
            results.append(CheckResult("evaluation_succeeded", "pass", "run"))

    for key, group in table.groups().items():
        scope = _scope(table, key)
        if table.meta.get("evaluated"):
            incomplete = []
            for r in group:
                for col in ("diff_status", "stats_status"):
                    st = r.get(col)
                    if st not in ("ok", "disabled", "not_applicable"):
                        incomplete.append(f"cycle {r.get('cycle')} {col}={st}")
            error = next((r.get("_evaluation_error") for r in group if r.get("_evaluation_error")), None)
            msg = "; ".join(incomplete[:5]) + (f" (+{len(incomplete) - 5} more)" if len(incomplete) > 5 else "")
            if error:
                msg += f"; evaluation error: {str(error)[:200]}"
            results.append(CheckResult("evaluation_complete", "fail" if incomplete else "pass", scope, msg,
                                       {"count": len(incomplete)}))

        bad = []
        for r in group:
            for col in finite_columns:
                v = r.get(col)
                if v is None:
                    continue
                if not _is_finite(v):
                    bad.append(f"cycle {r.get('cycle')} {col}={_fmt(v)}")
        results.append(CheckResult("finite_values", "fail" if bad else "pass", scope,
                                   "; ".join(bad[:5]) + (f" (+{len(bad) - 5} more)" if len(bad) > 5 else ""),
                                   {"count": len(bad)}))

        residuals = [(r.get("cycle"), _number(r.get("solve_residual"))) for r in group]
        high = [(c, v) for c, v in residuals if v is not None and not (v <= residual_tolerance)]
        if any(v is not None for _, v in residuals):
            worst = max((v for _, v in residuals if v is not None and math.isfinite(v)), default=math.nan)
            results.append(CheckResult(
                "solver_residual", "fail" if high else "pass", scope,
                ", ".join(f"cycle {c}: {_fmt(v)}" for c, v in high) or f"max {_fmt(worst)}",
                {"tolerance": residual_tolerance, "max": worst},
            ))

        unexpected: list[str] = []
        for r in group:
            for stage, warnings in (r.get("_warnings") or {}).items():
                for w in warnings:
                    if not _matches(w, allowed_warnings):
                        unexpected.append(f"cycle {r.get('cycle')} {stage}: {w}")
        results.append(CheckResult("no_unexpected_warnings", "warn" if unexpected else "pass", scope,
                                   "; ".join(unexpected[:3]) + (f" (+{len(unexpected) - 3} more)" if len(unexpected) > 3 else ""),
                                   {"warnings": unexpected}))

        shrink = []
        for a, b in zip(group, group[1:]):
            na, nb = _number(a.get("n_elements")), _number(b.get("n_elements"))
            if a.get("adapt_status") == "adapted" and na is not None and nb is not None and not nb > na:
                shrink.append(f"cycle {a.get('cycle')}: {_fmt(na)} -> {_fmt(nb)}")
        results.append(CheckResult("mesh_growth", "fail" if shrink else "pass", scope, "; ".join(shrink)))

        first, last = cycle_zero(group), group[-1]
        msgs, status = [], "pass"
        details: dict[str, Any] = {}
        for col, warn_at, fail_at in (("mean_ratio_p05", quality_warn, quality_fail), ("mean_ratio_min", min_quality_warn, min_quality_fail)):
            a, b = (_number(first.get(col)) if first is not None else None), _number(last.get(col))
            if a is None or b is None or not math.isfinite(a) or not math.isfinite(b) or a <= 0:
                continue
            ratio = b / a
            details[f"{col}_retention"] = ratio
            if ratio < fail_at:
                status = "fail"
                msgs.append(f"{col} {_fmt(a)} -> {_fmt(b)} ({ratio:.2f}x < {fail_at})")
            elif ratio < warn_at:
                status = "warn" if status == "pass" else status
                msgs.append(f"{col} {_fmt(a)} -> {_fmt(b)} ({ratio:.2f}x < {warn_at})")
        if details:
            results.append(CheckResult("quality_retention", status, scope, "; ".join(msgs), details))  # type: ignore[arg-type]
    return results


# ---------------------------------------------------------------------------------------------
# Regression: compare against an earlier saved run
# ---------------------------------------------------------------------------------------------


def _rel(a: float | None, b: float | None) -> float:
    """(a - b) / |b| for finite numbers (0 when both are 0, inf when only b is), else NaN."""
    if a is None or b is None or not math.isfinite(a) or not math.isfinite(b):
        return math.nan
    if a == b:
        return 0.0
    return (a - b) / abs(b) if b != 0 else math.copysign(math.inf, a - b)


def _availability(a: Any, b: Any) -> str | None:
    """None when both values are finite numbers; "skip" when both are missing (not measured in
    either run); else a description of what is unavailable or invalid."""
    fa, fb = _number(a), _number(b)
    if a is None and b is None:
        return "skip"
    ok_a, ok_b = fa is not None and math.isfinite(fa), fb is not None and math.isfinite(fb)
    if ok_a and ok_b:
        return None
    if not ok_a and not ok_b:
        return f"invalid in both runs ({_fmt(b)} -> {_fmt(a)})"
    return f"{'current' if not ok_a else 'baseline'} value unavailable or invalid ({_fmt(b)} -> {_fmt(a)})"


def diff_runs(
    current: Table,
    baseline: Table,
    *,
    error_columns: Sequence[str] = ("l2_error", "h1_error", "energy_error"),
    cycle0_rtol: float = 1e-6,
    final_rtol: float = 0.05,
    quality_rtol: float = 0.05,
    atol: float = 1e-12,
    timing_ratio: float | None = 2.0,
    timing_columns: Sequence[str] = ("estimate_time_s", "refine_time_s", "solve_time_s"),
    unmatched_status: Status = "fail",
) -> list[CheckResult]:
    """Regression check of `current` against `baseline`, branches matched 1-to-1 on their choice labels.

    - `regression_match`: both tables must have the same choice columns and every key must
      identify one branch in each (else a single `fail` and nothing is compared). Branches in
      only one run get `unmatched_status` (default `fail`), saying which run lacks them.
    - `regression_cycle0` (fail): the rows with `cycle == 0` must agree tightly (same
      `n_nodes` / `n_elements`, `error_columns` within `atol + cycle0_rtol * |baseline|`):
      the initial mesh and first solve do not depend on AMR. A missing cycle 0 fails.
    - `regression_final`: final cycle. Errors worse by more than `atol + final_rtol * |baseline|`
      fail, better by more than that warn (a change worth a look); a different cycle count,
      stop status or `n_nodes` (beyond `final_rtol`) warns; `mean_ratio_p05` lower by more than
      `quality_rtol` warns.
    - A compared metric that is missing, NaN or infinite in one run but finite in the other
      (or invalid in both) fails; metrics missing from both runs are skipped.
    - `regression_timing` (warn): summed timings slower than `timing_ratio` times the baseline
      (skipped with `timing_ratio=None`; timings are noisy).

    `details["deltas"]` holds relative changes (current - baseline) / |baseline| per metric.
    """
    for name, v in (("cycle0_rtol", cycle0_rtol), ("final_rtol", final_rtol), ("quality_rtol", quality_rtol), ("atol", atol)):
        _non_negative(name, v)
    if timing_ratio is not None:
        _require(_is_finite(timing_ratio) and timing_ratio > 0, f"timing_ratio must be a finite number > 0, got {timing_ratio!r}")
    _status_arg("unmatched_status", unmatched_status)

    if set(current.keys) != set(baseline.keys):
        only_c = sorted(set(current.keys) - set(baseline.keys))
        only_b = sorted(set(baseline.keys) - set(current.keys))
        return [CheckResult("regression_match", "fail", "run",
                            f"the choice columns differ (only current: {only_c}, only baseline: {only_b}); "
                            "branches cannot be matched 1-to-1", {"only_current": only_c, "only_baseline": only_b})]
    keys = tuple(current.keys)
    try:
        cur = Table(current.rows, keys).groups()
        base = Table(baseline.rows, keys).groups()
    except ValueError as error:
        return [CheckResult("regression_match", "fail", "run", f"branches cannot be matched 1-to-1: {error}")]

    def close(a: float, b: float, rtol: float) -> bool:
        return abs(a - b) <= atol + rtol * abs(b)

    keyed = Table([], keys)
    results: list[CheckResult] = []
    for key in sorted(set(cur) | set(base)):
        scope = _scope(keyed, key)
        if key not in base or key not in cur:
            results.append(CheckResult("regression_match", unmatched_status, scope,
                                       "only in the current run (missing from the baseline)" if key not in base
                                       else "only in the baseline (missing from the current run)"))
            continue
        c_rows, b_rows = cur[key], base[key]

        # Cycle 0: tight.
        c0, b0 = cycle_zero(c_rows), cycle_zero(b_rows)
        problems: list[str] = []
        deltas: dict[str, float] = {}
        if c0 is None or b0 is None:
            missing = " and ".join(n for n, r in (("current", c0), ("baseline", b0)) if r is None)
            problems.append(f"no cycle 0 in the {missing} run")
        else:
            for col in ("n_nodes", "n_elements"):
                why = _availability(c0.get(col), b0.get(col))
                if why == "skip":
                    continue
                if why is not None:
                    problems.append(f"{col}: {why}")
                elif _number(c0.get(col)) != _number(b0.get(col)):
                    problems.append(f"{col} {_fmt(b0.get(col))} -> {_fmt(c0.get(col))}")
            for col in error_columns:
                a, b = c0.get(col), b0.get(col)
                why = _availability(a, b)
                if why == "skip":
                    continue
                if why is not None:
                    problems.append(f"{col}: {why}")
                    continue
                d = _rel(_number(a), _number(b))
                deltas[col] = d
                if not close(_number(a), _number(b), cycle0_rtol):  # type: ignore[arg-type]
                    problems.append(f"{col} {_fmt(b)} -> {_fmt(a)} ({d:+.2e})")
        results.append(CheckResult("regression_cycle0", "fail" if problems else "pass", scope, "; ".join(problems), {"deltas": deltas}))

        # Final cycle: summary.
        cf, bf = c_rows[-1], b_rows[-1]
        status: Status = "pass"
        notes: list[str] = []
        deltas = {}

        def worse(new: Status) -> None:
            nonlocal status
            if _ORDER[new] > _ORDER[status]:
                status = new

        if len(c_rows) != len(b_rows) or cf.get("cycle") != bf.get("cycle"):
            worse("warn")
            notes.append(f"cycles {len(b_rows)} -> {len(c_rows)} (final cycle {bf.get('cycle')} -> {cf.get('cycle')})")
        if str(cf.get("branch_status")) != str(bf.get("branch_status")):
            worse("warn")
            notes.append(f"status {bf.get('branch_status')} -> {cf.get('branch_status')}")
        for col, rtol, kind in (("n_nodes", final_rtol, "size"), *((c, final_rtol, "error") for c in error_columns),
                                ("mean_ratio_p05", quality_rtol, "quality")):
            a, b = cf.get(col), bf.get(col)
            why = _availability(a, b)
            if why == "skip":
                continue
            if why is not None:
                worse("fail")
                notes.append(f"{col}: {why}")
                continue
            fa, fb = _number(a), _number(b)
            d = _rel(fa, fb)
            deltas[col] = d
            if close(fa, fb, rtol):  # type: ignore[arg-type]
                continue
            if kind == "size":
                worse("warn")
                notes.append(f"n_nodes {_fmt(b)} -> {_fmt(a)} ({d:+.1%})")
            elif kind == "error":
                if fa > fb:  # type: ignore[operator]
                    worse("fail")
                    notes.append(f"{col} worse {_fmt(b)} -> {_fmt(a)} ({d:+.1%})")
                else:
                    worse("warn")
                    notes.append(f"{col} better {_fmt(b)} -> {_fmt(a)} ({d:+.1%})")
            elif fa < fb:  # type: ignore[operator]
                worse("warn")
                notes.append(f"mean_ratio_p05 {_fmt(b)} -> {_fmt(a)} ({d:+.1%})")
        results.append(CheckResult("regression_final", status, scope, "; ".join(notes), {"deltas": deltas}))

        if timing_ratio is not None:
            slow, ratios = [], {}
            for col in timing_columns:
                a, b = sum(_finite(r.get(col) for r in c_rows)), sum(_finite(r.get(col) for r in b_rows))
                if b > 0:
                    ratios[col] = a / b
                    if a / b > timing_ratio:
                        slow.append(f"{col} {b:.3g}s -> {a:.3g}s ({a / b:.1f}x)")
            results.append(CheckResult("regression_timing", "warn" if slow else "pass", scope, "; ".join(slow), {"ratios": ratios}))
    return results


# ---------------------------------------------------------------------------------------------
# Tier B: opt-in primitives with caller-chosen thresholds
# ---------------------------------------------------------------------------------------------


def check_threshold(
    table: Table,
    column: str,
    *,
    max: float | None = None,  # noqa: A002 - mirrors the column bound
    min: float | None = None,  # noqa: A002
    cycle: Literal["all", "first", "final"] | int = "final",
    where: Callable[[Mapping[str, Any]], bool] | None = None,
    status: Status = "fail",
    name: str | None = None,
) -> list[CheckResult]:
    """`min <= row[column] <= max` on the selected cycles of every branch (`where` filters rows).

    `cycle` is `"all"`, `"first"` (the row with `cycle == 0`), `"final"` or a cycle number.
    Missing values are skipped; a value that is not a finite number (NaN, +-inf, text) fails
    whatever the bounds. One result per branch with at least one value.
    """
    if max is None and min is None:
        raise ValueError("check_threshold needs max= or min=")
    for bound_name, bound in (("min", min), ("max", max)):
        _require(bound is None or (_number(bound) is not None and not math.isnan(bound)),
                 f"{bound_name} must be a number (not NaN) or None, got {bound!r}")
    _require(min is None or max is None or min <= max, f"min ({min}) must not exceed max ({max})")
    _status_arg("status", status)
    label = name or f"threshold:{column}"
    results = []
    for key, group in table.groups().items():
        rows = [r for r in _select_rows(group, cycle) if where is None or where(r)]
        values = [(r.get("cycle"), _number(r.get(column))) for r in rows if r.get(column) is not None]
        if not values:
            continue
        bad = [(c, v) for c, v in values
               if v is None or not math.isfinite(v) or not ((min is None or v >= min) and (max is None or v <= max))]
        results.append(CheckResult(label, status if bad else "pass", _scope(table, key),
                                   ", ".join(f"cycle {c}: {_fmt(v)}" for c, v in bad),
                                   {"min": min, "max": max, "values": [v for _, v in values]}))
    return results


def check_effectivity_stability(
    table: Table,
    *,
    max_spread: float,
    min_value: float | None = None,
    max_value: float | None = None,
    column: str = "effectivity_energy",
    skip_cycles: int = 1,
    min_samples: int = 2,
    norm_estimators: Sequence[str] | None = DEFAULT_NORM_ESTIMATORS,
    status: Status = "warn",
    insufficient_status: Status = "warn",
    name: str = "effectivity_stability",
) -> list[CheckResult]:
    """Per branch: the finite `column` values from cycle `skip_cycles` on vary by at most `max_spread` (max / min).

    Optionally each value must also lie in `[min_value, max_value]`. A branch needs at least
    `min_samples` (at least 2) finite values; with fewer it gets `insufficient_status` ("insufficient
    evidence"), not a pass. Branches with no finite value whose estimator
    (`estimator_method`) is not in `norm_estimators` are skipped: their effectivity is NaN by
    design (e.g. `trajectory`); `norm_estimators=None` skips no branch.
    """
    _require(_is_finite(max_spread) and max_spread >= 1, f"max_spread must be a finite number >= 1, got {max_spread!r}")
    _require(isinstance(min_samples, int) and not isinstance(min_samples, bool) and min_samples >= 2,
             f"min_samples must be an int >= 2 (one value has no spread), got {min_samples!r}")
    _require(isinstance(skip_cycles, int) and not isinstance(skip_cycles, bool) and skip_cycles >= 0,
             f"skip_cycles must be an int >= 0, got {skip_cycles!r}")
    for bound_name, bound in (("min_value", min_value), ("max_value", max_value)):
        _require(bound is None or _is_finite(bound), f"{bound_name} must be finite or None, got {bound!r}")
    _require(min_value is None or max_value is None or min_value <= max_value, "min_value must not exceed max_value")
    _status_arg("status", status)
    _status_arg("insufficient_status", insufficient_status)
    allowed = None if norm_estimators is None else set(norm_estimators)
    results = []
    for key, group in table.groups().items():
        scope = _scope(table, key)
        rows = [r for r in group if (_number(r.get("cycle")) or 0) >= skip_cycles]
        vals = [(r.get("cycle"), _number(r.get(column))) for r in rows]
        vals = [(c, v) for c, v in vals if v is not None and math.isfinite(v)]
        if not vals and allowed is not None and all(r.get("estimator_method") not in allowed for r in group):
            continue
        if len(vals) < min_samples:
            results.append(CheckResult(name, insufficient_status, scope,
                                       f"insufficient evidence: {len(vals)} finite values from cycle {skip_cycles} on "
                                       f"(need {min_samples})", {"samples": len(vals)}))
            continue
        lo, hi = min(v for _, v in vals), max(v for _, v in vals)
        spread = hi / lo if lo > 0 else math.inf
        notes = []
        if spread > max_spread:
            notes.append(f"spread {_fmt(spread)} > {max_spread} ({_fmt(lo)}..{_fmt(hi)})")
        out_of_range = [(c, v) for c, v in vals if (min_value is not None and v < min_value) or (max_value is not None and v > max_value)]
        if out_of_range:
            notes.append("outside range: " + ", ".join(f"cycle {c}: {_fmt(v)}" for c, v in out_of_range))
        results.append(CheckResult(name, status if notes else "pass", scope, "; ".join(notes),
                                   {"min": lo, "max": hi, "spread": spread, "samples": len(vals)}))
    return results


def check_convergence_rate(
    table: Table,
    *,
    column: str = "l2_error",
    dofs: str = "n_nodes",
    min_rate_h: float | None = None,
    max_rate_h: float | None = None,
    last_k: int | None = 3,
    where: Callable[[Mapping[str, Any]], bool] | None = None,
    status: Status = "fail",
    name: str | None = None,
) -> list[CheckResult]:
    """The observed slope vs N^(1/3) (`rate_h`, see `fit_convergence_rate`) lies in `[min_rate_h, max_rate_h]`.

    Branches with fewer than two usable points warn (nothing to fit).
    """
    for bound_name, bound in (("min_rate_h", min_rate_h), ("max_rate_h", max_rate_h)):
        _require(bound is None or _is_finite(bound), f"{bound_name} must be finite or None, got {bound!r}")
    _require(min_rate_h is None or max_rate_h is None or min_rate_h <= max_rate_h, "min_rate_h must not exceed max_rate_h")
    _status_arg("status", status)
    label = name or f"rate:{column}"
    results = []
    for key, group in table.groups().items():
        rows = [r for r in group if where is None or where(r)]
        fit = fit_convergence_rate([r.get(dofs) for r in rows], [r.get(column) for r in rows], last_k=last_k)
        scope = _scope(table, key)
        if not fit.ok:
            results.append(CheckResult(label, "warn", scope, f"only {fit.n_points} usable points"))
            continue
        bad = (min_rate_h is not None and fit.rate_h < min_rate_h) or (max_rate_h is not None and fit.rate_h > max_rate_h)
        results.append(CheckResult(label, status if bad else "pass", scope, f"rate_h {fit.rate_h:.2f}" if bad else "",
                                   {"rate_h": fit.rate_h, "slope": fit.slope, "r2": fit.r2, "points": fit.n_points}))
    return results


def check_monotone(
    table: Table,
    column: str,
    *,
    decreasing: bool = True,
    rtol: float = 0.0,
    where: Callable[[Mapping[str, Any]], bool] | None = None,
    status: Status = "warn",
    name: str | None = None,
) -> list[CheckResult]:
    """`column` does not increase (or decrease, with `decreasing=False`) by more than `rtol` between cycles.

    `where` filters rows (e.g. one case family); branches with fewer than two finite values are skipped.
    """
    _non_negative("rtol", rtol)
    _status_arg("status", status)
    label = name or f"monotone:{column}"
    results = []
    for key, group in table.groups().items():
        vals = [(r.get("cycle"), _number(r.get(column))) for r in group if where is None or where(r)]
        vals = [(c, v) for c, v in vals if v is not None and math.isfinite(v)]
        if len(vals) < 2:
            continue
        bad = []
        for (c0, a), (c1, b) in zip(vals, vals[1:]):
            grew = b > a * (1 + rtol) if decreasing else b < a * (1 - rtol)
            if grew:
                bad.append(f"cycle {c0}->{c1}: {_fmt(a)} -> {_fmt(b)}")
        results.append(CheckResult(label, status if bad else "pass", _scope(table, key), "; ".join(bad)))
    return results
