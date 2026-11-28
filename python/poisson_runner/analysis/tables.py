"""Cycle and branch tables of AMR runs, and the cached evaluation stages that fill them.

A `Table` is a list of plain dict rows plus the names of the choice columns that identify a
branch (`keys`). Nothing here needs numpy or pandas; `Table.to_dataframe()` imports pandas
lazily.
"""

from __future__ import annotations

import csv
import math
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..cache import Artifact
from ..driver import RunContext
from ..report import BranchResult, ExperimentReport, _Names
from ..results import SOURCE_BRANCH, SavedRun, evaluate
from ..stages import AmrCycle, diff_solution, mesh_stats

__all__ = [
    "BRANCH_COLUMNS",
    "CYCLE_COLUMNS",
    "DEFAULT_NORM_ESTIMATORS",
    "Table",
    "add_derived_metrics",
    "amr_cycles",
    "boundary_error_bound",
    "branch_table",
    "choice_columns",
    "cycle_table",
    "cycle_zero",
    "evaluate_cycles",
    "fit_convergence_rate",
    "ConvergenceFit",
    "history_cycles",
]

DEFAULT_NORM_ESTIMATORS: tuple[str, ...] = ("kelly", "recovery", "residual")
"""Estimators whose total estimates an error norm, so `eta_total / energy_error` is an effectivity."""

NAN = float("nan")

# Columns copied from the info of the analysis stages (diff_solution, mesh_stats).
_DIFF_COLUMNS = (
    "l2_error", "h1_error", "energy_error", "l2_exact", "h1_exact", "energy_exact", "max_error",
    "metal_potential_error", "measured_volume", "excluded_elements", "metal_elements", "skipped_points",
    "exclusion_radius",
)
_STATS_COLUMNS = (
    "n_nodes", "n_elements", "mean_ratio_min", "mean_ratio_p05", "mean_ratio_median", "mean_ratio_mean",
    "volume_min", "volume_max", "volume_total", "h_min", "h_max",
)


@dataclass
class Table:
    """Rows of one analysis level (one row per cycle, or per branch) and the choice columns `keys`.

    `meta` holds facts about the run that are not rows, such as branches that gave no cycles
    or evaluation branches that failed (`cycle_table` fills it; `check_invariants` reads it).
    """

    rows: list[dict[str, Any]]
    keys: tuple[str, ...] = ()
    meta: dict[str, Any] = field(default_factory=dict)

    def __iter__(self):
        return iter(self.rows)

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def columns(self) -> list[str]:
        """Every column, in first-seen order."""
        seen: dict[str, None] = {}
        for row in self.rows:
            for k in row:
                seen.setdefault(k, None)
        return list(seen)

    def key_of(self, row: Mapping[str, Any]) -> tuple[str, ...]:
        return tuple(str(row.get(k, "")) for k in self.keys)

    def groups(self) -> dict[tuple[str, ...], list[dict[str, Any]]]:
        """Rows per branch (by `keys`), each group sorted by `cycle` when present, groups sorted by key.

        Raises `ValueError` when the key does not identify one branch: two different `branch`
        values share a key (their choice labels collide), or a group repeats a cycle index.
        """
        out: dict[tuple[str, ...], list[dict[str, Any]]] = {}
        for row in self.rows:
            out.setdefault(self.key_of(row), []).append(row)
        for key, rows in out.items():
            branches = {str(r["branch"]) for r in rows if r.get("branch") is not None}
            if len(branches) > 1:
                raise ValueError(f"branches {sorted(branches)} share the choice labels {_scope_text(self.keys, key)}: "
                                 "the key does not identify one branch")
            cycles = [r.get("cycle") for r in rows if r.get("cycle") is not None]
            if len(cycles) != len(set(cycles)):
                dup = sorted({c for c in cycles if cycles.count(c) > 1})
                raise ValueError(f"branch {_scope_text(self.keys, key)} repeats cycles {dup}")
            rows.sort(key=lambda r: r.get("cycle", 0))
        return dict(sorted(out.items()))

    def where(self, predicate: Callable[[Mapping[str, Any]], bool] | None = None, **labels: Any) -> Table:
        """The rows matching `predicate` and the given column values (compared as strings)."""
        want = {k: str(v) for k, v in labels.items()}
        rows = [r for r in self.rows if all(str(r.get(k)) == v for k, v in want.items()) and (predicate is None or predicate(r))]
        return Table(rows, self.keys, dict(self.meta))

    def to_dataframe(self) -> Any:
        import pandas as pd  # lazily: the rest of the package needs only the standard library

        return pd.DataFrame(self.rows, columns=self.columns)

    def write_csv(self, path: str | os.PathLike[str]) -> Path:
        """Write the rows as CSV (lists joined with `; `, missing values and NaN as empty cells)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        columns = [c for c in self.columns if not c.startswith("_")]

        def cell(v: Any) -> Any:
            if v is None or (isinstance(v, float) and not math.isfinite(v)):
                return "" if v is None or math.isnan(v) else repr(v)
            if isinstance(v, (list, tuple)):
                return "; ".join(str(x) for x in v)
            return v

        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for row in self.rows:
                writer.writerow({c: cell(row.get(c)) for c in columns})
        return out


def _scope_text(keys: Sequence[str], key: Sequence[str]) -> str:
    return " ".join(f"{k}={v}" for k, v in zip(keys, key)) or "run"


# ---------------------------------------------------------------------------------------------
# Cycle extractors: a branch -> its list of cycles, each a mapping with the AmrCycle fields.
# ---------------------------------------------------------------------------------------------


def _cycle_dict(c: Any) -> dict[str, Any]:
    if isinstance(c, AmrCycle):
        return {
            "cycle": c.cycle,
            "mesh": c.mesh,
            "solution": c.solution,
            "adapt_status": c.adapt_status,
            "eta": c.eta,
            "marked": c.marked,
            "parents": c.parents,
            "solve_info": c.solve_info,
            "adapt_info": c.adapt_info,
        }
    if isinstance(c, Mapping):
        return dict(c)
    raise TypeError(f"a cycle must be an AmrCycle or a mapping, got {type(c).__name__}")


def amr_cycles(branch: BranchResult, key: str = "cycles") -> list[dict[str, Any]]:
    """Default extractor: the `AmrCycle` list that `amr_loop` returns, saved under `key`."""
    return [_cycle_dict(c) for c in branch.outputs.get(key) or []]


def history_cycles(branch: BranchResult, key: str = "history") -> list[dict[str, Any]]:
    """Extractor for runs saved before `amr_loop`: a list of `{"cycle", "mesh", "field", "solve_info", "adapt_info"}`.

    `field` becomes `solution` and the adapt status is read from `adapt_info`.
    """
    out = []
    for entry in branch.outputs.get(key) or []:
        c = dict(entry)
        c.setdefault("solution", c.get("field"))
        info = c.get("adapt_info") or {}
        c.setdefault("adapt_status", info.get("status") if info else None)
        out.append(c)
    return out


CycleExtractor = Callable[[BranchResult], Sequence[Mapping[str, Any]]]


def _branches(saved: SavedRun | ExperimentReport) -> list[BranchResult]:
    return list(saved.branches if isinstance(saved, (SavedRun, ExperimentReport)) else saved)


def _choice_keys(branches: Iterable[BranchResult]) -> tuple[str, ...]:
    keys: dict[str, None] = {}
    for b in branches:
        for k in b.choice_labels:
            keys.setdefault(k, None)
    return tuple(keys)


# ---------------------------------------------------------------------------------------------
# Evaluation: the cached analysis stages, run on a saved run with `evaluate`.
# ---------------------------------------------------------------------------------------------


def evaluate_cycles(
    saved: SavedRun | str | os.PathLike[str],
    *,
    cycles: CycleExtractor = amr_cycles,
    case: Callable[[BranchResult], Any] | None = None,
    exclusion_radius: float | Callable[[BranchResult], float | None] | None = None,
    quadrature_degree: int | None = None,
    errors: bool = True,
    stats: bool = True,
    **run_options: Any,
) -> ExperimentReport:
    """Run `diff_solution` and `mesh_stats` on every cycle of every successful saved branch.

    The stages are cached, so re-running an analysis is all cache hits. `case(branch)` gives
    the verification case (default `branch["case"]`); `exclusion_radius` is a number, a
    function of the branch, or `None` for the case default. Branches without a case get only
    mesh statistics. `run_options` go to `evaluate` / `run_experiment` (`cache`, `shard`, ...).
    Returns the evaluation report; pass it to `cycle_table(saved, evaluation=...)`.

    Every evaluated cycle records the state of each measurement under `"status"`:
    `"ok"`, `"disabled"` (`errors=False` / `stats=False`), `"not_applicable"` (no case for
    `diff_solution`) or `"missing_input"` (the cycle has no mesh or solution artifact). A
    stage that fails makes the whole evaluation branch fail; `cycle_table` reports both.
    """
    if not isinstance(saved, SavedRun):
        from ..results import load_run

        saved = load_run(saved)

    def fn(run: RunContext, branch: BranchResult) -> dict[str, Any]:
        c = case(branch) if case is not None else branch.outputs.get("case")
        r0 = exclusion_radius(branch) if callable(exclusion_radius) else exclusion_radius
        out: list[dict[str, Any]] = []
        for entry in cycles(branch):
            row: dict[str, Any] = {"cycle": int(entry["cycle"])}
            mesh, solution = entry.get("mesh"), entry.get("solution")
            status: dict[str, str] = {}
            if not stats:
                status["mesh_stats"] = "disabled"
            elif isinstance(mesh, Artifact):
                row["stats"] = mesh_stats(run, mesh)
                status["mesh_stats"] = "ok"
            else:
                status["mesh_stats"] = "missing_input"
            if not errors:
                status["diff_solution"] = "disabled"
            elif c is None:
                status["diff_solution"] = "not_applicable"
            elif isinstance(mesh, Artifact) and isinstance(solution, Artifact):
                row["diff"] = diff_solution(run, mesh, solution, c, exclusion_radius=r0, quadrature_degree=quadrature_degree)
                status["diff_solution"] = "ok"
            else:
                status["diff_solution"] = "missing_input"
            row["status"] = status
            out.append(row)
        return {"cycles": out}

    return evaluate(saved, fn, **run_options)


@dataclass
class _EvaluationIndex:
    rows: dict[tuple[str, int], dict[str, Any]] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)   # source branch -> error of its evaluation branch
    evaluated: set[str] = field(default_factory=set)       # source branches with a successful evaluation branch


def _evaluation_index(evaluation: ExperimentReport | None) -> _EvaluationIndex:
    """Evaluation rows by (source branch, cycle), and the source branches whose evaluation failed.

    Raises `ValueError` when an evaluation has several branches for one source branch (it
    compared something itself), since rows could then not be joined unambiguously.
    """
    index = _EvaluationIndex()
    if evaluation is None:
        return index
    seen: set[str] = set()
    for eb in evaluation.branches:
        source = eb.choice_labels.get(SOURCE_BRANCH, "")
        if source in seen:
            raise ValueError(f"the evaluation has several branches for source branch {source!r}; "
                             "evaluate one configuration at a time to build a cycle table")
        seen.add(source)
        if not eb.ok:
            index.failed[source] = str(eb.error or "failed")
            continue
        index.evaluated.add(source)
        for row in eb.outputs.get("cycles") or []:
            index.rows[(source, int(row["cycle"]))] = row
    return index


_MEASUREMENTS = (("diff_solution", "diff", "diff_status"), ("mesh_stats", "stats", "stats_status"))


def _measurement_status(index: _EvaluationIndex, evaluation: ExperimentReport | None, source: str,
                        ev: Mapping[str, Any] | None, stage: str, key: str) -> str | None:
    """`None` without an evaluation; else ok / disabled / not_applicable / missing_input /
    failed (the evaluation branch failed) / absent (no evaluation of this cycle or no artifact)."""
    if evaluation is None:
        return None
    if source in index.failed:
        return "failed"
    if ev is None:
        return "absent"
    recorded = (ev.get("status") or {}).get(stage)
    if recorded is not None:
        if recorded == "ok" and not isinstance(ev.get(key), Artifact):
            return "absent"
        return str(recorded)
    return "ok" if isinstance(ev.get(key), Artifact) else "absent"


# ---------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------


def _number(v: Any) -> float | None:
    """A JSON number as int or float (ints stay ints, e.g. counts), else None."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return v
    return None


def _adapt_columns(info: Mapping[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {"eta_total": None, "estimator_method": None, "marked": None,
                           "estimate_time_s": None, "mark_time_s": None, "refine_time_s": None,
                           "adapt_time_s": _number(info.get("time")) if info else None}
    for stage in info.get("stages", []) if info else []:
        kind, metrics = stage.get("stage"), stage.get("metrics") or {}
        if kind == "estimate":
            row["eta_total"] = _number(metrics.get("total"))
            row["estimator_method"] = stage.get("method")
            row["estimate_time_s"] = _number(stage.get("time"))
        elif kind == "mark":
            row["marked"] = _number(metrics.get("marked"))
            row["mark_time_s"] = _number(stage.get("time"))
        elif kind == "refine":
            row["refine_time_s"] = _number(stage.get("time"))
    if info:
        row["elements_before"] = _number(info.get("elements_before"))
        row["elements_after"] = _number(info.get("elements_after"))
    return row


def _warnings_of(*infos: Mapping[str, Any] | None) -> list[str]:
    out: list[str] = []
    for info in infos:
        if not info:
            continue
        out.extend(str(w) for w in info.get("warnings") or [])
        for stage in info.get("stages") or []:
            out.extend(f"{stage.get('stage')}: {w}" for w in stage.get("warnings") or [])
    return out


def _ratio(a: Any, b: Any) -> float:
    a, b = _number(a), _number(b)
    if a is None or b is None or not math.isfinite(a) or not math.isfinite(b) or b == 0:
        return NAN
    return a / b


def add_derived_metrics(
    rows: Iterable[dict[str, Any]],
    *,
    norm_estimators: Sequence[str] | None = DEFAULT_NORM_ESTIMATORS,
    min_relative_error: float = 1e-10,
) -> None:
    """Add `l2_rel`, `h1_rel`, `energy_rel` and `effectivity_energy` to each row in place.

    `effectivity_energy = eta_total / energy_error`. It is NaN when either is missing, when the
    estimator (`estimator_method`) is not in `norm_estimators` (e.g. `trajectory`, whose total
    is not an error norm; `None` allows every estimator), or when `energy_rel` is below
    `min_relative_error` (an exactly representable solution: both numbers are rounding noise).
    """
    allowed = None if norm_estimators is None else set(norm_estimators)
    for row in rows:
        row["l2_rel"] = _ratio(row.get("l2_error"), row.get("l2_exact"))
        row["h1_rel"] = _ratio(row.get("h1_error"), row.get("h1_exact"))
        row["energy_rel"] = _ratio(row.get("energy_error"), row.get("energy_exact"))
        method = row.get("estimator_method")
        if (allowed is not None and method not in allowed) or not row["energy_rel"] >= min_relative_error:
            row["effectivity_energy"] = NAN
        else:
            row["effectivity_energy"] = _ratio(row.get("eta_total"), row.get("energy_error"))


_ADAPT_COLUMNS = ("eta_total", "estimator_method", "marked", "estimate_time_s", "mark_time_s", "refine_time_s",
                  "adapt_time_s", "elements_before", "elements_after")
_DERIVED_COLUMNS = ("l2_rel", "h1_rel", "energy_rel", "effectivity_energy")
CYCLE_COLUMNS: tuple[str, ...] = (
    "branch", "cycle", "branch_status", "adapt_status", *_ADAPT_COLUMNS, "solve_time_s", "solve_iterations",
    "solve_residual", *_STATS_COLUMNS, *_DIFF_COLUMNS, "diff_status", "stats_status", *_DERIVED_COLUMNS,
    "_warnings", "_cycle", "_evaluation_error",
)
"""Columns `cycle_table` fills itself; a choice with one of these names gets the column `choice_<name>`."""

BRANCH_COLUMNS: tuple[str, ...] = (
    "branch", "cycles", "status", "initial_nodes", "final_nodes", "final_elements", "rate_cycles",
    "effectivity_median", "effectivity_min", "effectivity_max", "effectivity_spread", "boundary_error_bound",
)
"""Fixed columns of `branch_table` (besides its `initial_*`, `final_*`, `*_slope`, ... metric columns)."""


def choice_columns(choice_names: Iterable[str], reserved: Iterable[str] = (*CYCLE_COLUMNS, *BRANCH_COLUMNS)) -> dict[str, str]:
    """The column of each choice: its name, or `choice_<name>` (`choice_<name>_2`, ...) when that is reserved."""
    names = _Names(list(reserved))
    return {k: names.alloc_choice(k) for k in choice_names}


def cycle_table(
    saved: SavedRun | ExperimentReport,
    *,
    evaluation: ExperimentReport | None = None,
    cycles: CycleExtractor = amr_cycles,
    norm_estimators: Sequence[str] | None = DEFAULT_NORM_ESTIMATORS,
    min_relative_error: float = 1e-10,
    stop_status: Callable[[BranchResult], Any] | None = None,
) -> Table:
    """One row per (successful branch, cycle): choices, sizes, estimator, timings, errors, quality.

    `cycles(branch)` lists a branch's cycles (default: `amr_loop`'s `"cycles"` output; use
    `history_cycles` or your own function for other layouts). `evaluation` is the report of
    `evaluate_cycles(saved, ...)`: its `diff_solution` and `mesh_stats` infos fill the error and
    quality columns, and `diff_status` / `stats_status` say whether each measurement is `ok`,
    `disabled`, `not_applicable`, `missing_input`, `failed` (the evaluation branch failed;
    its error is in `_evaluation_error`) or `absent` (no evaluation row or artifact); both
    are `None` without an evaluation. Derived metrics (`add_derived_metrics`) are added.

    Choice columns never overwrite the table's own columns: a choice named like one of
    `CYCLE_COLUMNS` or `BRANCH_COLUMNS` (e.g. `cycle`, `branch`, `l2_error`) becomes
    `choice_<name>`; `table.meta["choice_columns"]` maps choice names to columns.
    `table.meta["empty_branches"]` lists the successful branches with no cycles and
    `table.meta["evaluation_failures"]` the evaluation errors per source branch. Columns
    starting with `_` hold Python objects (artifacts, warnings) and are left out of CSV files.
    """
    branches = [b for b in _branches(saved) if b.ok]
    column_of = choice_columns(_choice_keys(branches))
    keys = tuple(column_of.values())
    index = _evaluation_index(evaluation)
    rows: list[dict[str, Any]] = []
    empty: list[dict[str, Any]] = []
    for b in branches:
        status = stop_status(b) if stop_status is not None else b.outputs.get("status", b.outputs.get("stop_status"))
        source = str(b.index)
        entries = list(cycles(b))
        if not entries:
            empty.append({"branch": b.index, "labels": {column_of[k]: v for k, v in b.choice_labels.items()}})
        for entry in entries:
            cycle = int(entry["cycle"])
            row: dict[str, Any] = {column_of[k]: b.choice_labels.get(k) for k in column_of}
            row.update({"branch": b.index, "cycle": cycle, "branch_status": status, "adapt_status": entry.get("adapt_status")})
            adapt_info = entry.get("adapt_info") or {}
            solve_info = entry.get("solve_info") or {}
            row.update(_adapt_columns(adapt_info))
            row["solve_time_s"] = _number(solve_info.get("time"))
            row["solve_iterations"] = _number(solve_info.get("iterations"))
            row["solve_residual"] = _number(solve_info.get("residual"))
            ev = index.rows.get((source, cycle))
            diff = (ev or {}).get("diff")
            stats = (ev or {}).get("stats")
            diff_info = diff.info if isinstance(diff, Artifact) else {}
            stats_info = stats.info if isinstance(stats, Artifact) else {}
            for col in _STATS_COLUMNS:
                row[col] = _number(stats_info.get(col)) if stats_info else None
            if row["n_elements"] is None:
                row["n_elements"] = row.get("elements_before")
            for col in _DIFF_COLUMNS:
                row[col] = _number(diff_info.get(col)) if diff_info else None
            for stage, key, col in _MEASUREMENTS:
                row[col] = _measurement_status(index, evaluation, source, ev, stage, key)
            row["_evaluation_error"] = index.failed.get(source)
            row["_warnings"] = {
                "solve": _warnings_of(solve_info),
                "adapt": _warnings_of(adapt_info),
                "diff": _warnings_of(diff_info),
                "stats": _warnings_of(stats_info),
            }
            row["_cycle"] = entry
            rows.append(row)
    add_derived_metrics(rows, norm_estimators=norm_estimators, min_relative_error=min_relative_error)
    meta: dict[str, Any] = {
        "choice_columns": column_of,
        "empty_branches": empty,
        "evaluated": evaluation is not None,
        "evaluation_failures": {s: e for s, e in sorted(index.failed.items())},
    }
    table = Table(rows, keys, meta)
    table.groups()   # unique branch keys and cycle indices, or ValueError now rather than in a fit
    return table


# ---------------------------------------------------------------------------------------------
# Convergence fits
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ConvergenceFit:
    """Least-squares fit of log(error) = intercept + slope * log(N) over `n_points` points.

    `slope` is the rate against the number of unknowns N (negative when converging);
    `rate_h = -3 * slope` is the same rate against h ~ N^(-1/3), i.e. error ~ h^rate_h. `r2` is
    the coefficient of determination (NaN with two points or a constant error).
    """

    slope: float = NAN
    rate_h: float = NAN
    intercept: float = NAN
    r2: float = NAN
    n_points: int = 0
    used: tuple[int, ...] = field(default=())

    @property
    def ok(self) -> bool:
        return self.n_points >= 2 and math.isfinite(self.slope)


def fit_convergence_rate(
    n_dofs: Sequence[Any], error: Sequence[Any], *, last_k: int | None = None
) -> ConvergenceFit:
    """Fit `error ~ C * N^slope` on the points with finite positive N and error.

    `last_k` keeps only the last k such points (the asymptotic range). Returns NaNs with fewer
    than two usable points or when all N are equal. `used` lists the indices of the points used.
    """
    pts = []
    for i, (n, e) in enumerate(zip(n_dofs, error)):
        nf, ef = _number(n), _number(e)
        if nf is not None and ef is not None and math.isfinite(nf) and math.isfinite(ef) and nf > 0 and ef > 0:
            pts.append((i, math.log(nf), math.log(ef)))
    if last_k is not None:
        if last_k < 2:
            raise ValueError("last_k must be at least 2")
        pts = pts[-last_k:]
    if len(pts) < 2:
        return ConvergenceFit(n_points=len(pts), used=tuple(p[0] for p in pts))
    xs = [p[1] for p in pts]
    ys = [p[2] for p in pts]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return ConvergenceFit(n_points=len(pts), used=tuple(p[0] for p in pts))
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1 - ss_res / ss_tot if len(pts) > 2 and ss_tot > 0 else NAN
    return ConvergenceFit(slope=slope, rate_h=-3 * slope, intercept=intercept, r2=r2, n_points=len(pts), used=tuple(p[0] for p in pts))


def _finite(values: Iterable[Any]) -> list[float]:
    out = []
    for v in values:
        f = _number(v)
        if f is not None and math.isfinite(f):
            out.append(f)
    return out


def _median(values: Sequence[float]) -> float:
    if not values:
        return NAN
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


_BOUND = re.compile(r"boundary_error_bound = ([-+0-9.eE]+) V")


def boundary_error_bound(row: Mapping[str, Any]) -> float | None:
    """The `boundary_error_bound` a cycle's diff warnings report (approximate boundary conditions), or None."""
    out = None
    for w in (row.get("_warnings") or {}).get("diff") or []:
        m = _BOUND.search(str(w))
        if m:
            try:
                v = float(m.group(1))
            except ValueError:
                continue
            out = v if out is None else max(out, v)
    return out


def cycle_zero(group: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """The row with `cycle == 0`, or None (never just the first row)."""
    for r in group:
        if r.get("cycle") == 0:
            return r
    return None


def branch_table(
    cycles: Table | SavedRun | ExperimentReport,
    *,
    last_k: int | None = 3,
    dofs: str = "n_nodes",
    rate_columns: Sequence[str] = ("l2_error", "h1_error", "energy_error", "eta_total"),
    effectivity_skip: int = 0,
    **cycle_table_options: Any,
) -> Table:
    """One row per branch: cycles, status, sizes, final errors, observed slopes, effectivity and quality.

    Takes a `cycle_table` (or a saved run, for which it builds one with `cycle_table_options`).
    Slopes are `fit_convergence_rate(dofs, column, last_k=last_k)` per column: observed
    least-squares slopes over the last `last_k` cycles with usable values (not asymptotic
    rates), reported as `<column>_slope` (vs N) and `<column>_rate_h` (vs N^(1/3)), with
    `<column>_fit_points` and `<column>_fit_cycles` (the cycles used). Effectivity statistics
    use the cycles from `effectivity_skip` on. Quality retention is the final cycle's
    `mean_ratio_p05` and `mean_ratio_min` relative to cycle 0 (NaN without a cycle 0).
    `boundary_error_bound` is the largest bound the diff warnings report (approximate
    boundary conditions), else None.
    """
    table = cycles if isinstance(cycles, Table) else cycle_table(cycles, **cycle_table_options)
    if last_k is not None and (isinstance(last_k, bool) or not isinstance(last_k, int) or last_k < 2):
        raise ValueError(f"last_k must be an int >= 2 or None, got {last_k!r}")
    rows: list[dict[str, Any]] = []
    for key, group in table.groups().items():
        first, last, zero = group[0], group[-1], cycle_zero(group)
        row: dict[str, Any] = {
            "branch": first.get("branch"),
            "cycles": len(group),
            "status": last.get("branch_status"),
            "initial_nodes": first.get("n_nodes"),
            "final_nodes": last.get("n_nodes"),
            "final_elements": last.get("n_elements"),
            "rate_cycles": last_k,
        }
        for col in ("l2_error", "l2_rel", "h1_rel", "energy_error", "energy_rel", "eta_total", "max_error"):
            row[f"initial_{col}"] = first.get(col)
            row[f"final_{col}"] = last.get(col)
        n = [r.get(dofs) for r in group]
        for col in rate_columns:
            fit = fit_convergence_rate(n, [r.get(col) for r in group], last_k=last_k)
            row[f"{col}_slope"] = fit.slope
            row[f"{col}_rate_h"] = fit.rate_h
            row[f"{col}_fit_points"] = fit.n_points
            row[f"{col}_fit_cycles"] = [group[i].get("cycle") for i in fit.used]
        eff = _finite(r.get("effectivity_energy") for r in group[effectivity_skip:])
        row["effectivity_median"] = _median(eff)
        row["effectivity_min"] = min(eff) if eff else NAN
        row["effectivity_max"] = max(eff) if eff else NAN
        row["effectivity_spread"] = (max(eff) / min(eff)) if eff and min(eff) > 0 else NAN
        for col in ("mean_ratio_p05", "mean_ratio_min"):
            row[f"final_{col}"] = last.get(col)
            row[f"{col}_retention"] = _ratio(last.get(col), zero.get(col)) if zero is not None else NAN
        for col in ("estimate_time_s", "refine_time_s", "solve_time_s", "adapt_time_s"):
            vals = _finite(r.get(col) for r in group)
            row[f"total_{col}"] = sum(vals) if vals else None
        bounds = [b for b in (boundary_error_bound(r) for r in group) if b is not None]
        row["boundary_error_bound"] = max(bounds) if bounds else None
        clash = [k for k in table.keys if k in row]
        if clash:
            raise ValueError(f"choice columns {clash} collide with branch_table columns; rename them (cycle_table "
                             "names such choices choice_<name>)")
        rows.append({**dict(zip(table.keys, key)), **row})
    return Table(rows, table.keys, dict(table.meta))
