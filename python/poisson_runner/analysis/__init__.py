"""Analysis of saved runs: cycle and branch tables, convergence fits, checks, review digests, charts.

Separate from running experiments: everything here consumes a `SavedRun` (and the report of
`evaluate_cycles`, which runs the cached `diff_solution` / `mesh_stats` stages on it). The
workflow (python/poisson_runner/architecture.md):

    saved = load_run("results/sweep")
    ev = evaluate_cycles(saved, exclusion_radius=1.0)          # cached: re-runs are all hits
    cycles = cycle_table(saved, evaluation=ev)                 # one row per branch and cycle
    branches = branch_table(cycles)                            # one row per branch, with observed slopes
    checks = check_invariants(cycles, saved=saved, evaluation=ev)   # Tier A, incl. evaluation completeness
    checks += diff_runs(cycles, baseline_cycles)               # optional regression check
    digest = format_review_digest(branches, checks, group_by="estimator")
    save_review("results/sweep_review", cycles=cycles, branches=branches, checks=checks, digest=digest,
                chart=build_chart_page(cycles, y_options={"l2_rel": "Relative L2 error"}, color_by="estimator"))

Only the standard library is needed; `Table.to_dataframe()` imports pandas lazily.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .charts import build_chart_page, write_chart_page
from .checks import (
    DEFAULT_ALLOWED_WARNINGS,
    CheckResult,
    check_convergence_rate,
    check_effectivity_stability,
    check_invariants,
    check_monotone,
    check_threshold,
    diff_runs,
    summarize_checks,
    worst_status,
)
from .digest import format_number, format_review_digest
from .tables import (
    BRANCH_COLUMNS,
    CYCLE_COLUMNS,
    DEFAULT_NORM_ESTIMATORS,
    ConvergenceFit,
    Table,
    add_derived_metrics,
    amr_cycles,
    boundary_error_bound,
    branch_table,
    choice_columns,
    cycle_table,
    cycle_zero,
    evaluate_cycles,
    fit_convergence_rate,
    history_cycles,
)

__all__ = [
    "BRANCH_COLUMNS",
    "CYCLE_COLUMNS",
    "DEFAULT_ALLOWED_WARNINGS",
    "DEFAULT_NORM_ESTIMATORS",
    "CheckResult",
    "ConvergenceFit",
    "Table",
    "add_derived_metrics",
    "amr_cycles",
    "boundary_error_bound",
    "branch_table",
    "build_chart_page",
    "check_convergence_rate",
    "check_effectivity_stability",
    "check_invariants",
    "check_monotone",
    "check_threshold",
    "choice_columns",
    "cycle_table",
    "cycle_zero",
    "diff_runs",
    "evaluate_cycles",
    "fit_convergence_rate",
    "format_number",
    "format_review_digest",
    "history_cycles",
    "save_review",
    "summarize_checks",
    "worst_status",
    "write_chart_page",
]


def _strict_json(v: Any) -> Any:
    """`v` with every non-finite float replaced by the string "nan", "inf" or "-inf" (strict JSON)."""
    if isinstance(v, float) and not math.isfinite(v):
        return "nan" if math.isnan(v) else ("inf" if v > 0 else "-inf")
    if isinstance(v, Mapping):
        return {str(k): _strict_json(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_strict_json(x) for x in v]
    return v


def save_review(
    directory: str | os.PathLike[str],
    *,
    cycles: Table | None = None,
    branches: Table | None = None,
    checks: Sequence[CheckResult] = (),
    digest: str | None = None,
    chart: str | None = None,
) -> Path:
    """Write the review files: `cycles.csv`, `branches.csv`, `checks.json`, `digest.md`, `chart.html`.

    Only the parts given are written. `checks.json` is strict JSON: non-finite numbers in check
    details become the strings "nan", "inf" and "-inf". Returns the directory.
    """
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    if cycles is not None:
        cycles.write_csv(out / "cycles.csv")
    if branches is not None:
        branches.write_csv(out / "branches.csv")
    if checks:
        payload = {"status": worst_status(checks), "checks": [_strict_json(c.to_dict()) for c in checks]}
        (out / "checks.json").write_text(json.dumps(payload, indent=1, sort_keys=True, default=str, allow_nan=False) + "\n",
                                         encoding="utf-8")
    if digest is not None:
        (out / "digest.md").write_text(digest, encoding="utf-8")
    if chart is not None:
        write_chart_page(out / "chart.html", chart)
    return out
