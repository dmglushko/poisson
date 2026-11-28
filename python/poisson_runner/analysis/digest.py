"""A compact, deterministic Markdown review digest of an analysed run."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

from .checks import CheckResult, summarize_checks
from .tables import Table, _finite, _median, _number

__all__ = ["format_review_digest", "format_number"]


def format_number(v: Any, digits: int = 3) -> str:
    """Fixed significant digits, `-` for missing, `nan` for NaN; integers as integers."""
    if v is None:
        return "-"
    if isinstance(v, bool):
        return str(v)
    f = _number(v)
    if f is None:
        return str(v)
    if math.isnan(f):
        return "nan"
    if math.isinf(f):
        return "inf" if f > 0 else "-inf"
    if f == int(f) and abs(f) < 1e9:
        return str(int(f))
    if f == 0:
        return "0"
    if 1e-3 <= abs(f) < 1e5:
        return f"{f:.{digits}g}"
    return f"{f:.{max(digits - 1, 0)}e}"


def _cell(v: Any) -> str:
    """Text for one Markdown table cell: line breaks become spaces (`\\r`, `\\n`) and `|` is escaped."""
    return str(v).replace("\r\n", " ").replace("\r", " ").replace("\n", " ").replace("|", "\\|")


def _line(v: Any) -> str:
    """Text for one Markdown list item: line breaks become spaces."""
    return str(v).replace("\r\n", " ").replace("\r", " ").replace("\n", " ")


def _md_table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(_cell(h) for h in header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(_cell(c) for c in r) + " |")
    return lines


DEFAULT_SUMMARY_COLUMNS: tuple[tuple[str, str], ...] = (
    ("cycles", "cycles"),
    ("status", "status"),
    ("final_nodes", "N final"),
    ("final_l2_rel", "L2 rel"),
    ("final_energy_rel", "E rel"),
    ("l2_error_rate_h", "L2 slope(h)"),
    ("energy_error_rate_h", "E slope(h)"),
    ("effectivity_median", "eff. med"),
    ("mean_ratio_p05_retention", "q05 kept"),
)


def format_review_digest(
    branches: Table,
    checks: Sequence[CheckResult] = (),
    *,
    title: str = "Run review",
    columns: Sequence[tuple[str, str]] = DEFAULT_SUMMARY_COLUMNS,
    group_by: str | None = None,
    max_rows: int = 200,
    max_issues: int = 40,
    notes: Sequence[str] = (),
) -> str:
    """Markdown digest: summary table, fitted rates, effectivity stats, check table and anomalies.

    `branches` is a `branch_table`. Rows are sorted by their choice labels and numbers use
    fixed significant digits, so the same inputs always give the same text (no timestamps).
    `group_by` (a choice name, e.g. `"estimator"`) adds per-group medians of the rates and the
    effectivity. `notes` are added as bullet points under the title.
    """
    lines = [f"# {title}", ""]
    rows = sorted(branches.rows, key=lambda r: branches.key_of(r))
    summary = summarize_checks(checks)
    totals = {s: sum(v[s] for v in summary.values()) for s in ("pass", "warn", "fail")}
    lines.append(f"- Branches: {len(rows)}")
    if checks:
        lines.append(f"- Checks: {totals['fail']} fail, {totals['warn']} warn, {totals['pass']} pass")
    rate_cycles = {r.get("rate_cycles") for r in rows if "rate_cycles" in r}
    if rate_cycles:
        k = ", ".join(sorted(("all" if c is None else str(c)) for c in rate_cycles))
        lines.append(f"- Slopes are observed least-squares slopes of log(error) against log(N^(1/3)) over the last {k} "
                     "cycles of each branch with usable values, not asymptotic convergence rates.")
    for n in notes:
        lines.append(f"- {_line(n)}")
    lines.append("")

    # Approximate boundary conditions are reported even when their warnings are allowed.
    bounded = [r for r in rows if (_number(r.get("boundary_error_bound")) or 0) > 0]
    if bounded:
        worst = max(_number(r.get("boundary_error_bound")) or 0 for r in bounded)
        lines.append("## Approximate boundary conditions")
        lines.append("")
        lines.append(f"{len(bounded)} branches use boundary conditions that only approximate the exact solution "
                     f"(boundary_error_bound up to {format_number(worst)} V); errors below that bound are not meaningful.")
        lines.append("")
        lines += _md_table([*branches.keys, "boundary_error_bound [V]"],
                           ([*(str(r.get(k, "")) for k in branches.keys), format_number(r.get("boundary_error_bound"))]
                            for r in bounded[:max_rows]))
        lines.append("")

    # Summary table.
    lines.append("## Summary")
    lines.append("")
    header = [*branches.keys, *(label for _, label in columns)]
    body = []
    for r in rows[:max_rows]:
        body.append([*(str(r.get(k, "")) for k in branches.keys), *(format_number(r.get(c)) for c, _ in columns)])
    lines += _md_table(header, body)
    if len(rows) > max_rows:
        lines.append(f"\n({len(rows) - max_rows} more rows not shown)")
    lines.append("")

    # Fitted rates and effectivity per group.
    if group_by is not None and group_by in branches.keys:
        groups: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            groups.setdefault(str(r.get(group_by)), []).append(r)
        lines.append(f"## Observed slopes and effectivity by {group_by}")
        lines.append("")
        lines.append("Medians over branches of the observed slopes against N^(1/3) (h-equivalent order) over the "
                     "selected cycles of each branch; not asymptotic rates.")
        lines.append("")
        rate_cols = [c for c in ("l2_error_rate_h", "h1_error_rate_h", "energy_error_rate_h", "eta_total_rate_h")
                     if any(c in r for r in rows)]
        header = [group_by, "branches", *rate_cols, "eff. median", "eff. range", "eff. spread (median)"]
        body = []
        for g, rs in sorted(groups.items()):
            eff_med = _finite(r.get("effectivity_median") for r in rs)
            eff_lo = _finite(r.get("effectivity_min") for r in rs)
            eff_hi = _finite(r.get("effectivity_max") for r in rs)
            spread = _finite(r.get("effectivity_spread") for r in rs)
            body.append([
                g, str(len(rs)),
                *(format_number(_median(_finite(r.get(c) for r in rs))) for c in rate_cols),
                format_number(_median(eff_med)),
                f"{format_number(min(eff_lo))}..{format_number(max(eff_hi))}" if eff_lo and eff_hi else "-",
                format_number(_median(spread)),
            ])
        lines += _md_table(header, body)
        lines.append("")

    # Checks.
    if checks:
        lines.append("## Checks")
        lines.append("")
        body = []
        for name in sorted(summary):
            s = summary[name]
            first = s["issues"][0] if s["issues"] else None
            example = f"{first.scope}: {first.message}" if first is not None else ""
            body.append([name, s["status"], str(s["pass"]), str(s["warn"]), str(s["fail"]), example[:160]])
        lines += _md_table(["check", "status", "pass", "warn", "fail", "first issue"], body)
        lines.append("")
        issues = [r for r in checks if r.status != "pass"]
        if issues:
            issues.sort(key=lambda r: ({"fail": 0, "warn": 1}[r.status], r.name, r.scope))
            lines.append("## Anomalies")
            lines.append("")
            for r in issues[:max_issues]:
                lines.append(f"- **{r.status}** `{r.name}` {_line(r.scope)}: {_line(r.message)}")
            if len(issues) > max_issues:
                lines.append(f"- ... {len(issues) - max_issues} more")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"
