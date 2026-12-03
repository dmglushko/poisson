"""Tests of poisson_runner.analysis on synthetic saved runs: tables, derived metrics, fits,
checks, regression diffs, the review digest and the chart page. No stage binaries needed."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from poisson_runner import AmrCycle, Artifact, SavedRun, adapt_estimated_error  # noqa: E402
from poisson_runner.analysis import (  # noqa: E402
    CYCLE_COLUMNS,
    CheckResult,
    Table,
    branch_table,
    build_chart_page,
    check_convergence_rate,
    check_effectivity_stability,
    check_invariants,
    check_monotone,
    check_threshold,
    cycle_table,
    diff_runs,
    fit_convergence_rate,
    format_review_digest,
    history_cycles,
    save_review,
    summarize_checks,
    worst_status,
)
from poisson_runner.report import BranchResult, ExperimentReport  # noqa: E402
from poisson_runner.results import SOURCE_BRANCH  # noqa: E402


def art(info: dict | None = None, name: str = "out") -> Artifact:
    return Artifact(path=Path(f"/nonexistent/{name}.h5"), content_id=name, name=name, info=info or {})


def adapt_info(eta: float, method: str, status: str = "adapted", marked: int = 10, warnings=(),
               elements_before: int = 100) -> dict:
    return {
        "status": status,
        "time": 0.01,
        "elements_before": elements_before,
        "warnings": list(warnings),
        "stages": [
            {"stage": "estimate", "method": method, "metrics": {"total": eta}, "time": 0.002, "warnings": []},
            {"stage": "mark", "method": "dorfler", "metrics": {"marked": marked}, "time": 0.001, "warnings": []},
            {"stage": "refine", "method": "red_green", "metrics": {}, "time": 0.003, "warnings": []},
        ],
    }


# A synthetic AMR run: N = 1000 * 8^k nodes, errors ~ h^2 (L2) and h (energy) with
# h ~ N^(-1/3), eta = effectivity * energy error.
def synthetic_run(estimators=("kelly", "trajectory"), cycles=4, l2_scale=1.0, quality_drop=1.0, effectivity=2.0):
    branches, eval_branches = [], []
    index = 0
    for est in estimators:
        cyc, ev = [], []
        for k in range(cycles):
            n = 1000 * 8**k
            h = n ** (-1 / 3)
            energy = 3.0 * h
            last = k + 1 == cycles
            info = adapt_info(effectivity * energy, est, "limit_reached" if last else "adapted",
                              elements_before=100 * 8**k)
            cyc.append(AmrCycle(cycle=k, mesh=art(name=f"m{index}{k}"), solution=art(name=f"s{index}{k}"),
                                adapt_status=info["status"], eta=art(), marked=art(), parents=art(),
                                solve_info={"time": 0.5 * (k + 1), "iterations": 3, "residual": 1e-13, "warnings": []},
                                adapt_info=info))
            ev.append({
                "cycle": k,
                "diff": art({"l2_error": l2_scale * 2.0 * h**2, "l2_exact": 4.0, "h1_error": energy, "h1_exact": 5.0,
                             "energy_error": energy, "energy_exact": 6.0, "max_error": h**2, "excluded_elements": 0,
                             "warnings": ["the boundary conditions only approximate the exact solution (boundary_error_bound = 1e-09 V)"]}),
                "stats": art({"n_nodes": n, "n_elements": 6 * n, "mean_ratio_min": 0.3 * (quality_drop if k else 1),
                              "mean_ratio_p05": 0.6 * (quality_drop if k else 1), "h_min": h, "h_max": 2 * h, "warnings": []}),
            })
        labels = {"case": "box", "estimator": est}
        branches.append(BranchResult(index=index, choices=dict(labels), choice_labels=labels, stages=[],
                                     result={"cycles": cyc, "status": "limit_reached"}))
        eval_branches.append(BranchResult(index=index, choices={SOURCE_BRANCH: index},
                                          choice_labels={SOURCE_BRANCH: str(index), **labels}, stages=[],
                                          result={"cycles": ev}))
        index += 1
    saved = SavedRun(path=Path("/nonexistent"), report=ExperimentReport(branches=branches, total_wall_time_s=1.0))
    evaluation = ExperimentReport(branches=eval_branches, total_wall_time_s=1.0)
    return saved, evaluation


class TablesTest(unittest.TestCase):
    def test_adapt_estimated_error_sidecars(self) -> None:
        legacy = adapt_info(0.9, "kelly")
        self.assertEqual(adapt_estimated_error(legacy), 0.9)
        self.assertEqual(adapt_estimated_error({**legacy, "estimated_error": 0.2}), 0.2)
        self.assertEqual(adapt_estimated_error({"estimated_error": 0.0}), 0.0)
        self.assertIsNone(adapt_estimated_error({**legacy, "estimated_error": None}))
        self.assertIsNone(adapt_estimated_error({}))

    def test_cycle_table_joins_the_evaluation(self) -> None:
        saved, ev = synthetic_run()
        t = cycle_table(saved, evaluation=ev)
        self.assertEqual(t.keys, ("case", "estimator"))
        self.assertEqual(len(t), 8)
        r = t.where(estimator="kelly", cycle=1).rows[0]
        self.assertEqual(r["n_nodes"], 8000)
        self.assertEqual(r["estimator_method"], "kelly")
        self.assertEqual(r["marked"], 10)
        self.assertAlmostEqual(r["l2_rel"], r["l2_error"] / 4.0)
        self.assertAlmostEqual(r["energy_rel"], r["energy_error"] / 6.0)
        self.assertAlmostEqual(r["effectivity_energy"], 2.0)
        self.assertEqual(r["solve_residual"], 1e-13)
        self.assertEqual(r["branch_status"], "limit_reached")
        # A non-norm estimator has no effectivity.
        self.assertTrue(math.isnan(t.where(estimator="trajectory").rows[0]["effectivity_energy"]))
        # ... unless every estimator is allowed.
        everything = cycle_table(saved, evaluation=ev, norm_estimators=None)
        self.assertAlmostEqual(everything.where(estimator="trajectory").rows[0]["effectivity_energy"], 2.0)
        # Without an evaluation the error columns are missing, the adapt columns are not.
        bare = cycle_table(saved)
        self.assertIsNone(bare.rows[0]["l2_error"])
        self.assertEqual(bare.rows[0]["n_elements"], 100)   # from the adapt info
        self.assertTrue(math.isnan(bare.rows[0]["effectivity_energy"]))

    def test_effectivity_of_a_rounding_level_error_is_nan(self) -> None:
        saved, ev = synthetic_run(estimators=("kelly",), cycles=1)
        ev.branches[0].outputs["cycles"][0]["diff"].info.update(energy_error=1e-15)
        t = cycle_table(saved, evaluation=ev)
        self.assertTrue(math.isnan(t.rows[0]["effectivity_energy"]))
        self.assertFalse(math.isnan(cycle_table(saved, evaluation=ev, min_relative_error=0).rows[0]["effectivity_energy"]))

    def test_history_extractor_for_older_runs(self) -> None:
        entry = {"cycle": 0, "mesh": art(name="m"), "field": art(name="f"), "solve_info": {"time": 1.0},
                 "adapt_info": adapt_info(1.0, "kelly", "converged")}
        b = BranchResult(index=0, choices={"x": "a"}, choice_labels={"x": "a"}, stages=[],
                         result={"history": [entry], "stop_status": "converged"})
        saved = SavedRun(path=Path("/nonexistent"), report=ExperimentReport(branches=[b], total_wall_time_s=0))
        cycles = history_cycles(b)
        self.assertEqual(cycles[0]["solution"].name, "f")
        self.assertEqual(cycles[0]["adapt_status"], "converged")
        t = cycle_table(saved, cycles=history_cycles)
        self.assertEqual(t.rows[0]["branch_status"], "converged")
        self.assertEqual(t.rows[0]["adapt_status"], "converged")
        self.assertEqual(t.rows[0]["eta_total"], 1.0)

    def test_failed_branches_are_left_out(self) -> None:
        saved, ev = synthetic_run()
        saved.report.branches.append(BranchResult(index=9, choices={}, choice_labels={"case": "box", "estimator": "x"},
                                                  stages=[], error="boom"))
        self.assertEqual(len(cycle_table(saved, evaluation=ev)), 8)
        checks = check_invariants(cycle_table(saved, evaluation=ev), saved=saved)
        failed = [c for c in checks if c.name == "branch_succeeded"]
        self.assertEqual([c.status for c in failed], ["fail"])
        self.assertIn("boom", failed[0].message)

    def test_branch_table_rates_and_effectivity(self) -> None:
        saved, ev = synthetic_run()
        b = branch_table(cycle_table(saved, evaluation=ev))
        self.assertEqual(len(b), 2)
        kelly = b.where(estimator="kelly").rows[0]
        self.assertEqual(kelly["cycles"], 4)
        self.assertEqual(kelly["initial_nodes"], 1000)
        self.assertEqual(kelly["final_nodes"], 512000)
        self.assertAlmostEqual(kelly["l2_error_rate_h"], 2.0, places=10)
        self.assertAlmostEqual(kelly["l2_error_slope"], -2 / 3, places=10)
        self.assertAlmostEqual(kelly["energy_error_rate_h"], 1.0, places=10)
        self.assertEqual(kelly["l2_error_fit_points"], 3)   # last_k=3
        self.assertAlmostEqual(kelly["effectivity_median"], 2.0)
        self.assertAlmostEqual(kelly["effectivity_spread"], 1.0)
        self.assertAlmostEqual(kelly["mean_ratio_p05_retention"], 1.0)
        self.assertAlmostEqual(kelly["total_solve_time_s"], 0.5 + 1 + 1.5 + 2)
        self.assertTrue(math.isnan(b.where(estimator="trajectory").rows[0]["effectivity_median"]))
        # Built straight from a saved run too.
        self.assertEqual(len(branch_table(saved, evaluation=ev)), 2)

    def test_csv_skips_private_columns_and_writes_nan_as_empty(self) -> None:
        saved, ev = synthetic_run()
        t = cycle_table(saved, evaluation=ev)
        with tempfile.TemporaryDirectory() as d:
            path = t.write_csv(Path(d) / "sub" / "cycles.csv")
            text = path.read_text(encoding="utf-8")
        import csv

        rows = list(csv.DictReader(text.splitlines()))
        self.assertIn("l2_error", rows[0])
        self.assertNotIn("_warnings", rows[0])
        self.assertNotIn("_cycle", rows[0])
        trajectory = [r for r in rows if r["estimator"] == "trajectory"]
        self.assertEqual({r["effectivity_energy"] for r in trajectory}, {""})   # NaN is an empty cell
        self.assertEqual(float([r for r in rows if r["estimator"] == "kelly"][0]["effectivity_energy"]), 2.0)


class FitTest(unittest.TestCase):
    def test_exact_power_law(self) -> None:
        n = [100, 800, 6400, 51200]
        e = [5 * x ** (-2 / 3) for x in n]
        fit = fit_convergence_rate(n, e)
        self.assertAlmostEqual(fit.slope, -2 / 3, places=12)
        self.assertAlmostEqual(fit.rate_h, 2.0, places=12)
        self.assertAlmostEqual(math.exp(fit.intercept), 5, places=9)
        self.assertAlmostEqual(fit.r2, 1.0, places=12)
        self.assertTrue(fit.ok)

    def test_last_k_and_unusable_points(self) -> None:
        n = [100, 800, None, 6400, 51200, 1e6]
        e = [1.0, 0.5, 0.3, float("nan"), 0.1, 0.0]
        fit = fit_convergence_rate(n, e, last_k=2)
        self.assertEqual(fit.used, (1, 4))   # None, NaN and 0 are skipped, then the last two
        self.assertEqual(fit.n_points, 2)
        self.assertTrue(math.isnan(fit.r2))   # two points: no r2
        self.assertFalse(fit_convergence_rate([1], [1]).ok)
        self.assertFalse(fit_convergence_rate([5, 5], [1, 2]).ok)   # equal N
        with self.assertRaises(ValueError):
            fit_convergence_rate(n, e, last_k=1)


class ChecksTest(unittest.TestCase):
    def setUp(self) -> None:
        saved, ev = synthetic_run()
        self.saved = saved
        self.table = cycle_table(saved, evaluation=ev)

    def test_invariants_pass_on_a_clean_run(self) -> None:
        checks = check_invariants(self.table, saved=self.saved)
        self.assertEqual(worst_status(checks), "pass", [c for c in checks if c.status != "pass"])
        names = {c.name for c in checks}
        self.assertEqual(names, {"branch_succeeded", "cycles_present", "evaluation_succeeded", "evaluation_complete",
                                 "finite_values", "solver_residual", "no_unexpected_warnings", "mesh_growth",
                                 "quality_retention"})

    def test_invariants_catch_problems(self) -> None:
        rows = [dict(r) for r in self.table.rows]
        rows[0]["l2_error"] = float("nan")
        rows[1]["solve_residual"] = 1e-3
        rows[2]["_warnings"] = {"adapt": ["2 point sources lie outside the mesh"], "diff": ["boundary_error_bound = 1"]}
        rows[2]["n_elements"] = rows[1]["n_elements"]   # cycle 1 adapted but cycle 2 did not grow
        bad = Table(rows, self.table.keys)
        by = {(c.name, c.scope): c for c in check_invariants(bad)}
        scope = "case=box estimator=kelly"
        self.assertEqual(by[("finite_values", scope)].status, "fail")
        self.assertIn("l2_error", by[("finite_values", scope)].message)
        self.assertEqual(by[("solver_residual", scope)].status, "fail")
        self.assertEqual(by[("no_unexpected_warnings", scope)].status, "warn")
        self.assertIn("point sources", by[("no_unexpected_warnings", scope)].message)
        self.assertNotIn("boundary_error_bound", by[("no_unexpected_warnings", scope)].message)
        self.assertEqual(by[("mesh_growth", scope)].status, "fail")
        # A regex allowlist entry silences the warning.
        allowed = check_invariants(bad, allowed_warnings=[re.compile(r"point sources? lie outside"), "boundary_error_bound"])
        self.assertEqual({c.status for c in allowed if c.name == "no_unexpected_warnings"}, {"pass"})

    def test_quality_retention_levels(self) -> None:
        for drop, expected in ((0.9, "pass"), (0.6, "warn"), (0.2, "fail")):
            saved, ev = synthetic_run(estimators=("kelly",), quality_drop=drop)
            checks = [c for c in check_invariants(cycle_table(saved, evaluation=ev)) if c.name == "quality_retention"]
            self.assertEqual(checks[0].status, expected, (drop, checks[0]))
            self.assertAlmostEqual(checks[0].details["mean_ratio_p05_retention"], drop)

    def test_tier_b_primitives(self) -> None:
        t = self.table
        self.assertEqual(worst_status(check_threshold(t, "l2_rel", max=1e-2)), "pass")
        tight = check_threshold(t, "l2_rel", max=1e-9, cycle="all", where=lambda r: r["estimator"] == "kelly")
        self.assertEqual([c.status for c in tight], ["fail"])
        self.assertIn("cycle 0", tight[0].message)
        with self.assertRaises(ValueError):
            check_threshold(t, "l2_rel")
        rates = check_convergence_rate(t, column="l2_error", min_rate_h=1.8, max_rate_h=2.2)
        self.assertEqual(worst_status(rates), "pass")
        self.assertAlmostEqual(rates[0].details["rate_h"], 2.0)
        self.assertEqual(worst_status(check_convergence_rate(t, column="l2_error", min_rate_h=2.5)), "fail")
        self.assertEqual(worst_status(check_monotone(t, "l2_error")), "pass")
        self.assertEqual(worst_status(check_monotone(t, "n_nodes")), "warn")   # nodes grow
        eff = check_effectivity_stability(t, max_spread=1.5, min_value=1, max_value=3)
        self.assertEqual([c.status for c in eff], ["pass"])   # trajectory has no effectivity: skipped
        self.assertEqual(worst_status(check_effectivity_stability(t, max_spread=1.5, max_value=1.5)), "warn")
        with self.assertRaises(ValueError):
            check_effectivity_stability(t, max_spread=0.5)

    def test_unstable_effectivity(self) -> None:
        rows = [dict(r) for r in self.table.rows]
        for r in rows:
            if r["estimator"] == "kelly" and r["cycle"] == 3:
                r["effectivity_energy"] = 9.0
        eff = check_effectivity_stability(Table(rows, self.table.keys), max_spread=2.0)
        self.assertEqual(eff[0].status, "warn")
        self.assertAlmostEqual(eff[0].details["spread"], 4.5)

    def test_diff_runs(self) -> None:
        same = diff_runs(self.table, self.table)
        self.assertEqual(worst_status(same), "pass")
        self.assertEqual({c.name for c in same}, {"regression_cycle0", "regression_final", "regression_timing"})

        saved, ev = synthetic_run(l2_scale=1.2)   # 20% worse L2 everywhere
        worse = cycle_table(saved, evaluation=ev)
        by = {(c.name, c.scope): c for c in diff_runs(worse, self.table)}
        scope = "case=box estimator=kelly"
        self.assertEqual(by[("regression_cycle0", scope)].status, "fail")
        self.assertEqual(by[("regression_final", scope)].status, "fail")
        self.assertAlmostEqual(by[("regression_final", scope)].details["deltas"]["l2_error"], 0.2)
        better = {(c.name, c.scope): c for c in diff_runs(self.table, worse, cycle0_rtol=1.0)}
        self.assertEqual(better[("regression_final", scope)].status, "warn")
        self.assertIn("better", better[("regression_final", scope)].message)

        # Fewer cycles and a missing branch.
        short = Table([r for r in self.table.rows if not (r["estimator"] == "kelly" and r["cycle"] == 3)
                       and r["estimator"] != "trajectory"], self.table.keys)
        by = {(c.name, c.scope): c for c in diff_runs(short, self.table)}
        self.assertEqual(by[("regression_match", "case=box estimator=trajectory")].status, "fail")   # default
        self.assertIn("missing from the current run", by[("regression_match", "case=box estimator=trajectory")].message)
        lenient = {(c.name, c.scope): c for c in diff_runs(short, self.table, unmatched_status="warn")}
        self.assertEqual(lenient[("regression_match", "case=box estimator=trajectory")].status, "warn")
        self.assertIn("cycles 4 -> 3", by[("regression_final", scope)].message)
        # Slower timings warn.
        slow_rows = [dict(r, solve_time_s=(r["solve_time_s"] or 0) * 3) for r in self.table.rows]
        timing = [c for c in diff_runs(Table(slow_rows, self.table.keys), self.table) if c.name == "regression_timing"]
        self.assertEqual({c.status for c in timing}, {"warn"})
        self.assertFalse(any(c.name == "regression_timing" for c in diff_runs(self.table, self.table, timing_ratio=None)))

    def test_summary_and_serialisation(self) -> None:
        checks = [CheckResult("a", "pass", "x"), CheckResult("a", "warn", "y", "hm"), CheckResult("b", "fail", "z", "no")]
        s = summarize_checks(checks)
        self.assertEqual((s["a"]["pass"], s["a"]["warn"], s["a"]["status"]), (1, 1, "warn"))
        self.assertEqual(s["b"]["status"], "fail")
        self.assertEqual(worst_status(checks), "fail")
        self.assertEqual(json.loads(json.dumps(checks[1].to_dict()))["message"], "hm")


class ReviewTest(unittest.TestCase):
    def test_digest_is_deterministic_and_complete(self) -> None:
        saved, ev = synthetic_run()
        cycles = cycle_table(saved, evaluation=ev)
        branches = branch_table(cycles)
        checks = check_invariants(cycles, saved=saved) + [CheckResult("custom", "warn", "case=box estimator=kelly", "look at this")]
        a = format_review_digest(branches, checks, title="Synthetic", group_by="estimator", notes=["note one"])
        reversed_branches = Table(list(reversed(branches.rows)), branches.keys)
        b = format_review_digest(reversed_branches, checks, title="Synthetic", group_by="estimator", notes=["note one"])
        self.assertEqual(a, b)
        for text in ("# Synthetic", "- note one", "## Summary", "## Observed slopes and effectivity by estimator", "## Checks",
                     "## Anomalies", "look at this", "| box | kelly | 4 | limit_reached | 512000 |", "0 fail, 1 warn"):
            self.assertIn(text, a)
        self.assertNotIn("Anomalies", format_review_digest(branches, check_invariants(cycles)))

    def test_chart_page_and_save_review(self) -> None:
        saved, ev = synthetic_run()
        cycles = cycle_table(saved, evaluation=ev)
        page = build_chart_page(cycles, y_options={"l2_rel": "Relative L2", "effectivity_energy": "Effectivity"},
                                color_by="estimator", filter_by="case",
                                references=[{"x": "n_nodes", "slope": -2 / 3, "label": "N^-2/3"}], title="T <x>")
        self.assertIn("<title>T &lt;x&gt;</title>", page)
        self.assertNotIn("cdn", page.lower())
        self.assertNotIn("<script src", page)
        for var in ("--card", "--foreground", "--border", "--muted-foreground", "--chart-1", "--chart-6", "prefers-color-scheme"):
            self.assertIn(var, page)
        spec = json.loads(re.search(r"const SPEC = (.*);\nconst ROWS", page).group(1))
        self.assertEqual(spec["y_options"], [["l2_rel", "Relative L2"], ["effectivity_energy", "Effectivity"]])   # order kept
        self.assertEqual(spec["color_values"], ["kelly", "trajectory"])
        self.assertEqual(len(spec["rows"]), 8)
        self.assertIsNone(spec["rows"][-1]["effectivity_energy"])   # NaN -> null
        many = Table([dict(r, estimator=str(i)) for i, r in enumerate(cycles.rows)], cycles.keys)
        with self.assertRaises(ValueError):
            build_chart_page(many, y_options={"l2_rel": "x"}, color_by="estimator")   # 8 colors > 6
        with self.assertRaises(ValueError):
            build_chart_page(cycles, y_options={})
        # A label cannot close the script element.
        evil = Table([dict(cycles.rows[0], case="</script><b>x")], cycles.keys)
        self.assertNotIn("</script><b>", build_chart_page(evil, y_options={"l2_rel": "x"}, filter_by="case"))

        with tempfile.TemporaryDirectory() as d:
            out = save_review(Path(d) / "review", cycles=cycles, branches=branch_table(cycles),
                              checks=check_invariants(cycles), digest="# d\n", chart=page)
            self.assertEqual(sorted(p.name for p in out.iterdir()),
                             ["branches.csv", "chart.html", "checks.json", "cycles.csv", "digest.md"])
            payload = json.loads((out / "checks.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], "pass")

    def test_failed_or_incomplete_evaluation_cannot_pass(self) -> None:
        saved, ev = synthetic_run(estimators=("kelly",), cycles=2)
        # Evaluation branch failed: must fail evaluation_succeeded and evaluation_complete.
        ev_fail = ExperimentReport(
            branches=[BranchResult(index=0, choices={SOURCE_BRANCH: 0},
                                   choice_labels={SOURCE_BRANCH: "0", "case": "box", "estimator": "kelly"},
                                   stages=[], error="poisson_diff crashed")],
            total_wall_time_s=0.1,
        )
        t_fail = cycle_table(saved, evaluation=ev_fail)
        self.assertEqual(t_fail.rows[0]["diff_status"], "failed")
        self.assertEqual(t_fail.rows[0]["stats_status"], "failed")
        checks = check_invariants(t_fail, saved=saved, evaluation=ev_fail)
        by = {c.name: c for c in checks}
        self.assertEqual(by["evaluation_succeeded"].status, "fail")
        self.assertEqual(by["evaluation_complete"].status, "fail")
        self.assertIn("poisson_diff crashed", by["evaluation_complete"].message)

        # Missing evaluation row ("absent") or missing_input fails; disabled/not_applicable passes.
        ev_partial = ExperimentReport(
            branches=[BranchResult(
                index=0, choices={SOURCE_BRANCH: 0},
                choice_labels={SOURCE_BRANCH: "0", "case": "box", "estimator": "kelly"},
                stages=[],
                result={"cycles": [
                    {"cycle": 0, "status": {"diff_solution": "disabled", "mesh_stats": "ok"},
                     "stats": ev.branches[0].outputs["cycles"][0]["stats"]},
                    # cycle 1 omitted -> absent
                ]},
            )],
            total_wall_time_s=0.1,
        )
        t_partial = cycle_table(saved, evaluation=ev_partial)
        self.assertEqual(t_partial.rows[0]["diff_status"], "disabled")
        self.assertEqual(t_partial.rows[1]["diff_status"], "absent")
        checks_partial = {c.name: c for c in check_invariants(t_partial, saved=saved, evaluation=ev_partial)}
        self.assertEqual(checks_partial["evaluation_complete"].status, "fail")

        # Explicitly disabled errors + not_applicable still pass cleanly.
        ev_disabled = ExperimentReport(
            branches=[BranchResult(
                index=0, choices={SOURCE_BRANCH: 0},
                choice_labels={SOURCE_BRANCH: "0", "case": "box", "estimator": "kelly"},
                stages=[],
                result={"cycles": [
                    {"cycle": k, "status": {"diff_solution": "not_applicable", "mesh_stats": "disabled"}}
                    for k in range(2)
                ]},
            )],
            total_wall_time_s=0.1,
        )
        t_dis = cycle_table(saved, evaluation=ev_disabled)
        self.assertEqual(worst_status(check_invariants(t_dis, saved=saved, evaluation=ev_disabled)), "pass")

        # Successful branch with no extracted cycles fails cycles_present.
        empty_b = BranchResult(index=0, choices={"case": "box"}, choice_labels={"case": "box"}, stages=[], result={})
        empty_saved = SavedRun(path=Path("/nonexistent"), report=ExperimentReport(branches=[empty_b], total_wall_time_s=0))
        empty_table = cycle_table(empty_saved)
        by_empty = {c.name: c for c in check_invariants(empty_table, saved=empty_saved)}
        self.assertEqual(by_empty["cycles_present"].status, "fail")
        self.assertNotIn("cycles_present", {c.name for c in check_invariants(empty_table, saved=empty_saved, require_cycles=False)})

    def test_choice_label_collisions_and_uniqueness(self) -> None:
        saved, ev = synthetic_run(estimators=("kelly",), cycles=2)
        b = saved.report.branches[0]
        colliding = BranchResult(
            index=0,
            choices={"cycle": "cA", "branch": "bA", "l2_error": "eA"},
            choice_labels={"cycle": "cA", "branch": "bA", "l2_error": "eA"},
            stages=[],
            result=b.result,
        )
        s_col = SavedRun(path=Path("/nonexistent"), report=ExperimentReport(branches=[colliding], total_wall_time_s=0.1))
        t = cycle_table(s_col, evaluation=ev)
        self.assertEqual(t.keys, ("choice_cycle", "choice_branch", "choice_l2_error"))
        self.assertEqual([r["cycle"] for r in t.rows], [0, 1])
        self.assertEqual([r["branch"] for r in t.rows], [0, 0])
        self.assertGreater(t.rows[0]["l2_error"], 0)
        self.assertEqual(t.rows[0]["choice_cycle"], "cA")
        bt = branch_table(t)
        self.assertEqual(len(bt), 1)
        self.assertEqual(bt.rows[0]["choice_branch"], "bA")

        # Two branches with identical choice labels fail uniqueness.
        dup_b = BranchResult(index=1, choices={"case": "box"}, choice_labels={"case": "box"}, stages=[], result=b.result)
        first_b = BranchResult(index=0, choices={"case": "box"}, choice_labels={"case": "box"}, stages=[], result=b.result)
        s_dup = SavedRun(path=Path("/nonexistent"), report=ExperimentReport(branches=[first_b, dup_b], total_wall_time_s=0))
        with self.assertRaisesRegex(ValueError, "share the choice labels"):
            cycle_table(s_dup)

        # Duplicate cycle index within a branch raises ValueError.
        dup_rows = [dict(t.rows[0]), dict(t.rows[0])]
        with self.assertRaisesRegex(ValueError, "repeats cycles"):
            Table(dup_rows, t.keys).groups()

    def test_diff_runs_strict_matching_cycle0_and_invalid_values(self) -> None:
        saved, ev = synthetic_run(estimators=("kelly", "recovery"), cycles=3)
        cur = cycle_table(saved, evaluation=ev)

        # Unequal choice schemas must fail regression_match instead of merging distinct branches.
        narrow_rows = [{k: v for k, v in r.items() if k != "estimator"} for r in cur.rows if r["estimator"] == "kelly"]
        narrow = Table(narrow_rows, ("case",))
        schema_diff = diff_runs(cur, narrow)
        self.assertEqual(len(schema_diff), 1)
        self.assertEqual(schema_diff[0].name, "regression_match")
        self.assertEqual(schema_diff[0].status, "fail")
        self.assertIn("choice columns differ", schema_diff[0].message)

        # Missing cycle 0 fails regression_cycle0 (cycle 1 is NOT treated as cycle 0).
        no_c0 = Table([dict(r) for r in cur.rows if r["cycle"] != 0], cur.keys)
        c0_res = [c for c in diff_runs(no_c0, cur) if c.name == "regression_cycle0"]
        self.assertEqual({c.status for c in c0_res}, {"fail"})
        self.assertTrue(all("no cycle 0" in c.message for c in c0_res))

        # None / NaN / Inf in current against finite baseline fails both cycle0 and final.
        for bad_val in (None, float("nan"), float("inf")):
            corrupted = [dict(r) for r in cur.rows]
            for r in corrupted:
                if r["estimator"] == "kelly" and r["cycle"] in (0, 2):
                    r["l2_error"] = bad_val
            by = {(c.name, c.scope): c for c in diff_runs(Table(corrupted, cur.keys), cur)}
            scope = "case=box estimator=kelly"
            self.assertEqual(by[("regression_cycle0", scope)].status, "fail", bad_val)
            self.assertEqual(by[("regression_final", scope)].status, "fail", bad_val)

        # Exact-zero baseline with 1e-16 roundoff passes via atol, fails when atol=0.
        zero_base_rows = [dict(r, l2_error=0.0, h1_error=0.0, energy_error=0.0) for r in cur.rows if r["estimator"] == "kelly"]
        tiny_cur_rows = [dict(r, l2_error=1e-16, h1_error=0.0, energy_error=0.0) for r in cur.rows if r["estimator"] == "kelly"]
        zero_base = Table(zero_base_rows, cur.keys)
        tiny_cur = Table(tiny_cur_rows, cur.keys)
        self.assertEqual(worst_status(diff_runs(tiny_cur, zero_base, atol=1e-12)), "pass")
        self.assertEqual(worst_status(diff_runs(tiny_cur, zero_base, atol=0.0)), "fail")

    def test_infinite_residual_threshold_and_insufficient_effectivity(self) -> None:
        saved, ev = synthetic_run(estimators=("kelly",), cycles=3)
        t = cycle_table(saved, evaluation=ev)

        # Positive infinite residual must fail without raising OverflowError in _fmt.
        inf_rows = [dict(r) for r in t.rows]
        inf_rows[1]["solve_residual"] = float("inf")
        by = {c.name: c for c in check_invariants(Table(inf_rows, t.keys))}
        self.assertEqual(by["solver_residual"].status, "fail")
        self.assertIn("inf", by["solver_residual"].message)

        # check_threshold(min=0) rejects +inf and nan.
        for bad_val in (float("inf"), float("nan")):
            bad_rows = [dict(r) for r in t.rows]
            bad_rows[-1]["l2_rel"] = bad_val
            res = check_threshold(Table(bad_rows, t.keys), "l2_rel", min=0)
            self.assertEqual([c.status for c in res], ["fail"], bad_val)

        # Effectivity stability with only 1 surviving finite sample reports insufficient_status, not pass.
        one_eff = [dict(r) for r in t.rows]
        one_eff[2]["effectivity_energy"] = float("nan")   # skip_cycles=1 leaves only cycle 1
        eff = check_effectivity_stability(Table(one_eff, t.keys), max_spread=2.0, insufficient_status="warn")
        self.assertEqual([c.status for c in eff], ["warn"])
        self.assertIn("insufficient evidence", eff[0].message)

        # Invalid arguments raise ValueError.
        with self.assertRaises(ValueError):
            check_invariants(t, residual_tolerance=-1)
        with self.assertRaises(ValueError):
            check_invariants(t, quality_warn=0.4, quality_fail=0.5)
        with self.assertRaises(ValueError):
            check_effectivity_stability(t, max_spread=2.0, min_samples=1)
        with self.assertRaises(ValueError):
            diff_runs(t, t, atol=float("nan"))

    def test_digest_escaping_approx_bc_and_strict_checks_json(self) -> None:
        saved, ev = synthetic_run(estimators=("kelly",), cycles=2)
        t = cycle_table(saved, evaluation=ev)
        # Approximate boundary condition warning is allowlisted, yet digest still reports the bound.
        bt = branch_table(t)
        self.assertAlmostEqual(bt.rows[0]["boundary_error_bound"], 1e-9)
        bt_esc = Table([dict(bt.rows[0], case="a|b\nc\rd")], bt.keys)
        checks = [CheckResult("weird", "warn", "case=a|b\nc", "line1\nline2|pipe",
                              {"nan_v": float("nan"), "inf_v": float("inf"), "ninf_v": float("-inf")})]
        digest = format_review_digest(bt_esc, checks, title="T")
        self.assertIn("## Approximate boundary conditions", digest)
        self.assertIn("a\\|b c d", digest)
        self.assertIn("line1 line2\\|pipe", digest)
        # No raw newline inside any Markdown table row.
        table_lines = [ln for ln in digest.splitlines() if ln.startswith("|")]
        self.assertTrue(all(ln.endswith("|") for ln in table_lines))
        with tempfile.TemporaryDirectory() as d:
            out = save_review(Path(d) / "rev", checks=checks)
            raw = (out / "checks.json").read_text(encoding="utf-8")
            self.assertNotIn("NaN", raw)
            self.assertNotIn("Infinity", raw)
            parsed = json.loads(raw)
            det = parsed["checks"][0]["details"]
            self.assertEqual(det, {"nan_v": "nan", "inf_v": "inf", "ninf_v": "-inf"})

    def test_chart_escaping_single_pass_gaps_and_ticks(self) -> None:
        saved, ev = synthetic_run(estimators=("kelly",), cycles=3)
        t = cycle_table(saved, evaluation=ev)
        # Title containing __SPEC__ must not be double-substituted, and HTML/script tokens are escaped.
        evil_rows = [dict(r, case="<!--<script>\u2028\u2029&>") for r in t.rows]
        page = build_chart_page(Table(evil_rows, t.keys), y_options={"l2_rel": "L2"},
                                filter_by="case", color_by="estimator", title="Check __SPEC__")
        self.assertIn("<title>Check __SPEC__</title>", page)
        script_body = re.search(r"<script>\n(.*)\n</script>", page, re.S).group(1)
        self.assertNotIn("<!--<script>", script_body)
        self.assertIn("\\u003c!--\\u003cscript\\u003e", script_body)
        self.assertNotIn("\u2028", script_body)
        self.assertNotIn("\u2029", script_body)

        node = shutil.which("node")
        if node is not None:
            # Verify JS syntax and test pure helpers (gap splitting + bounded ticks).
            helpers = re.search(r"// ---- pure helpers.*?// ---- end of pure helpers", script_body, re.S).group(0)
            probe = helpers + """
const assert = require("assert");
// Log-gap splitting: row 1 is <= 0 (unusable on log), so 2 separate segments (no bridge).
const rows = [{x: 1, y: 1}, {x: 2, y: 0.5}, {x: 3, y: 0}, {x: 4, y: 0.2}, {x: 5, y: 0.1}];
const d = seriesPath(rows, r => usable(r.y, true), r => r.x * 10, r => r.y * 10);
assert.strictEqual((d.match(/M/g) || []).length, 2, d);
assert.strictEqual((d.match(/L/g) || []).length, 2, d);
// Single surviving point yields empty path.
assert.strictEqual(seriesPath([{x: 1, y: 1}], r => true, r => 1, r => 1), "");
// Bounded tick loops at extreme/ulp-limited ranges.
const tTiny = ticks(1e16, 1e16 + 1, false);
assert.ok(tTiny.values.length > 0 && tTiny.values.length <= MAX_TICKS);
const tLog = ticks(1e-320, 1e305, true);
assert.ok(tLog.values.length > 0 && tLog.values.length <= MAX_TICKS);
const tEq = ticks(1e308, 1e308, true);
assert.ok(tEq.values.length > 0 && tEq.values.length <= MAX_TICKS);
"""
            with tempfile.TemporaryDirectory() as d:
                full_js = Path(d) / "chart.js"
                full_js.write_text(script_body, encoding="utf-8")
                chk = subprocess.run([node, "--check", str(full_js)], capture_output=True, text=True, check=False)
                self.assertEqual(chk.returncode, 0, chk.stderr)
                run = subprocess.run([node, "-e", probe], capture_output=True, text=True, check=False)
                self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
