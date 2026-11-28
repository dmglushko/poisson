"""End-to-end tests of the verification stages: case -> gmsh -> import, caching, saved runs, the
safety checks of the gmsh stage and the poisson_case CLI, the analysis stages (diff_solution,
mesh_stats), amr_loop, and evaluating a saved AMR run with poisson_runner.analysis."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import h5py

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from poisson_runner import (  # noqa: E402
    AmrCycle,
    Artifact,
    Cache,
    Case,
    Stage,
    StageCall,
    amr_loop,
    compare,
    diff_solution,
    dirichlet,
    gmsh_mesh,
    load_run,
    mesh_stats,
    resolve_binary,
    robin,
    run_experiment,
)
from poisson_runner.analysis import (  # noqa: E402
    branch_table,
    check_invariants,
    cycle_table,
    evaluate_cycles,
    worst_status,
)

# A dielectric, a floating metal plate, and a screened dielectric between u = 0 and a Robin face.
PLANAR = Case.of(
    "planar_layers",
    layers=[
        {"name": "oxide", "thickness": 1, "eps_r": 3.9},
        {"name": "plate", "thickness": 0.5, "metal": True},
        {"name": "si", "thickness": 1.5, "eps_r": 11.7},
    ],
    left=dirichlet(0),
    right=robin(0.5, 0.1),
)
SCREENED = Case.of(
    "planar_layers",
    layers=[{"name": "doped", "thickness": 3, "eps_r": 11.7, "screening_length": 0.5}],
    left=dirichlet(0.3),
    right=dirichlet(1.7),
)
BALL = Case.of(
    "spherical_layers",
    layers=[{"name": "core", "thickness": 2, "eps_r": 3.9, "screening_length": 2}],
    outer={"type": "dirichlet", "value": 0},
    charge=-1,
)

# u = x / 2 between u = 0 and u = 1: linear, so its nodal interpolant is exact.
LINEAR = Case.of(
    "planar_layers",
    layers=[{"name": "oxide", "thickness": 2, "eps_r": 3.9}],
    left=dirichlet(0),
    right=dirichlet(1),
)

# A stand-in solver stage: writes u = x / 2 + bump * x (2 - x) as a NodalField (exact for LINEAR
# when bump = 0), so the AMR and analysis stages can be tested without scikit-fem.
_FIELD_SCRIPT = """
import json, sys
from pathlib import Path
import h5py, numpy as np
mesh, out, info, settings = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
with h5py.File(mesh, "r") as f:
    x = f["nodes"][:, 0]
u = x / 2 + settings["bump"] * x * (2 - x)
with h5py.File(out, "w", track_order=False) as h5:
    h5.attrs.create("schema", np.bytes_("NodalField"))
    h5.attrs.create("schema_version", np.uint32(1), dtype="<u4")
    h5.create_dataset("u", data=u.astype("<f8"))
    g = h5.create_group("point_sources")
    g.create_dataset("position", data=np.zeros((0, 3), "<f8"))
    g.create_dataset("value", data=np.zeros(0, "<f8"))
    g.create_dataset("element", data=np.zeros(0, "<u4"))
Path(info).write_text(json.dumps({"type": "Field", "time": 0.0, "residual": 0.0, "iterations": 1, "warnings": []}))
"""


def field_stage(script: Path) -> Stage:
    def build(call: StageCall) -> list[str]:
        return [sys.executable, str(script), str(call.inputs["mesh"].path), str(call.outputs["out"]),  # type: ignore[union-attr]
                str(call.info_path), json.dumps(call.settings)]

    return Stage(name="test_field", build_command=build, executable=Path(sys.executable), code_files=[script],
                 output_specs={"out": ".h5"}, version="test_field_v1", track_shared_libs=False)


AMR_CONFIG = {
    "estimator": {"type": "kelly"},
    "marker": {"type": "dorfler", "theta": 0.5},
    "refiner": {"type": "red_green"},
    "adapter": {"max_elements": 200000},
}


@unittest.skipIf(shutil.which("gmsh") is None, "gmsh is not installed")
class VerificationRunnerTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="poisson_verification_test_")
        self.tmp = Path(self._tmp.name)
        self.cache = Cache(self.tmp / "cache")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_case_meshes_and_caching(self) -> None:
        def experiment(run):
            case = compare("case", {"planar": PLANAR, "screened": SCREENED, "ball": BALL})
            h = compare("h", [0.4, 0.2])
            return {"mesh": run.case_mesh(case, h_max=h), "case": case}

        report = run_experiment(experiment, cache=self.cache)
        self.assertEqual(len(report.branches), 6)
        self.assertTrue(all(b.ok for b in report.branches), [b.error for b in report.branches])
        by = {(b.choice_labels["case"], b.choice_labels["h"]): b for b in report.branches}
        for b in report.branches:
            self.assertEqual(b["mesh"].info["warnings"], [])

        with h5py.File(by[("planar", "0.2")]["mesh"].path, "r") as f:
            names = f["materials/name_bytes"][:].tobytes().decode()
            self.assertTrue(all(n in names for n in ("oxide", "plate", "si")))
            self.assertEqual(int(f.attrs["screened"]), 1)
            self.assertEqual(f["charges/value"].shape, (0,))
        with h5py.File(by[("ball", "0.2")]["mesh"].path, "r") as f:
            self.assertEqual(list(f["charges/value"][:]), [-1])
        # Finer h, more tets.
        with h5py.File(by[("screened", "0.4")]["mesh"].path, "r") as a, h5py.File(by[("screened", "0.2")]["mesh"].path, "r") as b:
            self.assertGreater(b["elements/node"].shape[0], a["elements/node"].shape[0])

        # Re-running is all cache hits.
        self.assertEqual(run_experiment(experiment, cache=self.cache).cache_misses, 0)

    def test_saved_run_keeps_the_case(self) -> None:
        def experiment(run):
            return {"mesh": run.case_mesh(BALL, h_max=0.8), "case": BALL}

        run_experiment(experiment, cache=self.cache).save(self.tmp / "saved")
        saved = load_run(self.tmp / "saved")
        self.assertEqual(saved.branches[0]["case"], BALL)   # the case comes back as a Case

        unscreened = Case.of("planar_layers", layers=[{"name": "oxide", "thickness": 1, "eps_r": 3.9}], screened=False)
        mesh = run_experiment(lambda run: run.case_mesh(unscreened, h_max=0.5), cache=self.cache).branches[0].result
        with h5py.File(mesh.path, "r") as f:
            self.assertEqual(int(f.attrs["screened"]), 0)   # imported as the case says

    def test_refinement_near_charge_and_options(self) -> None:
        image = Case.of("grounded_ball_image", radius=5, eps_r=3.9, charge=-1, position=[1, 0.5, -0.5])

        def experiment(run):
            refined = compare("refined", [False, True])
            options = {"h_charge": 0.2, "r_fine": 0.5, "r_coarse": 2} if refined else {}
            mesh = run.case_mesh(image, h_max=1.0, algorithm="del3d", optimize=True, **options)
            with h5py.File(mesh.path, "r") as f:
                return {"nodes": int(f["nodes"].shape[0])}

        report = run_experiment(experiment, cache=self.cache)
        self.assertTrue(all(b.ok for b in report.branches), [b.error for b in report.branches])
        nodes = {b.choice_labels["refined"]: b.scalars["nodes"] for b in report.branches}
        self.assertGreater(nodes["True"], nodes["False"])

        def bad(run):
            run.case_mesh(image, h_max=1.0, h_charge=0.2, r_fine=2, r_coarse=1)

        with self.assertRaises(ValueError):
            run_experiment(bad, cache=self.cache)

    def test_dry_run_of_a_cached_charge_free_case_runs_nothing(self) -> None:
        def experiment(run):
            return {"mesh": run.case_mesh(PLANAR, h_max=0.5)}

        run_experiment(experiment, cache=self.cache)
        dry = run_experiment(experiment, cache=self.cache, dry_run=True)
        self.assertEqual(dry.cache_misses, 0, [(s.stage, s.status) for s in dry.branches[0].stages])

    def test_dag_mode_handles_charge_free_case_mesh_on_cold_cache(self) -> None:
        from poisson_runner import plan_dag, run_dag_task

        def experiment(run):
            return {"mesh": run.case_mesh(PLANAR, h_max=0.5)}

        plan = plan_dag(experiment, cache=self.cache)
        payload = plan.to_dict()
        for g in plan.groups:
            for i in range(len(g.units)):
                run_dag_task(experiment, payload, g.id, i, cache=self.cache)
        collected = run_experiment(experiment, cache=self.cache, cache_mode="read_only", require_cached=True)
        self.assertEqual(collected.cache_misses, 0)
        self.assertEqual(collected.branches[0]["mesh"].info["warnings"], [])

    def test_geo_must_be_self_contained(self) -> None:
        box = self.tmp / "box.geo"
        box.write_text('SetFactory("OpenCASCADE");\nBox(1) = {0, 0, 0, 1, 1, 1};\n'
                       'Physical Volume("oxide") = {1};\nPhysical Surface("0V") = {1:6};\n', encoding="utf-8")
        main = self.tmp / "main.geo"
        main.write_text('Include "box.geo";\n', encoding="utf-8")
        commented = self.tmp / "commented.geo"
        commented.write_text(box.read_text(encoding="utf-8") + '// Include "other.geo";\n/* Merge "x.msh"; */\n', encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "Include"):
            run_experiment(lambda run: gmsh_mesh(run, main, h_max=0.5), cache=self.cache)
        # A "//" inside a string is not a comment.
        url = self.tmp / "url.geo"
        url.write_text('Printf("http://example.invalid"); Include "box.geo";\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Include"):
            run_experiment(lambda run: gmsh_mesh(run, url, h_max=0.5), cache=self.cache)
        report = run_experiment(lambda run: gmsh_mesh(run, commented, h_max=0.5), cache=self.cache)
        self.assertTrue(report.branches[0].ok)

    def test_cli_does_not_publish_part_of_its_outputs(self) -> None:
        config = self.tmp / "case.json"
        config.write_text(json.dumps({"case": PLANAR.spec()}), encoding="utf-8")
        geo = self.tmp / "case.geo"
        geo.write_text("old", encoding="utf-8")
        info_dir = self.tmp / "info"
        info_dir.mkdir()
        proc = subprocess.run(
            [str(resolve_binary("poisson_case")), "--config", str(config), "--geo-out", str(geo),
             "--materials-out", str(self.tmp / "case.yaml"), "--charges-out", str(self.tmp / "case.cha"),
             "--info-out", str(info_dir)],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("is a directory", proc.stderr)
        self.assertEqual(geo.read_text(encoding="utf-8"), "old")
        self.assertFalse((self.tmp / "case.yaml").exists())

    def _script(self) -> Path:
        script = self.tmp / "field.py"
        script.write_text(_FIELD_SCRIPT, encoding="utf-8")
        return script

    def test_diff_and_mesh_stats_stages(self) -> None:
        stage = field_stage(self._script())

        def experiment(run):
            bump = compare("bump", [0.0, 0.05])
            mesh = run.case_mesh(LINEAR, h_max=0.25)
            field = run.run_stage(stage, inputs={"mesh": mesh}, settings={"bump": bump})
            return {"diff": run.diff_solution(mesh, field, LINEAR), "stats": run.mesh_stats(mesh), "mesh": mesh,
                    "diff_q2": diff_solution(run, mesh, field, LINEAR, quadrature_degree=2, exclusion_radius=0.5)}

        report = run_experiment(experiment, cache=self.cache)
        self.assertTrue(all(b.ok for b in report.branches), [b.error for b in report.branches])
        exact, bumped = (report.branches[i] for i in (0, 1))
        d = exact["diff"].info
        self.assertLess(d["l2_error"], 1e-12)
        self.assertLess(d["energy_error"], 1e-11)
        self.assertGreater(d["energy_exact"], 0)
        self.assertAlmostEqual(d["measured_volume"], 2.0, places=9)
        self.assertEqual(d["excluded_elements"], 0)
        self.assertEqual(d["warnings"], [])
        # The bump 0.05 x (2 - x) has L2 norm 0.05 sqrt(16 / 15) on the 2 x 1 x 1 box; its
        # gradient has energy norm sqrt(3.9) |0.05 (2 - 2x)| integrated: 0.05 sqrt(3.9 * 8 / 3).
        b = bumped["diff"].info
        self.assertAlmostEqual(b["l2_error"], 0.05 * (16 / 15) ** 0.5, delta=0.005)
        self.assertAlmostEqual(b["energy_error"], 0.05 * (3.9 * 8 / 3) ** 0.5, delta=0.01)
        self.assertAlmostEqual(b["energy_error"], 3.9**0.5 * b["h1_error"], places=12)   # unscreened: c = 0
        self.assertAlmostEqual(bumped["diff_q2"].info["exclusion_radius"], 0.5)
        with h5py.File(bumped["diff"].path, "r") as f:
            self.assertEqual(f.attrs["schema"].decode() if isinstance(f.attrs["schema"], bytes) else f.attrs["schema"], "ErrorFields")
            self.assertAlmostEqual(float(f.attrs["exclusion_radius"]), b["exclusion_radius"], places=12)
            self.assertEqual(f["element_energy_squared"].shape, f["element_l2_squared"].shape)
            self.assertAlmostEqual(float(f["element_l2_squared"][:].sum()), b["l2_error"] ** 2, places=12)
            self.assertAlmostEqual(float(f["element_l2_exact_squared"][:].sum()), b["l2_exact"] ** 2, places=12)
            self.assertAlmostEqual(float(f["element_energy_exact_squared"][:].sum()), b["energy_exact"] ** 2, places=12)
            self.assertAlmostEqual(float(f["element_measured_volume"][:].sum()), b["measured_volume"], places=12)
            self.assertEqual(set(int(v) for v in f["element_kind"][:]), {0})
        st = exact["stats"].info
        with h5py.File(exact["mesh"].path, "r") as f:
            n_nodes, n_tets = f["nodes"].shape[0], f["elements/node"].shape[0]
        self.assertEqual((st["n_nodes"], st["n_elements"]), (n_nodes, n_tets))
        self.assertAlmostEqual(st["volume_total"], 2.0, places=9)
        self.assertTrue(0 < st["mean_ratio_min"] <= st["mean_ratio_p05"] <= st["mean_ratio_median"] <= 1)
        self.assertLessEqual(st["h_min"], st["h_max"])
        self.assertLess(st["h_max"], 1.0)   # gmsh's h_max is a target size, not a bound
        with h5py.File(exact["stats"].path, "r") as f:
            self.assertEqual(f["mean_ratio"].shape, (n_tets,))
            self.assertAlmostEqual(float(f["volume"][:].sum()), st["volume_total"], places=12)
            self.assertAlmostEqual(float(f["diameter"][:].min()), st["h_min"], places=12)
            self.assertAlmostEqual(float(f["diameter"][:].max()), st["h_max"], places=12)
        # Re-running is all cache hits; explicit default quadrature_degree=4 shares the cache entry with None.
        self.assertEqual(run_experiment(experiment, cache=self.cache).cache_misses, 0)
        q4 = run_experiment(
            lambda run: diff_solution(run, exact["mesh"], exact["diff"].info and run.run_stage(
                stage, inputs={"mesh": exact["mesh"]}, settings={"bump": 0.0}), LINEAR, quadrature_degree=4),
            cache=self.cache,
        )
        self.assertEqual(q4.cache_misses, 0)

        def wrong(run):
            mesh = run.case_mesh(LINEAR, h_max=0.5)
            field = run.run_stage(stage, inputs={"mesh": mesh}, settings={"bump": 0.0})
            return run.diff_solution(mesh, field, PLANAR)

        failed = run_experiment(wrong, cache=self.cache, continue_on_error=True).branches[0]
        self.assertFalse(failed.ok)
        self.assertIn("does not have", failed.error)
        with self.assertRaises(ValueError):
            run_experiment(lambda run: diff_solution(run, "x.h5", "y.h5", LINEAR, exclusion_radius=-1), cache=self.cache)
        with self.assertRaises(ValueError):
            run_experiment(lambda run: diff_solution(run, "x.h5", "y.h5", LINEAR, quadrature_degree=21), cache=self.cache)

    def test_amr_loop_saved_and_analysed(self) -> None:
        stage = field_stage(self._script())

        def experiment(run):
            cycles = compare("max_cycles", [1, 3])
            mesh = run.case_mesh(LINEAR, h_max=0.5)

            def solve(run, mesh):
                return {"field": run.run_stage(stage, inputs={"mesh": mesh}, settings={"bump": 0.05})}

            out = amr_loop(run, mesh, solve, adapt_config=AMR_CONFIG, max_cycles=cycles)
            return {**out, "case": LINEAR}

        dry = run_experiment(experiment, cache=self.cache, dry_run=True)
        self.assertTrue(all(b.ok for b in dry.branches), [b.error for b in dry.branches])
        self.assertEqual(dry.branches[1]["status"], "dry_run")
        self.assertEqual(len(dry.branches[1]["cycles"]), 3)

        report = run_experiment(experiment, cache=self.cache)
        self.assertTrue(all(b.ok for b in report.branches), [b.error for b in report.branches])
        one, three = report.branches
        self.assertEqual(len(one["cycles"]), 1)
        self.assertIsNone(one["cycles"][0].eta)
        self.assertEqual(one["status"], "max_cycles")
        cycles = three["cycles"]
        self.assertEqual([c.cycle for c in cycles], [0, 1, 2])
        self.assertTrue(all(isinstance(c, AmrCycle) for c in cycles))
        self.assertEqual([c.adapt_status for c in cycles], ["adapted", "adapted", None])
        self.assertEqual(three["mesh"], cycles[-1].mesh)
        self.assertEqual(three["solution"], cycles[-1].solution)
        self.assertIsInstance(cycles[0].eta, Artifact)
        self.assertEqual(cycles[0].solve_info["type"], "Field")
        self.assertGreater(cycles[0].adapt_info["elements_after"], cycles[0].adapt_info["elements_before"])

        report.save(self.tmp / "amr")
        saved = load_run(self.tmp / "amr")
        reloaded = saved.branches[1]["cycles"]
        self.assertTrue(all(isinstance(c, AmrCycle) for c in reloaded))
        self.assertEqual(reloaded[2].solution.content_id, cycles[2].solution.content_id)

        ev = evaluate_cycles(saved, cache=self.cache)
        table = cycle_table(saved, evaluation=ev)
        rows = table.where(max_cycles=3).rows
        self.assertEqual([r["cycle"] for r in rows], [0, 1, 2])
        self.assertTrue(all(r["l2_error"] is not None and r["l2_error"] > 0 for r in rows))
        # The stand-in solver adds the bump on every mesh, so the error tends to the bump's own
        # energy norm 0.05 sqrt(3.9 * 8 / 3) as the interpolant of the bump improves.
        bump_energy = 0.05 * (3.9 * 8 / 3) ** 0.5
        self.assertLess(abs(rows[-1]["energy_error"] - bump_energy), abs(rows[0]["energy_error"] - bump_energy))
        self.assertLess(rows[0]["n_nodes"], rows[-1]["n_nodes"])
        self.assertTrue(rows[0]["effectivity_energy"] > 0)    # kelly: an error norm
        self.assertTrue(rows[-1]["effectivity_energy"] != rows[-1]["effectivity_energy"])   # not estimated: NaN
        self.assertEqual(worst_status(check_invariants(table, saved=saved)), "pass")
        b = branch_table(table).where(max_cycles=3).rows[0]
        self.assertEqual(b["cycles"], 3)
        self.assertEqual(b["energy_error_fit_points"], 3)
        self.assertAlmostEqual(b["final_energy_error"], rows[-1]["energy_error"])
        # Evaluating again is all cache hits.
        self.assertEqual(evaluate_cycles(saved, cache=self.cache).cache_misses, 0)

        with self.assertRaises(ValueError):
            run_experiment(lambda run: amr_loop(run, "m.h5", lambda r, m: None, adapt_config={}, max_cycles=0), cache=self.cache)

    def test_amr_loop_early_stops_sharded_and_invalid_status(self) -> None:
        stage = field_stage(self._script())

        def experiment(run):
            stop = compare("stop", ["converged", "limit"])
            mesh = run.case_mesh(LINEAR, h_max=0.5)
            cfg = {
                "estimator": {"type": "kelly"},
                "marker": {"type": "dorfler", "theta": 0.5},
                "refiner": {"type": "red_green"},
                "adapter": {"absolute_tolerance": 1e6, "max_elements": 200000} if stop == "converged"
                else {"max_elements": 1},
            }

            def solve(run, mesh):
                return {"field": run.run_stage(stage, inputs={"mesh": mesh}, settings={"bump": 0.05})}

            return {**amr_loop(run, mesh, solve, adapt_config=cfg, max_cycles=4), "case": LINEAR}

        # Run in two shards and collect read-only.
        for i in (0, 1):
            sh = run_experiment(experiment, cache=self.cache, shard=(i, 2))
            self.assertTrue(all(b.ok for b in sh.branches), [b.error for b in sh.branches])
        collected = run_experiment(experiment, cache=self.cache, cache_mode="read_only", require_cached=True)
        self.assertTrue(all(b.ok for b in collected.branches), [b.error for b in collected.branches])
        by = {b.choice_labels["stop"]: b for b in collected.branches}
        self.assertEqual(by["converged"]["status"], "converged")
        self.assertEqual(len(by["converged"]["cycles"]), 1)
        self.assertEqual(by["limit"]["status"], "limit_reached")
        self.assertEqual(len(by["limit"]["cycles"]), 1)

        # Missing or unknown live adapt status raises RuntimeError (never turns into "None").
        from unittest import mock
        import poisson_runner.stages as stages_mod

        fake_mesh = Artifact(path=self.tmp / "m.h5", content_id="m", name="mesh", info={})
        fake_sol = Artifact(path=self.tmp / "s.h5", content_id="s", name="sol", info={})
        for bad_status in (None, "bogus"):
            adapted = {
                "mesh": Artifact(path=self.tmp / "m2.h5", content_id="m2", name="mesh",
                                 info={} if bad_status is None else {"status": bad_status}),
                "parents": fake_mesh, "state": fake_mesh, "eta": fake_mesh, "marked": fake_mesh,
            }
            with mock.patch.object(stages_mod, "adapt_mesh", return_value=adapted):
                failed = run_experiment(
                    lambda run: amr_loop(run, fake_mesh, lambda r, m: fake_sol, adapt_config={}, max_cycles=2),
                    cache=self.cache, continue_on_error=True,
                ).branches[0]
                self.assertFalse(failed.ok)
                self.assertIn("adapt_mesh reported status", failed.error)

    def test_cli_publish_failure_leaves_existing_target_intact(self) -> None:
        config = self.tmp / "case.json"
        config.write_text(json.dumps({"case": PLANAR.spec()}), encoding="utf-8")
        missing_parent = self.tmp / "no_such_dir" / "case.yaml"
        geo = self.tmp / "keep.geo"
        geo.write_text("original", encoding="utf-8")
        proc = subprocess.run(
            [str(resolve_binary("poisson_case")), "--config", str(config), "--geo-out", str(geo),
             "--materials-out", str(missing_parent), "--charges-out", str(self.tmp / "case.cha")],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(geo.read_text(encoding="utf-8"), "original")

    def test_case_record(self) -> None:
        self.assertEqual(Case.of("x", a=(1, 2)).spec()["params"], {"a": [1, 2]})
        # Parameters are read-only, so a case cannot change its hash inside a set.
        layered = Case.of("x", layers=[{"thickness": 1}])
        members = {layered}
        with self.assertRaises(TypeError):
            layered.params["layers"][0]["thickness"] = 2   # type: ignore[index]
        self.assertIn(layered, members)
        self.assertEqual(Case.from_dict(layered.to_dict()), layered)
        self.assertEqual(hash(Case.of("x", a=1, b=2)), hash(Case("x", {"b": 2, "a": 1})))
        self.assertFalse(Case.of("x", screened=False).screened)
        with self.assertRaises(TypeError):
            Case.of("x", a=object())
        with self.assertRaises(ValueError):
            Case("", {})
        # Equal cases hash equally; 1 and 1.0 are the same number, true is not 1.
        self.assertEqual(Case.of("x", t=1), Case.of("x", t=1.0))
        self.assertEqual(hash(Case.of("x", t=1)), hash(Case.of("x", t=1.0)))
        self.assertEqual(hash(Case.of("x", t=-0.0)), hash(Case.of("x", t=0)))
        self.assertNotEqual(Case.of("x", t=True), Case.of("x", t=1))
        self.assertEqual(len({Case.of("x", t=1), Case.of("x", t=1.0)}), 1)
        self.assertTrue(Case.of("x", screened=None).screened)   # null means the default, as in C++
        import poisson_runner
        for name in ("Case", "dirichlet", "case_mesh", "gmsh_mesh", "case_inputs", "make_gmsh_stage", "diff_solution",
                     "mesh_stats", "amr_loop", "AmrCycle", "make_diff_stage", "make_mesh_stats_stage"):
            self.assertIn(name, poisson_runner.__all__)


if __name__ == "__main__":
    unittest.main()
