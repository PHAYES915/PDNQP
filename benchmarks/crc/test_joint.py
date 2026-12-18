"""Run from the project root with unittest discovery. No Slurm access."""
import json
import os
import subprocess
from pathlib import Path
import tempfile
import unittest

import joint
import audit_target
import fused_trial
import review_panels
import joint_report
from package_row_shift_gpu import freeze


class JointTests(unittest.TestCase):
    def test_fused_openmp_panel(self):
        original = list(fused_trial.schedule())
        extended = list(fused_trial.schedule("fused-openmp"))
        self.assertEqual(len(original), 20)
        self.assertEqual(extended[:20], original)
        self.assertEqual(len(extended), 24)
        self.assertEqual({t["problem"] for t in extended[20:]}, {"QPNBAND"})
        for i in range(0, len(extended), 4):
            flags = [t["fused_trial"] for t in extended[i:i+4]]
            self.assertIn(flags, ([0, 1, 1, 0], [1, 0, 0, 1]))

    @unittest.skipUnless(os.environ.get("PDNQP_TEST_SOLVER"), "set PDNQP_TEST_SOLVER for native CPU integration")
    def test_consolidated_controls(self):
        exe = os.environ["PDNQP_TEST_SOLVER"]
        def read(*args):
            lines = subprocess.check_output([exe, *args], text=True).splitlines()
            return dict(line.split("=", 1) for line in lines if not line.startswith("#"))
        public = read("--defaults")
        expert = read("--expert-defaults")
        policies = {name + "_policy" for name in
                    ("penalty", "inner", "scaling", "convergence", "polish")}
        self.assertEqual(len(public), 20)
        self.assertEqual(len(expert), 92)
        self.assertEqual(expert["reduced_face"], "0")
        self.assertNotIn("reduced_face", public)
        self.assertEqual(expert["fused_trial"], "1")
        self.assertNotIn("fused_trial", public)
        self.assertEqual({k for k in public if k not in expert}, policies)
        for key in policies:
            self.assertEqual(public[key], "manual")
        for key in ("stalled_row_growth", "penalty_stall_window", "step_recovery", "stop_check_interval",
                    "gamma_margin", "center_rate", "active_set_fit", "anderson_ridge", "warp_mass"):
            self.assertIn(key, expert)
            self.assertNotIn(key, public)
        for key in public.keys() - policies:
            self.assertEqual(public[key], expert[key])
        configs = joint.ROOT / "benchmarks/configs"
        controllers = {"row_penalty_shift_ratio", "stalled_row_growth", "stall_eligibility",
                       "original_feasibility_guard", "penalty_stall_window", "uniform_penalty_growth",
                       "penalty_growth", "stalled_slack_clear", "stop_check_interval", "step_recovery",
                       "inner_tolerance_update_interval", "consistent_dual_start", "tighten_on_center_move",
                       "feasibility_forcing_fraction"}
        for name in audit_target.TARGETS + ("LEUVEN7", "A0NSDSDS"):
            path, _, model = joint.model_for(joint.ROOT / "benchmark-data", name)
            def expand(items, *options):
                return read(path, "--effective-settings", *options, *[x for v in items for x in ("--set", v)])
            self.assertEqual(expert, expand([]))
            self.assertEqual(expert, expand([f"{k}={v}" for k, v in public.items()],
                                            "--config", configs / "automatic-solver.cfg"))
            for profile in ("standard", "high"):
                cfg, flags = joint.settings(model, dict(problem=name, profile=profile, arm="candidate",
                                                        phase="trace", interval=8))
                base = ["--config", cfg] if cfg else []
                tol = joint.PROFILES[profile][0]
                limits = [f"abs_tol={tol}", f"rel_tol={tol}", "outer_trace_interval=8"]
                expected = expand(flags + limits, *base)
                legacy = [v for v in flags if v.split("=")[0] not in controllers]
                self.assertEqual(expected, expand(legacy + limits, *base, "--config", configs / "automatic-controls.cfg"))
                self.assertEqual(expected, expand(limits, "--config", configs / "automatic-solver.cfg"))
                with tempfile.TemporaryDirectory() as folder:
                    file = Path(folder) / "manual.cfg"
                    file.write_text("".join(f"{k}={v}\n" for k, v in expected.items()))
                    self.assertEqual(expected, expand([], "--config", file))
        for values in (["inner_policy=unknown"], ["penalty_policy=auto", "stalled_row_growth=3"],
                       ["step_recovery=0.2", "inner_policy=auto"], ["scaling_policy=auto", "selective_tuning=1"],
                       ["convergence_policy=auto", "original_complementarity=1"],
                       ["polish_policy=auto", "multiplier_fit_sweeps=1"]):
            bad = subprocess.run([exe, path, "--effective-settings", *[x for v in values for x in ("--set", v)]],
                                 capture_output=True)
            self.assertNotEqual(bad.returncode, 0)

    def test_review_studies(self):
        from collections import defaultdict
        for p in review_panels.PANELS:
            table = list(joint.schedule(p))
            self.assertLessEqual(sum(t["time_limit"] for t in table), 600)
            groups = defaultdict(list)
            for row in table:
                groups[row["problem"]].append(row)
            for rows in groups.values():
                self.assertEqual(len({(t["pass_cap"], t["time_limit"], t["profile"]) for t in rows}), 1)
                arms = [t["arm"] for t in rows]
                self.assertIn("candidate", arms)
                if p.endswith("cadence"):
                    self.assertEqual(arms, arms[::-1])
                    self.assertEqual(set(arms), {"candidate", "cadence_16", "cadence_24", "cadence_32"})
                    self.assertTrue(all(arms.count(a) == 2 and arm["interval"] == 0
                                        for a, arm in zip(arms, rows)))
                else:
                    self.assertEqual(len(arms), len(set(arms)))
                    self.assertTrue(all(t["interval"] > 0 for t in rows))
            if p.endswith("siblings"):
                self.assertEqual(len(groups), 25)
                self.assertFalse(groups.keys() & review_panels.BASE.keys())
            if p.endswith("high"):
                self.assertEqual(len(groups), 7)
                self.assertTrue(all(t["profile"] == "high" for t in table))

    def test_cadence_and_algorithm_are_separable(self):
        from scipy.sparse import csr_matrix
        for name in review_panels.BASE:
            _, _, model = joint.model_for(joint.ROOT / "benchmark-data", name)
            table = [t for t in joint.schedule("review-core") if t["problem"] == name]
            configs = {}
            for t in table:
                _, flags = joint.settings(model, t)
                configs[t["arm"]] = dict(x.split("=", 1) for x in flags)
                self.assertEqual(len(configs[t["arm"]]), len(flags))
            self.assertEqual(configs["infrastructure"], dict(configs["previous"], stop_check_interval="8"))
            frozen = next(t for t in audit_target.schedule() if t["problem"] == name and t["arm"] == "candidate")
            _, flags = joint.settings(model, dict(frozen, interval=16))
            self.assertEqual(configs["candidate"], dict(x.split("=", 1) for x in flags))
            self.assertEqual(configs["no_polish"]["multiplier_fit_sweeps"], "0")
            self.assertEqual(configs["no_polish"]["feasibility_polish_sweeps"], "0")
        box = (None, None, csr_matrix((0, 2)), [], 0)
        self.assertEqual(audit_target.branch(box), "bounds")
        self.assertNotIn("feasibility_polish_sweeps=8192", audit_target.settings(box, {"arm": "candidate"}, []))

    def test_new_arms_and_worker_inputs(self):
        import tarfile
        with tempfile.TemporaryDirectory() as folder:
            freeze(Path(folder), "review-core")
            package = next(Path(folder).glob("*.tgz"))
            with tarfile.open(package) as f:
                manifest = json.load(f.extractfile(package.stem + "/panels.json"))
                self.assertEqual(manifest["review-core"], list(joint.schedule("review-core")))
                self.assertTrue(all(package.stem + "/" + name in f.getnames() for name in
                                    ("src/polish.hpp", "src/polish.cpp", "benchmarks/crc/review_panels.py",
                                     "src/model_digest.hpp", "benchmarks/configs/automatic-solver.cfg",
                                     "tests/cuda_spmv_tests.cu")))
        for name, arm, k in (("CLEUVEN3", "column_mass", "scaled_primal_mass"),
                             ("MPC3", "balance", "balance_penalty_growth"),
                             ("NCVXQP8", "refit", "restoration_refit_sweeps"),
                             ("QPNBLEND", "batch", "stalled_row_batch")):
            _, _, model = joint.model_for(joint.ROOT / "benchmark-data", name)
            t = next(t for panel in review_panels.PANELS for t in joint.schedule(panel)
                     if t["problem"] == name and t["arm"] == arm)
            def settings(a):
                return dict(x.split("=", 1) for x in joint.settings(model, dict(t, arm=a))[1])
            past, new = settings("candidate"), settings(arm)
            self.assertEqual({key for key in past.keys() | new.keys() if past.get(key) != new.get(key)}, {k})

    def test_audit_target(self):
        rows = list(joint.schedule(audit_target.PANEL))
        self.assertEqual(len(rows), 52)
        self.assertEqual(sum(r["time_limit"] for r in rows), 583)
        self.assertEqual(len({r["problem"] for r in rows} - set(audit_target.TARGETS)), 5)
        for name, _, _, extra in audit_target.CASES:
            _, _, model = joint.model_for(joint.ROOT / "benchmark-data", name)
            trials = [t for t in rows if t["problem"] == name]
            self.assertEqual(len({(t["pass_cap"], t["time_limit"]) for t in trials}), 1)
            timed = [t["arm"] for t in trials if t["phase"] == "time"]
            self.assertEqual(timed, timed[::-1])
            self.assertEqual(sorted(timed), ["candidate"] * 2 + ["previous"] * 2)
            configs = {}
            for trial in trials:
                self.assertEqual(trial["interval"], 8 if trial["phase"] == "trace" else 0)
                cfg, flags = joint.settings(model, trial)
                options = dict(x.split("=") for x in flags)
                self.assertEqual(len(flags), len(options))
                if trial["arm"] == "previous":
                    self.assertEqual((cfg, flags), joint.settings(model, dict(
                        arm="joint", profile="standard", problem=name, interval=trial["interval"])))
                options.pop("outer_trace_interval")
                self.assertEqual(configs.setdefault(trial["arm"], options), options)
            if extra and name in audit_target.TARGETS:
                self.assertEqual(len(set(configs[extra].items()) ^ set(configs["candidate"].items())),
                                 2 if extra == "short_fit" else 1)
            if name == "LEUVEN7":
                self.assertNotIn("uniform_penalty_growth", configs["candidate"])
                self.assertEqual(configs[extra]["uniform_penalty_growth"], "1")

    def test_panels(self):
        lengths = (8, 54, 56, 107, 107)
        for name, length in zip(joint.PANELS, lengths):
            trials = list(joint.schedule(name))
            self.assertEqual(len(trials), length)
            self.assertLessEqual(sum(t["time_limit"] for t in trials), 600)
            if length == 107:
                self.assertEqual({t["problem"] for t in trials}, set(joint.manifest()))
                self.assertTrue(all(t["interval"] == 64 for t in trials))
        groups = {}
        for t in joint.schedule("joint-trace"):
            groups.setdefault((t["problem"], t["profile"]), []).append(t)
        for rows in groups.values():
            self.assertTrue(all(t["interval"] == 16 for t in rows))
            self.assertLessEqual({"joint", "reference", "growth", "fit"}, {t["arm"] for t in rows})
            self.assertEqual(len({(t["pass_cap"], t["time_limit"]) for t in rows}), 1)
        for key in groups:
            rows = [t for t in joint.schedule("joint-time") if (t["problem"], t["profile"]) == key]
            self.assertTrue(all(t["interval"] == 0 for t in rows))
            self.assertEqual([t["arm"] for t in rows], [t["arm"] for t in reversed(rows)])

    def test_no_undeclared_treatment(self):
        for name in ("SOSQP2", "QPNBLEND", "A0NSDSDS"):
            _, _, model = joint.model_for(joint.ROOT/"benchmark-data", name)
            trial = dict(arm="reference", profile="standard", problem=name, interval=16)
            config, base = joint.settings(model, trial)
            self.assertIn("original_coordinate_stop=1", base)
            # Check the treatments actually scheduled for this structure.
            # The 32-sweep legacy comparator runs only on SOSQP2. Fixed-heavy
            # controls retain their existing 8192-sweep limit across both arms.
            scheduled = {t["arm"] for panel in joint.PANELS + joint.LOCAL for t in joint.schedule(panel)
                         if t["problem"] == name and t["profile"] == "standard"}
            self.assertIn("joint", scheduled)
            for arm in scheduled:
                cfg, flags = joint.settings(model, dict(trial, arm=arm))
                self.assertEqual(config, cfg)
                self.assertEqual(flags, base[:-1] + joint.ARMS[arm] + base[-1:])
                self.assertEqual(len(flags), len({f.split("=")[0] for f in flags}))

    def test_score_checks_status_time_sign_slack(self):
        import numpy as np
        from scipy.sparse import csr_matrix
        z = np.array([0.])
        model = (csr_matrix((1, 1)), z, csr_matrix([[1.]]), np.array([-1.]), 0, z, z, 0.)
        row = dict(profile="standard", seconds=1, time_limit=2, status="stationary")
        def assess(multiplier, **kwargs):
            return joint.score(model, {"x": [0], "lambda": [multiplier]}, dict(row, **kwargs))
        self.assertTrue(assess(0)["strict"])
        self.assertTrue(assess(-1)["accepted"])
        self.assertFalse(assess(-1)["strict"])
        self.assertFalse(assess(1e-8)["strict"])
        self.assertFalse(assess(0, seconds=2)["strict"])
        self.assertFalse(assess(0, status="pass_limit")["strict"])

    def test_trace_cadence(self):
        row = dict(problem="test", status="stationary", completed_outer_updates=6, interval=3,
                   kkt_passes=100, seconds=1, penalty_updates=2, boosted_rows=1,
                   multiplier_fit_attempts=3, multiplier_fit_sweeps=7)
        header = b"update,passes,seconds,penalty_updates,boosted_rows,fit_attempts,fit_sweeps\n"
        blob = header + b"".join(f"{i},{i},0.1,0,0,0,0\n".encode() for i in (1, 2, 3, 4, 6))
        self.assertEqual(len(joint.trace_rows(blob, row)), 5)
        with self.assertRaises(ValueError):
            joint.trace_rows(blob, dict(row, completed_outer_updates=4))
        with self.assertRaises(ValueError):
            joint.trace_rows(blob, dict(row, kkt_passes=2))

    def test_repeats_and_interaction(self):
        row = dict(problem="test", profile="standard", paper_status="KKT", paper_seconds=1,
                   pass_cap=1000, external_objective=-1, completed_outer_updates=3,
                   status="stationary", strict=True, verified="KKT", seconds=1, point_sha256="x",
                   boosted_rows=0, equality_acceptance="none")
        rows = [dict(row, arm=arm, kkt_passes=n) for arm, n in
                zip(("reference", "fit", "growth", "joint"), (100, 90, 80, 50))]
        table, stats = joint_report.summarize(rows)
        self.assertEqual(table[0]["interaction_passes"], -20)
        self.assertEqual(stats["all"]["common"], 1)
        rows.append(dict(rows[-1], verified="F", strict=False, status="pass_limit"))
        table, stats = joint_report.summarize(rows)
        self.assertEqual(table[0]["comparison"], "lost")
        self.assertEqual(stats["all"]["common"], 0)
        self.assertNotIn("interaction_passes", table[0])

    def test_smoke_package(self):
        import tarfile
        import hashlib
        with tempfile.TemporaryDirectory() as folder:
            freeze(Path(folder), "joint-smoke")
            package = next(Path(folder).glob("*.tgz"))
            with tarfile.open(package) as archive:
                root = package.stem + "/"
                rows = archive.extractfile(root+"SHA256SUMS").read().decode().splitlines()
                for line in rows:
                    sha, name = line.split("  ")
                    self.assertEqual(hashlib.sha256(archive.extractfile(root+name).read()).hexdigest(), sha)
                panel = json.load(archive.extractfile(root+"panels.json"))
                self.assertEqual(panel["joint-smoke"], list(joint.schedule("joint-smoke")))


if __name__ == "__main__":
    unittest.main()
