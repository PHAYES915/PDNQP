"""Local checks for resolver ownership, experiment replay and comparison failures."""
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import audit_target
import check_consolidation as check
import joint
from solver_policy import AUTO_CONFIG


@unittest.skipUnless(os.environ.get("PDNQP_TEST_SOLVER"), "set PDNQP_TEST_SOLVER for CLI integration")
class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.exe = Path(os.environ["PDNQP_TEST_SOLVER"]).resolve()
        self.data = joint.ROOT / "benchmark-data"
        self.example = joint.ROOT / "examples/HS44.qp"

    def export(self, path, *opts):
        return subprocess.check_output([self.exe, path, "--effective-settings", *opts], text=True)

    def reject(self, message, *args):
        run = subprocess.run([self.exe, *args], capture_output=True, text=True)
        self.assertEqual(run.returncode, 2, run.stdout[:200])
        self.assertIn(message, run.stderr)
        self.assertEqual(run.stdout, "")

    def test_default_valued_assignments(self):
        self.reject("fused_trial", self.example, "--set", "fused_trial=2")
        self.reject("reduced_face", self.example, "--set", "reduced_face=-1")
        self.assertIn("reduced_face=1\n", self.export(self.example, "--config", AUTO_CONFIG,
                                                    "--set", "reduced_face=1"))
        cases = {"scaling": ["sigma_init=20", "check_interval=96", "scale_initial_penalty_by_rows=0",
                             "eliminate_fixed_variables=0", "curvature_objective_scaling=0"],
                 "penalty": ["uniform_penalty_growth=0", "penalty_growth=1.1", "penalty_stall_window=16"],
                 "inner": ["stop_check_interval=0", "step_recovery=0"],
                 "convergence": ["original_complementarity=0"],
                 "polish": ["equality_dual_projection_sweeps=0", "multiplier_fit_sweeps=0"]}
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "opts.cfg"
            for policy, values in cases.items():
                for assignment in values:
                    key = assignment.split("=")[0]
                    selector = policy + "_policy=auto"
                    cfg.write_text(assignment + " # explicit default\n")
                    # The same rejection holds on either side of the fixed-variable gate.
                    self.reject(key, self.example, "--config", cfg, "--set", selector, "--effective-settings")
                    self.reject(key, self.data / "A0NSDSDS.qp", "--set", selector, "--set", assignment)
            self.export(self.example, "--set", "sigma_init=20", "--set", "scaling_policy=auto",
                        "--set", "scaling_policy=manual")
            self.reject("stop_check_interval", self.example, "--set", "scaling_policy=auto",
                        "--set", "stop_check_interval=25")

    def test_pinned_replay(self):
        with tempfile.TemporaryDirectory() as d:
            model, cfg = Path(d) / "test.qp", Path(d) / "resolved.cfg"
            base = self.example.read_bytes()
            for tail in (55, 56, 63, 0, 1):
                data = base + b" " * ((tail - len(base)) % 64)
                model.write_bytes(data)
                output = self.export(model, "--config", AUTO_CONFIG, "--set", "abs_tol=1e-6")
                self.assertIn("sha256=" + hashlib.sha256(data).hexdigest(), output.splitlines()[0])
                cfg.write_text(output, encoding="ascii")
                self.assertEqual(self.export(model, "--config", cfg), output)
            self.reject("SHA-256", self.data / "MPC3.qp", "--config", cfg)
            for key in ("abs_tol", "rel_tol"):
                self.reject("tolerances", model, "--config", cfg, "--set", key + "=1e-5")
            model.write_bytes(data + b" ")
            self.reject("SHA-256", model, "--config", cfg, "--effective-settings")

    def test_new_trials_and_frozen_reference_agree(self):
        # Test new production input without consulting the historical policy,
        # then compare it to the independent reference.
        table = list(audit_target.schedule()) + list(joint.schedule("review-inner"))
        table += list(joint.schedule("review-high"))
        table = [t for t in table if t["phase"] == "trace" and t["arm"] not in ("previous", "infrastructure")]
        snapshots = joint.candidate_expansions(self.exe, self.data, table)
        for name in sorted({t["problem"] for t in table}):
            path, _, model = joint.model_for(self.data, name)
            for trial in (t for t in table if t["problem"] == name):
                with patch.object(audit_target, "settings", side_effect=AssertionError("used frozen rules")):
                    cfg, values = joint.settings(model, trial, snapshots)
                self.assertIsNone(cfg)
                self.assertEqual(len(values), 92)
                oldcfg, oldflags = joint.settings(model, trial)
                tol = joint.PROFILES[trial["profile"]][0]
                oldflags += [f"abs_tol={tol}", f"rel_tol={tol}", "kkt_pass_limit=" + str(trial["pass_cap"]),
                             "time_limit=" + str(trial["time_limit"])]
                before = check.command(self.exe, path, "cpu", oldcfg, oldflags)
                after = check.command(self.exe, path, "cpu", cfg, values)
                self.assertEqual(self.export(path, *before[2:]), self.export(path, *after[2:]), trial)


class ComparisonTests(unittest.TestCase):
    def test_timeout_preserves_csv_and_other_trials(self):
        def compare(args, trial, model, row):
            if trial["profile"] == "standard":
                raise TimeoutError("first trial reached wall limit")
            row["outcome"] = "match"

        with tempfile.TemporaryDirectory() as d:
            output = Path(d) / "pairs.csv"
            binaries = [Path(d) / name for name in ("base", "new")]
            for binary in binaries:
                binary.write_bytes(binary.name.encode())
            argv = ["check", *map(str, binaries), str(output), "--suite", "screen"]
            with patch("sys.argv", argv), patch.object(check, "defaults", return_value={}), \
                    patch.object(joint, "manifest", return_value=["HS44"]), patch.object(joint, "model_for"), \
                    patch.object(check, "compare", side_effect=compare), self.assertRaises(SystemExit) as status:
                check.main()
            self.assertEqual(status.exception.code, 1)
            with output.open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([r["outcome"] for r in rows], ["timeout", "match"])
            for row in rows:
                self.assertEqual(row["baseline_sha256"], hashlib.sha256(b"base").hexdigest())
                self.assertEqual(row["candidate_sha256"], hashlib.sha256(b"new").hexdigest())
