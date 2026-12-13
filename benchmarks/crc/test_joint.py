"""Run from the project root with unittest discovery. No Slurm access."""
import json
from pathlib import Path
import tempfile
import unittest

import joint
import audit_target
import joint_report
from package_row_shift_gpu import freeze


class JointTests(unittest.TestCase):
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
