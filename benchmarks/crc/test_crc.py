"""Zero-SU regression tests. Uses a mock scheduler and deterministic campaign events."""
import contextlib
import gzip
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import campaign as c
import control as ctl
from run_cutest import attempts
from models import load_model
from work_budget import probe


class Billing(unittest.TestCase):
    def test_campaign_uses_its_versioned_receipt(self):
        self.assertEqual(ctl.LOCK.name, ctl.SPEC["version"]+".json")
        self.assertEqual(ctl.JOB_NAME, "pdnqp-"+ctl.SPEC["version"])

    def test_published_and_changed_weights(self):
        self.assertEqual(ctl.weights_rate("CPU=0,Mem=0.0G,GRES/gpu=8.0", "MAX_TRES"), 8)
        self.assertEqual(ctl.weights_rate("CPU=1,Mem=1G,GRES/gpu=8", "MAX_TRES"), 16)
        self.assertEqual(ctl.weights_rate("CPU=1,Mem=0,GRES/gpu=8", "MAX_TRES_GRES"), 12)
        self.assertEqual(ctl.weights_rate("CPU=1,Mem=0,GRES/gpu=8", ""), 12)
        with self.assertRaises(ValueError):
            ctl.weights_rate("CPU=0,GRES/gpu=8,license/service=2", "MAX_TRES")
        rate = ctl.D(8)
        budget = ctl.quote(rate, 1, 4320)
        self.assertEqual((budget["wall_minutes"],budget["wall_su"],budget["maximum_su"]), (2760,368,368.27))
        for rate in [4,8,9,12,16,24,32]:
            b = ctl.quote(ctl.D(rate), 180, 4320)
            self.assertLessEqual(b["maximum_su"]+ctl.SPEC["prior_usage_upper_su"], 450)
            self.assertLessEqual(b["wall_su"], 368)
        with self.assertRaises(ValueError):
            ctl.quote(ctl.D(512), 120, 4320)

    def test_scheduler_units(self):
        self.assertEqual(ctl.slurm_seconds("2-12:00:00"), 60*3600)
        self.assertEqual(ctl.slurm_seconds("12:34"), 12*60+34)
        self.assertEqual(ctl.field_map("WorkDir=/a path JobId=12"), {"WorkDir":"/a path","JobId":"12"})
        part={"PartitionName":"a100_nvlink","State":"UP","MaxTime":"3-00:00:00",
              "TRESBillingWeights":"CPU=0,Mem=0G,GRES/gpu=8","OverTimeLimit":"NONE"}
        with patch.object(ctl,"live_partition",return_value=(part,"a100,80g|gpu:8|128|1000000")):
            with patch.object(ctl,"checked",return_value="PriorityFlags = MAX_TRES\nOverTimeLimit = 0 min\nKillWait = 30 sec"):
                self.assertEqual(ctl.live_quote()["maximum_su"],368.27)
            with patch.object(ctl,"checked",return_value="PriorityFlags = MAX_TRES\nOverTimeLimit = UNLIMITED\nKillWait = 30 sec"):
                with self.assertRaises(ValueError):
                    ctl.live_quote()

    def test_hold_release_dedup_and_ambiguous_submission(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            lock=root/"state"/"receipt.json"
            run=root/"result"
            plan={"account":"test","python":sys.executable,"modules":["cuda/test"],"root":str(ctl.ROOT),
                  "manifest":"fixed"}
            budget=dict(ctl.quote(ctl.D(8),1,4320),partition_qos="N/A")
            calls=[]
            fake_job={}
            def scheduler(args):
                calls.append(list(args))
                if args[0]=="sbatch" and "--hold" in args:
                    token=next(x.split("=",1)[1] for x in args if x.startswith("--comment="))
                    fake_job.update(JobId="42", JobName=ctl.JOB_NAME, Partition="a100_nvlink",
                                    Account="test", Requeue="0", Comment=token, WorkDir=str(ctl.ROOT),
                                    JobState="PENDING", Priority="0", Reason="JobHeldUser", NumNodes="1-1",
                                    ReqTRES="cpu=4,mem=16G,node=1,billing=8,gres/gpu=1", QOS=ctl.SPEC["qos"],
                                    TimeLimit="1-22:00:00")
                    return "42;gpu"
                return ""
            with (patch.object(ctl,"RUN",run),patch.object(ctl,"LOCK",lock),
                  patch.object(ctl,"tools_config",side_effect=lambda _:plan.copy()),
                  patch.object(ctl,"live_quote",return_value=budget),patch.object(ctl,"stamp",return_value="fixed"),
                  patch.object(ctl,"qos_factor",return_value=ctl.D(1)),patch.object(ctl,"checked",side_effect=scheduler),
                  patch.object(ctl,"job_info",side_effect=lambda _:fake_job.copy()),contextlib.redirect_stdout(io.StringIO())):
                with patch.object(sys,"argv",["control","check","--account","test"]):
                    ctl.main()
                self.assertFalse(lock.exists())
                self.assertTrue(all("--test-only" in cmd for cmd in calls))
                with patch.object(sys,"argv",["control","submit","--account","test"]):
                    ctl.main()
                    with self.assertRaises(ValueError):
                        ctl.main()
                self.assertEqual(sum("--hold" in cmd for cmd in calls),1)
                self.assertEqual(sum("release" in cmd for cmd in calls),1)
                saved=json.loads(lock.read_text())
                self.assertEqual(saved["state"],"released")
                with self.assertRaises(ValueError):
                    ctl.release(saved)
                with patch.object(ctl,"live_quote",return_value=dict(budget,grace_minutes=150)):
                    with self.assertRaises(ValueError):
                        ctl.verify_job(saved,fake_job)
                with patch.object(ctl,"qos_factor",return_value=ctl.D(2)):
                    with self.assertRaises(ValueError):
                        ctl.verify_job(saved,fake_job)
                running=dict(fake_job,JobState="RUNNING",AllocTRES=fake_job["ReqTRES"])
                self.assertEqual(ctl.verify_job(saved,running,running=True)["rate"],8)
                with self.assertRaises(ValueError):
                    ctl.verify_job(saved,dict(running,Requeue="1"),running=True)
                fake_job["ReqTRES"]="node=1,billing=32,gres/gpu=1"
                with self.assertRaises(ValueError):
                    ctl.verify_job(saved,fake_job)
                # A second staging directory is still covered by the same per-user lock.
                with (patch.object(ctl,"RUN",root/"different"),patch.object(sys,"argv",["control","submit"])):
                    with self.assertRaises(FileExistsError):
                        ctl.main()
                self.assertEqual(sum("--hold" in cmd for cmd in calls),1)
            # A lost sbatch reply retains its reservation and never retries sbatch.
            lost=root/"lost.json"
            def lost_reply(cmd):
                if "--hold" in cmd:
                    raise RuntimeError("lost reply")
                return ""
            with (patch.object(ctl,"RUN",root/"lost-run"),patch.object(ctl,"LOCK",lost),
                  patch.object(ctl,"tools_config",return_value=plan.copy()),patch.object(ctl,"live_quote",return_value=budget),
                  patch.object(ctl,"checked",side_effect=lost_reply),contextlib.redirect_stdout(io.StringIO()),
                  patch.object(sys,"argv",["control","submit"])):
                with self.assertRaises(RuntimeError):
                    ctl.main()
                self.assertEqual(json.loads(lost.read_text())["state"],"submission-intent")


def event(cell, stage, status="stationary", outcome="KKT", seconds=3):
    return dict(problem=cell.name,profile=cell.profile,attempt=cell.step+1,stage=stage,status=status,
                outcome=outcome,seconds=seconds)


class Scoring(unittest.TestCase):
    def test_passing_cutoff_point_is_not_a_solution(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "optimum.qp"
            path.write_text("PDNQP1 1 0 0 1 0\n0\n0\n-1\n1\n0 0 1\n")
            model, point = load_model(path), Path(tmp) / "point.json"
            args = c.SimpleNamespace(solver=Path("solver"), time_limit=60, backend="cpu", config=None)
            native = dict(status="pass_limit", seconds=0.01, outer_calls=1, inner_iterations=0,
                          rejected_steps=0, kkt_passes=1, gamma=1, primal_scale=1, dual_scale=1)

            def cutoff(*args, **kwargs):
                point.write_text(json.dumps(dict(x=[0], **{"lambda": []}, certificate=[])))
                return subprocess.CompletedProcess(args, 0, json.dumps(native), "")

            with patch("subprocess.run", side_effect=cutoff):
                result = next(attempts(args, path, "standard", model, point, stop_step=1))
                self.assertEqual((result["primal"], result["stationarity"], result["outcome"]), (0, 0, "F"))
                result = probe(args.solver, path, model, point, "cpu", 1e-4, 1, 60, None, [])
                self.assertTrue(result["checked_point"])
                self.assertEqual(result["outcome"], "F")

    def test_censor_retry_external_rejection_and_real_timeout(self):
        cell=c.Cell("HS44","standard")
        cell.apply(event(cell,"coverage","campaign_cutoff","F",None))
        self.assertEqual((cell.state,cell.step),("CENSORED",0))
        for step in range(7):
            cell.apply(event(cell,"full",outcome="F"))
            self.assertEqual(cell.step,step+1)
        cell.apply(event(cell,"full",outcome="F"))
        self.assertEqual(cell.state,"F")
        for status,expected in [("time_limit","F"),("CUDA initialization failed","ERROR")]:
            cell=c.Cell("HS44","standard")
            cell.apply(event(cell,"full",status,"F",3600 if status=="time_limit" else None))
            self.assertEqual(cell.state,expected)

    def test_schedule_and_report(self):
        rows=c.manifest()
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)
            calls=[]
            def scripted(exe,cell,stage,deadline,scratch,log):
                calls.append((cell.name,cell.profile,stage,cell.step))
                ref=rows[cell.name][cell.profile+"_status"]
                native={"KKT":"stationary","F":"time_limit","PI":"primal_infeasible","DI":"dual_infeasible"}
                if stage=="coverage" and cell.name=="HS44":
                    r=event(cell,stage,"campaign_cutoff","F",None)
                elif stage=="full" and cell.name=="HS44" and cell.step==0:
                    r=event(cell,stage,outcome="F")
                else:
                    r=event(cell,stage,native[ref],ref,float(rows[cell.name][cell.profile+"_seconds"]))
                c.record(log,r)
                return r
            with patch.object(c,"single",side_effect=scripted),contextlib.redirect_stdout(io.StringIO()):
                c.campaign(run,rows,None,run,time.monotonic()+10000,time.monotonic()+20)
            for profile in c.PROFILES:
                self.assertEqual([s for n,p,s,k in calls if n=="HS44" and p==profile and s!="pilot"],
                                 ["coverage","full","full"])
            self.assertEqual(sum(stage=="coverage" for _,_,stage,_ in calls),214)
            self.assertEqual(sum(stage=="pilot" for _,_,stage,_ in calls),6)
            summary=c.report(run,rows)
            for p in c.PROFILES:
                v=summary["profiles"][p]
                self.assertEqual(v["scored"],107)
                self.assertEqual(v["successes"],c.PROFILES[p][1])
                expected=10*math.expm1(sum(math.log1p(float(r[p+"_seconds"])/10) for r in rows.values())/107)
                self.assertAlmostEqual(v["sgm10_seconds"],expected)
            with (run/"attempts.jsonl").open("ab") as f: f.write(b'{"incomplete"')
            self.assertEqual(summary,c.report(run,rows))

    def test_partial_summary_has_no_full_profile_score(self):
        rows=c.manifest()
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)
            with (run/"attempts.jsonl").open("w") as log:
                c.record(log,event(c.Cell("HS44","standard"),"pilot"))
                c.record(log,event(c.Cell("HS44","standard"),"coverage","campaign_cutoff","F",None))
            v=c.report(run,rows)["profiles"]["standard"]
            self.assertEqual(v["counts"],{"CENSORED":1,"UNATTEMPTED":106})
            self.assertIsNone(v["sgm10_seconds"])
            self.assertIsNone(v["meets_paper_success_count"])

    def test_campaign_watchdog_preserves_nominal_limit(self):
        path=ctl.ROOT/"benchmark-data/HS44.qp"
        args=c.SimpleNamespace(solver=Path("solver"),time_limit=3600,backend="cuda",config=None)
        with patch("run_cutest.subprocess.run",side_effect=subprocess.TimeoutExpired("solver",1)) as invoke:
            r=next(attempts(args,path,"high",None,Path("unused"),start_step=3,stop_step=4,wall_timeout=1))
        self.assertIn("time_limit=3600",invoke.call_args.args[0])
        self.assertEqual(r["internal_tol"],1e-6/8)
        self.assertEqual(r["status"],"campaign_cutoff")

    def test_production_settings_reach_the_solver(self):
        def observe(profile, problem, config, expected):
            def check(args, path, calibration_profile, model, point, **kwargs):
                self.assertEqual(calibration_profile, profile)
                self.assertEqual(args.config.name if args.config else None, config)
                self.assertEqual(set(kwargs["solver_options"][2::2]), expected)
                self.assertEqual(kwargs["solver_options"][0], "--warm-context")
                self.assertEqual((kwargs["start_step"], kwargs["stop_step"]), (1, 2))
                yield event(c.Cell(problem,profile,step=1),"full","time_limit","F",3600)
            with (patch.object(c,"attempts",side_effect=check), tempfile.TemporaryDirectory() as tmp,
                  (Path(tmp)/"attempts.jsonl").open("x") as log, contextlib.redirect_stdout(io.StringIO())):
                c.single(Path("solver"), c.Cell(problem,profile,step=1),"full",time.monotonic()+10,
                         Path(tmp), log)

        common = {"short_row_spmv=1", "center_tolerance_floor=1", "original_coordinate_stop=1",
                  "certified_proximal_shift=0"}
        observe("high", "A2ENDNDL", "fixed-equalities.cfg",
                common | {"check_interval=24", "sigma_init=180", "equality_dual_polish_steps=30"})
        observe("standard", "A2ENDNDL", "fixed-equalities.cfg", common | {"check_interval=24"})
        observe("standard", "HS44", None, common)

    @unittest.skipUnless(os.environ.get("PDNQP_TEST_SOLVER"),"set PDNQP_TEST_SOLVER for native CPU integration")
    def test_real_solver_and_independent_checker(self):
        exe=Path(os.environ["PDNQP_TEST_SOLVER"])
        def use_local_cpu(args,*rest,**options):
            args.backend="cpu"
            options["solver_options"] = [arg for arg in options["solver_options"] if arg != "--warm-context"]
            return attempts(args,*rest,**options)
        with tempfile.TemporaryDirectory() as tmp, patch.object(c,"attempts",side_effect=use_local_cpu):
            folder=Path(tmp)
            with (folder/"attempts.jsonl").open("x") as log:
                for profile in c.PROFILES:
                    for name,outcome in [("HS44","KKT"),("LINCONT","PI"),("NASH","PI"),("STATIC3","DI")]:
                        r=c.single(exe,c.Cell(name,profile),"coverage",time.monotonic()+15,folder,log)
                        self.assertEqual(r["outcome"],outcome)
                        point=folder/r["point_file"]
                        self.assertEqual(ctl.sha(point),r["point_sha256"])
                        with gzip.open(point,"rt") as data:
                            self.assertTrue(json.load(data)["x"])
            self.assertEqual(c.verify_results(folder)["independently_verified"], {"standard": 4, "high": 4})


if __name__=="__main__":
    unittest.main(verbosity=2)
