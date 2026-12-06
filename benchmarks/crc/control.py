"""Plan one CRC allocation, verify its live charge, and release that same job once."""
import argparse
import csv
import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import uuid
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPEC = json.loads((HERE/"experiment.json").read_text())
RUN = ROOT/("crc-results-"+SPEC["version"])
JOB_NAME = "pdnqp-"+SPEC["version"]
# Older releases share their original receipt. A new campaign keeps a separate receipt.
LOCK = Path.home()/".local"/"state"/"pdnqp"/(SPEC.get("receipt_version", "cutest107-crc-v1")+".json")
D = Decimal


def checked(args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SBATCH_")}
    proc = subprocess.run(args, capture_output=True, text=True, env=env, timeout=90)
    if proc.returncode:
        raise RuntimeError(f"{shlex.join(map(str, args))}: {proc.stderr.strip() or proc.stdout.strip()}")
    return proc.stdout.strip()


def field_map(line):
    # scontrol leaves spaces in values such as WorkDir. A new key marks
    # the boundary, including for slash-qualified GRES names.
    fields = re.split(r"(?:^|\s+)([A-Za-z_][A-Za-z0-9_./:-]*)=", line)
    return {key: value.strip() for key, value in zip(fields[1::2], fields[2::2])}


def live_partition():
    data = field_map(checked(["scontrol", "-M", SPEC["cluster"], "-o", "show", "partition", SPEC["partition"]]))
    if data.get("PartitionName") != SPEC["partition"] or data.get("State") != "UP":
        raise ValueError("CRC partition unavailable")
    if data.get("OverSubscribe", "").startswith("EXCLUSIVE"):
        raise ValueError("one shared GPU was requested but this partition allocates entire nodes")
    hardware = checked(["sinfo", "-M", SPEC["cluster"], "-N", "-h", "-p", SPEC["partition"],
                        "-o", "%f|%G|%c|%m"])
    for line in hardware.splitlines():
        fields = line.strip().split("|")
        if (len(fields) == 4 and {"a100", "80g"} <= set(fields[0].lower().split(","))
                and "gpu:" in fields[1].lower() and int(fields[2]) >= SPEC["cpus"]
                and int(fields[3].rstrip("+")) >= 1024*SPEC["memory_gib"]):
            return data, line
    raise ValueError("sinfo did not identify a compatible 80 GB A100 node")


def weights_rate(weights, priority_flags):
    """Slurm expresses memory weights per MiB by default or per named unit."""
    parts = {}
    for token in weights.split(","):
        key, value = token.lower().split("=", 1)
        if key in parts:
            raise ValueError("duplicate billing weight")
        match = re.fullmatch(r"(\d+(?:\.\d*)?|\.\d+)([kmgt]?)", value)
        if not match:
            raise ValueError("unsupported TRES billing weight: "+token)
        amount, unit = D(match[1]), match[2]
        if key == "mem":
            units = {"": 1024, "k": 1024**2, "m": 1024, "g": 1, "t": D(1)/1024}
            amount *= SPEC["memory_gib"]*units[unit]
        elif unit:
            raise ValueError("unexpected non-memory billing unit: "+token)
        elif key == "cpu":
            amount *= SPEC["cpus"]
        elif key not in ("gres/gpu", "node") and amount:
            raise ValueError("unmodeled billable resource: "+token)
        parts[key] = amount
    if parts.get("gres/gpu", 0) <= 0:
        raise ValueError("missing positive GPU billing weight")
    flags = set(priority_flags.upper().split(","))
    if "MAX_TRES_GRES" in flags:
        rate = parts["gres/gpu"] + max((v for k,v in parts.items() if k != "gres/gpu"), default=0)
    elif "MAX_TRES" in flags:
        rate = max(parts.values())
    else:
        rate = sum(parts.values())
    return rate.to_integral_value(rounding=ROUND_CEILING)


def slurm_seconds(value):
    """Slurm's [days-]hours:minutes:seconds or minutes:seconds."""
    if value.upper() in ("UNLIMITED", "INFINITE", "PARTITION_LIMIT"):
        return math.inf
    days, dash, tail = value.partition("-")
    components = (tail if dash else days).split(":")
    if len(components) == 1:
        return int(components[0]) * (3600 if dash else 60) + (86400*int(days) if dash else 0)
    if len(components) == 2 and dash:
        components.append("0")
    seconds = 0
    for item in components:
        seconds = seconds*60 + int(item)
    return seconds+(86400*int(days) if dash else 0)


def quote(rate, grace_minutes, max_minutes):
    if not rate.is_finite() or rate <= 0:
        raise ValueError("invalid billing rate")
    if not 0 < SPEC["nominal_su"] <= SPEC["hard_su"] <= 500:
        raise ValueError("this experiment has an absolute budget of 500 SU")
    if SPEC.get("prior_usage_upper_su", 0) + SPEC["hard_su"] > SPEC.get("combined_hard_su", 500):
        raise ValueError("the new reservation and prior usage exceed the combined campaign budget")
    grace = max(SPEC["minimum_grace_minutes"], grace_minutes)
    minutes = min(D(SPEC["nominal_su"])*60/rate, D(SPEC["hard_su"])*60/rate-grace,
                  D(SPEC["max_wall_minutes"]), D(max_minutes))
    minutes = int(minutes.to_integral_value(rounding=ROUND_FLOOR))
    # Leave enough time for setup and one complete first pass at both tolerances.
    minimum = (SPEC["preflight_minutes"]+SPEC["pilot_minutes"]+SPEC["closeout_minutes"]
               + math.ceil(214*(SPEC["coverage_call_seconds"]+5)/60))
    if minutes < minimum:
        raise ValueError("live rate or wall limit cannot fund setup and the coverage pass")
    with (ROOT/"benchmarks/cutest107.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    paper_hours = sum(float(r[p+"_seconds"]) for r in rows for p in ("standard", "high"))/3600
    scenario = min(minutes/60, .5+2*paper_hours)
    # Round quoted ceilings up to a cent of an SU. Fractional minutes must
    # never make a live, exact Decimal cost appear higher than its own quote.
    def upper(value):
        return float(value.quantize(D("0.01"), rounding=ROUND_CEILING))
    return dict(rate=float(rate), wall_minutes=minutes, grace_minutes=grace,
                expected_su=round(float(rate)*scenario, 2), wall_su=upper(rate*minutes/60),
                maximum_su=upper(rate*(minutes+grace)/60))


def live_quote():
    part, node = live_partition()
    config = {}
    for line in checked(["scontrol", "-M", SPEC["cluster"], "show", "config"]).splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            config[key.strip()] = value.strip()
    overtime = part.get("OverTimeLimit", "NONE")
    if overtime.upper() in ("NONE", "N/A", "(NULL)"):
        overtime = config["OverTimeLimit"].split()[0]
    # Global OverTimeLimit is minutes. KillWait is seconds. Unbounded or
    # unrecognized settings cannot establish a hard exposure.
    if not overtime.isdecimal():
        raise ValueError("unbounded or unknown Slurm OverTimeLimit: "+overtime)
    kill_wait = int(config["KillWait"].split()[0])
    grace = int(overtime)+math.ceil(kill_wait/60)+1
    rate = weights_rate(part["TRESBillingWeights"], config.get("PriorityFlags", ""))
    limit = slurm_seconds(part["MaxTime"])
    max_minutes = SPEC["max_wall_minutes"] if not math.isfinite(limit) else int(limit//60)
    result = quote(rate, grace, max_minutes)
    result.update(weights=part["TRESBillingWeights"], compatible_node=node,
                  priority_flags=config.get("PriorityFlags", ""), partition_qos=part.get("QoS", "N/A"))
    return result


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value, exclusive=False):
    """Fsync the intent before contacting Slurm. Replace subsequent receipts atomically."""
    temp = path if exclusive else path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
    with temp.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    if not exclusive:
        os.replace(temp, path)
    if os.name == "posix":
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def stamp():
    path = HERE/"SHA256SUMS"
    hashes = dict(line.split("  ", 1)[::-1] for line in path.read_text().splitlines())
    # Lightweight login-node check. All model bytes are verified in the job.
    for name in ("experiment.json", "control.py", "job.sbatch", "campaign.py"):
        item = HERE/name
        if sha(item) != hashes[item.relative_to(ROOT).as_posix()]:
            raise ValueError("staged workflow changed: "+name)
    return sha(path)


def tools_config(account):
    if not account or not re.fullmatch(r"[A-Za-z0-9_.-]+", account):
        raise ValueError("supply your allocation with --account or SLURM_ACCOUNT")
    user = getpass.getuser()
    assoc = checked(["sacctmgr", "-nP", "show", "assoc", "where", "user="+user, "account="+account,
                     "cluster="+SPEC["cluster"], "format=Cluster,Account,User"])
    if not any(line.rstrip("|").split("|") == [SPEC["cluster"], account, user] for line in assoc.splitlines()):
        raise ValueError("no matching GPU account association")
    paths = {}
    for command in ("cmake", "ctest", "nvcc", "c++"):
        path = shutil.which(command)
        if not path:
            raise ValueError("load the module providing "+command)
        paths[command] = path
    if sys.version_info < (3, 11):
        raise ValueError("select Python 3.11 or newer")
    imports = checked([sys.executable, "-c",
                       "import numpy,scipy; print(numpy.__version__, scipy.__version__)"])
    nvcc = checked([paths["nvcc"], "--version"])
    cmake = checked([paths["cmake"], "--version"]).splitlines()[0]
    if int(re.search(r"release (\d+)", nvcc)[1]) < 12 or tuple(map(int, cmake.split()[-1].split(".")[:2])) < (3,22):
        raise ValueError("CUDA Toolkit 12+ and CMake 3.22+ are required")
    return dict(account=account, python=sys.executable, modules=os.environ.get("LOADEDMODULES", "").split(":")
                if os.environ.get("LOADEDMODULES") else [], tools=paths, numpy_scipy=imports,
                nvcc=nvcc, cmake=cmake, root=str(ROOT), manifest=stamp())


def batch_args(plan):
    minutes = plan["budget"]["wall_minutes"]
    hours, mins = divmod(minutes, 60)
    qos = ["--qos="+SPEC["qos"]] if "qos" in SPEC else []
    return ["sbatch", "--clusters="+SPEC["cluster"], "--partition="+SPEC["partition"], *qos,
            "--constraint="+SPEC["constraint"], "--account="+plan["account"], "--job-name="+JOB_NAME,
            "--nodes=1", "--ntasks=1", "--cpus-per-task="+str(SPEC["cpus"]), "--mem="+str(SPEC["memory_gib"])+"G",
            "--gres=gpu:1", "--no-requeue", f"--time={hours//24}-{hours%24:02}:{mins:02}:00",
            "--chdir="+str(ROOT), "--comment="+plan["token"], "--output="+str(ROOT/"crc-%j.out"),
            str(HERE/"job.sbatch"), str(RUN), plan["python"], *plan["modules"]]


def qos_factor(name):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError("unknown effective QoS")
    data = checked(["sacctmgr", "-nP", "show", "qos", "where", "name="+name, "format=Name,UsageFactor"])
    hits = [line.rstrip("|").split("|") for line in data.splitlines()]
    factors = [D(value) for qos,value in hits if qos == name]
    if len(factors) != 1 or not factors[0].is_finite() or factors[0] < 0:
        raise ValueError("could not establish QoS usage factor")
    return max(D(1), factors[0])


def verify_job(plan, job, *, running=False):
    expected = {"JobId":str(plan["job_id"]), "JobName":JOB_NAME, "Partition":SPEC["partition"],
                "Account":plan["account"], "Requeue":"0", "Comment":plan["token"],
                "WorkDir":str(ROOT), "JobState":"RUNNING" if running else "PENDING"}
    if "qos" in SPEC:
        expected["QOS"] = SPEC["qos"]
    for key, value in expected.items():
        if job.get(key) != value:
            raise ValueError(f"job {key}={job.get(key)!r}; expected {value!r}")
    if not running and (job.get("Priority") != "0" or job.get("Reason") != "JobHeldUser"):
        raise ValueError("job is not held by its owner")
    if "ArrayJobId" in job or job["NumNodes"] not in ("1", "1-1"):
        raise ValueError("expected a single, non-array allocation")
    tres = field_map(job["AllocTRES" if running else "ReqTRES"].replace(",", " "))
    if int(tres.get("gres/gpu", 0)) != 1 or int(tres["node"]) != 1:
        raise ValueError("unexpected GPU allocation")
    current = live_quote() if not running else plan["budget"]
    factor = qos_factor(job["QOS"])
    if current["partition_qos"].upper() not in ("N/A", "NONE", "(NULL)"):
        factor *= qos_factor(current["partition_qos"])
    billing = D(tres["billing"])
    if not billing.is_finite() or billing <= 0:
        raise ValueError("invalid scheduler billing TRES")
    rate = max(D(str(current["rate"])), billing)*factor
    seconds = slurm_seconds(job["TimeLimit"])
    grace = max(current["grace_minutes"], plan["budget"]["grace_minutes"])
    quoted_ceiling = min(D(SPEC["hard_su"]), D(str(plan["budget"]["maximum_su"])))
    if (seconds != plan["budget"]["wall_minutes"]*60 or rate > D(str(plan["budget"]["rate"])) or
            rate*(seconds+grace*60)/3600 > quoted_ceiling):
        raise ValueError("effective Slurm request exceeds the quoted reservation")
    return dict(rate=float(rate), qos=job["QOS"], qos_factor_bound=float(factor),
                tres=tres, grace_minutes=grace)


def job_info(job_id):
    return field_map(checked(["scontrol", "-M", SPEC["cluster"], "-o", "show", "job", str(job_id)]))


def accounting(plan):
    job_id = str(plan["job_id"])
    data = checked(["sacct", "-M", SPEC["cluster"], "-X", "-n", "-P", "-j", job_id,
                    "--format=JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES%200"])
    for line in data.splitlines():
        job, state, code, elapsed, resources = line.split("|")[:5]
        if job != job_id:
            continue
        tres = field_map(resources.replace(",", " "))
        result = dict(job_id=job, state=state, exit_code=code, elapsed_seconds=int(elapsed), allocation=tres)
        if "billing" in tres:
            base = D(tres["billing"])*int(elapsed)/3600
            result["billing_tres_su"] = float(base)
            if "verified" in plan:
                result["su_with_verified_factor_bound"] = float(base*D(str(plan["verified"]["qos_factor_bound"])))
        return result
    return dict(job_id=job_id, status="no accounting record available yet")


def release(plan, job_id=None):
    stored = plan.get("job_id")
    if stored and job_id and str(stored) != job_id:
        raise ValueError("supplied job ID differs from the durable receipt")
    target = str(stored or job_id or "")
    if not target.isdecimal() or plan["root"] != str(ROOT) or plan["manifest"] != stamp():
        raise ValueError("release requires the original bundle and its exact held job ID")
    if plan.get("state") == "released":
        raise ValueError("this experiment was already released")
    plan["job_id"] = target
    plan["verified"] = verify_job(plan, job_info(target))
    plan["state"] = "verified-held"
    save(LOCK, plan)
    save(RUN/"allocation.json", plan)
    checked(["scontrol", "-M", SPEC["cluster"], "release", target])
    plan["state"] = "released"
    save(LOCK, plan)
    print(f"Released GPU job {target}; log {ROOT}/crc-{target}.out")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "check", "submit", "release", "status"))
    parser.add_argument("--account", default=os.environ.get("SLURM_ACCOUNT"))
    parser.add_argument("--job-id", help="reconcile an existing held job after a lost sbatch response")
    a = parser.parse_args()
    if a.action == "plan":
        print(json.dumps(dict(experiment=SPEC, budget=quote(D(SPEC["published_rate"]), 0,
                                                               SPEC["max_wall_minutes"])), indent=2))
        return
    if a.action in ("status", "release"):
        plan = json.loads(LOCK.read_text())
        if a.action == "release":
            release(plan, a.job_id)
        else:
            print(json.dumps(plan, indent=2))
            if plan.get("job_id"):
                print(json.dumps(accounting(plan), indent=2))
        return
    plan = tools_config(a.account)
    plan.update(budget=live_quote(), token="pdnqp-"+uuid.uuid4().hex, state="submission-intent")
    command = batch_args(plan)
    print(json.dumps(plan, indent=2), flush=True)
    print(shlex.join(command[:1]+["--hold", "--parsable"]+command[1:]), flush=True)
    checked(command[:1]+["--test-only"]+command[1:])
    if a.action == "check":
        return
    if RUN.exists():
        raise ValueError("the experiment already has an output directory")
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    save(LOCK, plan, exclusive=True)
    RUN.mkdir()
    response = checked(command[:1]+["--hold", "--parsable"]+command[1:])
    fields = response.split(";")
    if not fields[0].isdecimal() or len(fields)>2 or (len(fields)==2 and fields[1]!=SPEC["cluster"]):
        raise ValueError("ambiguous sbatch result; reconcile the saved intent before proceeding: "+response)
    plan.update(job_id=fields[0], state="held")
    save(LOCK, plan)
    release(plan)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, ArithmeticError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
