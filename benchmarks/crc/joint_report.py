"""Summarize a verified joint panel. Reads only its local records and traces."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import median, geometric_mean

ORDER = ("reference", "fit", "growth", "joint", "clear", "growth_clear", "legacy")
METRICS = ("kkt_passes", "completed_outer_updates", "seconds")
LABELS = ("passes", "updates", "seconds")


def read_panel(folder):
    done = json.loads((folder/"finished.json").read_text())
    for name, field in (("trials.jsonl", "log_sha256"), ("provenance.json", "provenance_sha256")):
        if hashlib.sha256((folder/name).read_bytes()).hexdigest() != done[field]:
            raise ValueError("Modified records in " + str(folder))
    meta = json.loads((folder/"provenance.json").read_text())
    records = list(map(json.loads, (folder/"trials.jsonl").read_text().splitlines()))
    if len(records) != done["trials"]:
        raise ValueError("Incomplete run")
    for r in records:
        r["samples"] = []
        if not r["interval"]:
            continue
        blob = (folder / ("trace-%03d.csv.gz" % r["index"])).read_bytes()
        if hashlib.sha256(blob).hexdigest() != r["trace_sha256"]:
            raise ValueError("Modified trace")
        reader = csv.DictReader(io.StringIO(gzip.decompress(blob).decode()))
        for row in reader:
            r["samples"].append({k: float(v) if math.isfinite(float(v)) else None for k, v in row.items()})
    return meta, records


def summarize(records):
    groups = defaultdict(lambda: defaultdict(list))
    for r in records:
        groups[r["problem"], r["profile"]][r["arm"]].append(r)
    table = []
    for (name, profile), arms in groups.items():
        sample = next(iter(arms.values()))[0]
        item = dict(problem=name, profile=profile, paper_status=sample["paper_status"],
                    paper_seconds=sample["paper_seconds"], pass_cap=sample["pass_cap"])
        for arm in ORDER:
            if arm not in arms:
                continue
            rows = arms[arm]
            success = all(r["strict"] and r["verified"] == rows[0]["verified"] for r in rows)
            item[arm] = rows[0]["verified"] if success else "F"
            for metric, label in zip(METRICS, LABELS):
                item[arm+"_"+label] = median(r[metric] for r in rows)
            item[arm+"_objective"] = median(r["external_objective"] for r in rows) if success and item[arm] == "KKT" else None
            item[arm+"_fit_accepts"] = sum(r["equality_acceptance"] == "multiplier_fit" for r in rows)
            item[arm+"_boosts"] = median(r["boosted_rows"] for r in rows)
            item[arm+"_consistent"] = len({(r["verified"], r["point_sha256"], r["kkt_passes"]) for r in rows}) == 1
        if "reference" in arms:
            ref, joint = item["reference"], item["joint"]
            item["comparison"] = ("both cut off or failed" if ref == joint == "F" else
                                  "gained" if ref == "F" else "lost" if joint == "F" else
                                  "common" if ref == joint else "classification differs")
            if item["comparison"] == "common":
                if item["joint_passes"]:
                    item["pass_ratio"] = item["reference_passes"] / item["joint_passes"]
                if ref == "KKT":
                    delta = item["joint_objective"] - item["reference_objective"]
                    item["objective_delta"] = delta
                    item["scaled_objective_delta"] = delta / max(1, abs(item["reference_objective"]))
                if all(item.get(a) == ref for a in ORDER[:4]):
                    item["interaction_passes"] = (item["joint_passes"] - item["growth_passes"]
                                                  - item["fit_passes"] + item["reference_passes"])
        table.append(item)
    reports = {}
    for profile in ("all", "standard", "high"):
        cases = [r for r in table if profile == "all" or profile == r["profile"]]
        if not cases:
            continue
        summary = {"pairs": len(cases)}
        common = [r for r in cases if r.get("comparison") == "common"]
        summary["common"] = len(common)
        for a in ORDER:
            selected = [r for r in cases if a in r]
            if not selected:
                continue
            summary[a] = dict(total=len(selected), verified=sum(r[a] != "F" for r in selected),
                              disagreements=[r["problem"] for r in selected if r[a] != "F" and
                                             r["paper_status"] != "F" and r[a] != r["paper_status"]])
            if common and a in ("reference", "joint"):
                summary[a]["common_totals"] = {k: sum(r[a+"_"+k] for r in common) for k in LABELS}
        if common:
            total = sum(r["reference_passes"] for r in common)
            if total:
                summary["pass_reduction"] = 1 - sum(r["joint_passes"] for r in common) / total
            if all(r["reference_seconds"] > 0 and r["joint_seconds"] > 0 for r in common):
                summary["common_geomean_time_ratio"] = geometric_mean(
                    r["reference_seconds"] / r["joint_seconds"] for r in common)
        reports[profile] = summary
    return table, reports


def write_csv(path, records):
    fields = dict.fromkeys(k for r in records for k in r)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def export(folder, target):
    meta, records = read_panel(folder)
    table, summary = summarize(records)
    target.mkdir(parents=True, exist_ok=False)
    write_csv(target/"comparisons.csv", table)
    (target/"summary.json").write_text(json.dumps(dict(provenance=meta, results=summary), indent=2))
    samples = [dict(problem=r["problem"], profile=r["profile"], arm=r["arm"], repeat=r["repeat"], **s)
               for r in records for s in r["samples"]]
    if samples:
        write_csv(target/"samples.csv", samples)
    template = Path(__file__).with_name("joint_report.html").read_text(encoding="utf-8")
    data = json.dumps(dict(meta=meta, records=records, summary=summary["all"]), allow_nan=False,
                      separators=(",", ":")).replace("<", "\\u003c")
    (target/"report.html").write_text(template.replace("/*PAYLOAD*/null", data), encoding="utf-8")
    print(meta["panel"], summary["all"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    export(args.panel, args.target)
