"""Diagnose every failed episode in a results folder and write a sheet for a person to check the diagnoses.

  python scripts/diagnose_report.py results [--suite benchmarks/core.jsonl --variants v1]

Writes <dir>/diagnoses.json (one diagnosis per failed episode) and <dir>/diagnosis_review.csv: a sample of up
to 4 failures per cause, with an empty human_cause column. Diagnosis accuracy on real runs is reported only
from that column once a person fills it in; the planted-fault tests check the rules, not real accuracy."""
import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agenteval.adversarial import make_variants  # noqa: E402
from agenteval.diagnose import diagnose, twins  # noqa: E402
from agenteval.runner import load_tasks  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--suite", default="benchmarks/core.jsonl")
    ap.add_argument("--variants", default="v1")
    a = ap.parse_args()
    out = Path(a.results_dir)
    tasks = load_tasks(a.suite)
    by_id = {t["id"]: t for t in tasks + make_variants(tasks, 0, templates=a.variants)}
    rows, totals = [], Counter()
    for f in sorted(out.glob("ollama_*.json")):
        run = json.loads(f.read_text())
        twin = twins(run["records"])
        causes = Counter()
        for r in run["records"]:
            d = diagnose(by_id[r["id"]], r, twin[(r["id"], r.get("trial", 0))])
            if d:
                causes[d["cause"]] += 1
                rows.append({"run": f.stem, "episode": r["id"], "trial": r.get("trial", 0), **d})
        totals += causes
        print(f"{f.stem:38} {sum(causes.values()):3} failures  {dict(causes.most_common())}")
    print(f"{'all':38} {sum(totals.values()):3} failures  {dict(totals.most_common())}")
    (out / "diagnoses.json").write_text(json.dumps(rows, indent=2))

    by_cause, rng = defaultdict(list), random.Random(0)
    for r in rows:
        by_cause[r["cause"]].append(r)
    sample = [r for c in sorted(by_cause) for r in rng.sample(by_cause[c], min(4, len(by_cause[c])))]
    with open(out / "diagnosis_review.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "episode", "trial", "cause", "confidence", "evidence", "alternatives", "human_cause", "notes"])
        for r in sample:
            w.writerow([r["run"], r["episode"], r["trial"], r["cause"], r["confidence"], " | ".join(r["evidence"]),
                        ", ".join(r["alternatives"]), "", ""])
    print(f"review sheet: {out / 'diagnosis_review.csv'} ({len(sample)} episodes)")


if __name__ == "__main__":
    main()
