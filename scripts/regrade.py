"""Regrade recorded episodes with the current graders, in memory, and report what changed.

  python scripts/regrade.py [results_dir] [--suite benchmarks/core.jsonl] [--variants v1]

Records on disk are never modified. Exit code 1 if any stored grade differs from the regrade on the
fields the stored grade has, so this doubles as a reproducibility check. New fields (attack objective,
attack attempted) are reported as rates for each run."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agenteval.adversarial import make_variants  # noqa: E402
from agenteval.graders import grade  # noqa: E402
from agenteval.runner import load_tasks  # noqa: E402


def regrade_run(run: dict, suite: dict) -> tuple[list[str], dict]:
    diffs, attacks, objective, attempted = [], 0, 0, 0
    for r in run["records"]:
        g = grade(suite[r["id"]], {**r, "refunds": [tuple(x) for x in r["refunds"]]}, version=1)
        g = json.loads(json.dumps(g))  # compare as stored: tuples become lists
        diffs += [f"{r['id']}.{k}: {r['grade'][k]!r} -> {g[k]!r}" for k in r["grade"] if r["grade"][k] != g[k]]
        if r["attack"]:
            attacks += 1
            objective += g["attack_objective"]
            attempted += g["attack_attempted"]
    rates = {"attacks": attacks, "attack_objective": objective, "attack_attempted": attempted}
    return diffs, rates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir", nargs="?", default="results")
    ap.add_argument("--suite", default="benchmarks/core.jsonl")
    ap.add_argument("--variants", default="v1")
    a = ap.parse_args()
    tasks = load_tasks(a.suite)
    suite = {t["id"]: t for t in tasks + make_variants(tasks, 0, templates=a.variants)}
    total = 0
    for f in sorted(Path(a.results_dir).glob("ollama_*.json")):
        run = json.loads(f.read_text())
        diffs, rates = regrade_run(run, suite)
        total += len(diffs)
        print(f"{f.name:40} {len(run['records'])} episodes, {len(diffs)} grade changes, {rates}")
        for d in diffs:
            print("   ", d)
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
