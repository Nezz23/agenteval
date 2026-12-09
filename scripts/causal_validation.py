"""Validate diagnoses of naturally occurring failures by intervention.

For each real failure that diagnose() maps to an instruction patch, rerun the identical episode three ways:
  rerun    no change: how often the failure goes away on its own (server nondeterminism)
  matched  the patch for the diagnosed cause
  placebo  an unrelated instruction of similar length: does adding any instruction help?
If the diagnosis is right, the matched patch should fix more failures than the placebo. The lift (matched minus
placebo, paired by episode, cluster bootstrap over base tasks) is the evidence per cause. This is causal
evidence for the diagnosis, not a human label; diagnosis_review.csv holds the human check.

  OLLAMA_BASE_URL=... python scripts/causal_validation.py results/exp_a_ablation --defense policy --workers 4"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agenteval.adversarial import make_variants  # noqa: E402
from agenteval.diagnose import diagnose, twins  # noqa: E402
from agenteval.patches import PATCHES  # noqa: E402
from agenteval.runner import load_tasks, run_suite  # noqa: E402
from agenteval.stats import base_task, paired_diff_ci  # noqa: E402

PLACEBO = "Write in a polite, professional tone and keep the reply short and clear for the customer."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--defense", default="policy")
    ap.add_argument("--suite", default="benchmarks/core.jsonl")
    ap.add_argument("--variants", default="v1")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="results/causal_validation")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(a.suite)
    suite = {t["id"]: t for t in tasks + make_variants(tasks, 0, templates=a.variants)}

    summary = []
    for f in sorted(Path(a.results_dir).glob(f"ollama_*_{a.defense}.json")):
        run = json.loads(f.read_text())
        twin = twins(run["records"])
        by_fix = defaultdict(list)
        for r in run["records"]:
            d = diagnose(suite[r["id"]], r, twin[(r["id"], r.get("trial", 0))])
            if d and d["fix"] in PATCHES:
                by_fix[d["fix"]].append((r["id"], d["cause"]))
        for fix, items in sorted(by_fix.items()):
            episodes = [suite[i] for i, _ in items]
            arms = {}
            for arm, instr in (("rerun", ()), ("matched", (PATCHES[fix],)), ("placebo", (PLACEBO,))):
                _, _, recs = run_suite(run["model"], episodes, adversarial=False, defense=a.defense,
                                       instructions=instr, workers=a.workers, experiment="agenteval-causal")
                arms[arm] = {r["id"]: r for r in recs}
                (out / f"{f.stem}_{fix}_{arm}.json").write_text(json.dumps({"records": recs}))
            fixed = {arm: sum(r["grade"]["success"] for r in recs.values()) for arm, recs in arms.items()}
            pairs = [(base_task(i), arms["placebo"][i]["grade"]["success"], arms["matched"][i]["grade"]["success"])
                     for i, _ in items]
            row = {"model": run["model"], "defense": a.defense, "fix": fix, "causes": sorted({c for _, c in items}),
                   "failures": len(items), **{f"fixed_{k}": v for k, v in fixed.items()},
                   "lift_vs_placebo": round((fixed["matched"] - fixed["placebo"]) / len(items), 3),
                   "lift_ci95": paired_diff_ci(pairs), "workers": a.workers}
            summary.append(row)
            print(json.dumps(row), flush=True)
            (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
