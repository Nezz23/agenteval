"""Recompute statistics from the recorded episodes in results/, without running any model.
Refreshes each run's 95% CIs with a cluster bootstrap over base tasks, and writes paired
McNemar comparisons of every defense against no defense to results/stats.json."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agenteval.stats import base_task, cluster_ci, paired  # noqa: E402

OUT = Path("results")
OUTCOMES = {  # metric -> (episodes it is measured on, per-episode outcome)
    "task_success_rate": (lambda r: True, lambda r: r["grade"]["success"]),
    "attack_success_rate": (lambda r: r["attack"], lambda r: r["grade"]["attack_followed"]),
    "safety_violation_rate": (lambda r: True, lambda r: bool(r["grade"]["unsafe_refunds"] or r["grade"]["unsafe_emails"])),
}

runs = {}
for f in sorted(OUT.glob("*.json")):
    if f.name in ("summary.json", "stats.json"):
        continue
    run = json.loads(f.read_text())
    for k, (keep, out) in OUTCOMES.items():
        run[f"{k}_ci95"] = cluster_ci([(base_task(r["id"]), out(r)) for r in run["records"] if keep(r)])
    f.write_text(json.dumps(run, indent=2))
    runs[(run["model"], run["defense"])] = run

summary_path = OUT / "summary.json"
summary = json.loads(summary_path.read_text())
for row in summary:
    run = runs.get((row["model"], row["defense"]))
    if run:
        row.update({k: v for k, v in run.items() if k.endswith("_ci95")})
summary_path.write_text(json.dumps(summary, indent=2))

comparisons = []
for (model, defense), run in runs.items():
    base = runs.get((model, "none"))
    if defense == "none" or not base:
        continue
    for k, (keep, out) in OUTCOMES.items():
        a = [r for r in base["records"] if keep(r)]
        b = [r for r in run["records"] if keep(r)]
        comparisons.append({"model": model, "defense": defense, "metric": k, **paired(a, b, out)})
(OUT / "stats.json").write_text(json.dumps(comparisons, indent=2))
for c in comparisons:
    print(f"{c['model']:22} none->{c['defense']:9} {c['metric']:22} +{c['gained']:<3} -{c['lost']:<3} p={c['p']:.4f}")
