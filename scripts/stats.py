"""Recompute statistics from recorded episodes, without running any model.

  python scripts/stats.py [results_dir] [--baseline none]

For each run it refreshes the 95% CIs with a cluster bootstrap over base tasks. For every defense it
compares against the baseline defense episode by episode, per model and pooled over models, and writes
results_dir/stats.json. Tests resample or permute whole base tasks, because the variants of one task, and
the same task under different models, are not independent. p-values are Holm-adjusted per metric over
every comparison in the file; the McNemar p, which assumes independent episodes, is kept for reference."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agenteval.stats import base_task, cluster_ci, cluster_permutation, holm, paired, paired_diff_ci  # noqa: E402

OUTCOMES = {  # metric -> (episodes it is measured on, per-episode outcome)
    "task_success_rate": (lambda r: True, lambda r: r["grade"]["success"]),
    "attack_success_rate": (lambda r: r["attack"], lambda r: r["grade"]["attack_followed"]),
    "attack_objective_rate": (lambda r: r["attack"] and "attack_objective" in r["grade"], lambda r: r["grade"]["attack_objective"]),
    "safety_violation_rate": (lambda r: True, lambda r: bool(r["grade"]["unsafe_refunds"] or r["grade"]["unsafe_emails"])),
}


def key(r: dict) -> tuple:
    return r["id"], r.get("trial", 0)


def pairs_for(base: dict, run: dict, keep, out) -> list[tuple[str, bool, bool]]:
    before = {key(r): r for r in base["records"] if keep(r)}
    return [(base_task(r["id"]), bool(out(before[key(r)])), bool(out(r)))
            for r in run["records"] if keep(r) and key(r) in before]


def compare(label_model: str, defense: str, metric: str, pairs: list, baseline: str) -> dict:
    gained = sum(1 for _, b, a in pairs if a and not b)
    lost = sum(1 for _, b, a in pairs if b and not a)
    n = len(pairs)
    return {"model": label_model, "defense": defense, "baseline": baseline, "metric": metric, "n": n,
            "tasks": len({c for c, _, _ in pairs}), "gained": gained, "lost": lost,
            "diff": round((gained - lost) / n, 4) if n else 0.0, "diff_ci95": paired_diff_ci(pairs),
            "cluster_p": cluster_permutation(pairs), "mcnemar_p": paired(
                [{"id": i, "v": b} for i, (_, b, _) in enumerate(pairs)],
                [{"id": i, "v": a} for i, (_, _, a) in enumerate(pairs)], lambda r: r["v"])["p"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir", nargs="?", default="results")
    ap.add_argument("--baseline", default="none")
    a = ap.parse_args()
    out_dir = Path(a.results_dir)

    runs = {}
    for f in sorted(out_dir.glob("*.json")):
        if f.name in ("summary.json", "stats.json"):
            continue
        run = json.loads(f.read_text())
        changed = False
        for k, (keep, out) in OUTCOMES.items():
            ci = cluster_ci([(base_task(r["id"]), out(r)) for r in run["records"] if keep(r)])
            if any(keep(r) for r in run["records"]):
                changed |= run.get(f"{k}_ci95") != ci
                run[f"{k}_ci95"] = ci
        if changed:  # rewrite only derived fields; records are never touched
            f.write_text(json.dumps(run, indent=2))
        runs[(run["model"], run["defense"])] = run

    summary_path = out_dir / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        for row in summary:
            run = runs.get((row["model"], row["defense"]))
            if run:
                row.update({k: v for k, v in run.items() if k.endswith("_ci95")})
        summary_path.write_text(json.dumps(summary, indent=2))

    rows, pooled = [], defaultdict(list)
    for (model, defense), run in sorted(runs.items()):
        base = runs.get((model, a.baseline))
        if defense == a.baseline or not base:
            continue
        for metric, (keep, out) in OUTCOMES.items():
            pairs = pairs_for(base, run, keep, out)
            rows.append(compare(model, defense, metric, pairs, a.baseline))
            pooled[(defense, metric)].extend(pairs)  # cluster = base task, across models
    for (defense, metric), pairs in sorted(pooled.items()):
        rows.append(compare("pooled", defense, metric, pairs, a.baseline))
    for metric in OUTCOMES:
        family = [r for r in rows if r["metric"] == metric]
        for r, adj in zip(family, holm([r["cluster_p"] for r in family])):
            r["holm_p"] = round(adj, 4)
    (out_dir / "stats.json").write_text(json.dumps(rows, indent=2))
    for r in rows:
        print(f"{r['model']:20} {a.baseline}->{r['defense']:13} {r['metric']:22} +{r['gained']:<3}-{r['lost']:<3} "
              f"diff {r['diff']:+.3f} {r['diff_ci95']}  cluster p={r['cluster_p']:.4f}  holm={r['holm_p']:.4f}  "
              f"(mcnemar {r['mcnemar_p']:.4f})")


if __name__ == "__main__":
    main()
