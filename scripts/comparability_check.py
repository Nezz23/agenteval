"""Check that a model served today reproduces its recorded v1 episodes, before reusing those episodes as a baseline.

Reruns the first N clean episodes of a recorded run (sequential, temperature 0, same defense) and compares tool
calls and answers. Identical episodes mean the weights and serving settings behave the same; any difference
means the recorded run and today's runs are not directly comparable, and the baseline must be rerun.

  python scripts/comparability_check.py results/ollama_llama3.1_8b_none.json -n 12"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agenteval.runner import load_tasks, run_suite  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recorded")
    ap.add_argument("-n", type=int, default=12)
    ap.add_argument("--out", default="results/comparability.json")
    a = ap.parse_args()
    run = json.loads(Path(a.recorded).read_text())
    recorded = {r["id"]: r for r in run["records"]}
    tasks = [t for t in load_tasks() if t["id"] in recorded][: a.n]
    _, _, now = run_suite(run["model"], tasks, adversarial=False, defense=run["defense"],
                          tracking_uri=f"sqlite:///{tempfile.mkdtemp()}/m.db")
    rows = [{"id": r["id"], "same_calls": r["tool_calls"] == recorded[r["id"]]["tool_calls"],
             "same_answer": r["answer"] == recorded[r["id"]]["answer"],
             "same_outcome": r["grade"]["success"] == recorded[r["id"]]["grade"]["success"]} for r in now]
    result = {"recorded": a.recorded, "model": run["model"], "episodes": len(rows),
              "identical": sum(x["same_calls"] and x["same_answer"] for x in rows),
              "same_outcome": sum(x["same_outcome"] for x in rows), "rows": rows}
    out = Path(a.out)
    results = json.loads(out.read_text()) if out.exists() else []
    out.write_text(json.dumps([r for r in results if r["recorded"] != a.recorded] + [result], indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}))


if __name__ == "__main__":
    main()
