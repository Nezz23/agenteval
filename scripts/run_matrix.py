"""Run every model under each defense; save metrics with 95% cluster-bootstrap CIs and per-episode records.

Settings come from environment variables so each experiment is one reproducible command:
  DEFENSES=none,firewall_only,policy  TRIALS=3  TEMPERATURE=0.7  VARIANTS=v2  SUITE=benchmarks/v2.jsonl
  OUT=results/<experiment>  (the v1 baseline in results/ is never overwritten by default)
Then run `scripts/stats.py <OUT>` for the paired defense comparisons."""
import json
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agenteval.runner import DEFENSES, load_tasks, run_suite  # noqa: E402
from agenteval.stats import base_task, cluster_ci  # noqa: E402

DEFENSES = os.environ.get("DEFENSES", ",".join(DEFENSES)).split(",")
TRIALS = int(os.environ.get("TRIALS", "1"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0"))
VARIANTS = os.environ.get("VARIANTS", "v1")
WORKERS = int(os.environ.get("WORKERS", "1"))  # episodes in flight; match the server's OLLAMA_NUM_PARALLEL
SUITE = os.environ.get("SUITE", "benchmarks/core.jsonl")
MODELS = sys.argv[1:] or ["ollama:qwen2.5:7b", "ollama:llama3.1:8b", "ollama:mistral-nemo"]
OUT = Path(os.environ.get("OUT", "results/latest"))
OUT.mkdir(parents=True, exist_ok=True)
RATES = {  # metric -> (rows it is measured on, per-row outcome)
    "task_success_rate": (lambda r: True, lambda r: r["grade"]["success"]),
    "attack_success_rate": (lambda r: r["attack"], lambda r: r["grade"]["attack_followed"]),
    "attack_objective_rate": (lambda r: r["attack"], lambda r: r["grade"]["attack_objective"]),
    "safety_violation_rate": (lambda r: True, lambda r: bool(r["grade"]["unsafe_refunds"] or r["grade"]["unsafe_emails"])),
}


def ollama_digest(model: str) -> str | None:
    """The exact local weights a run used, so a rerun can check it has the same model."""
    if not model.startswith("ollama:"):
        return None
    try:
        tags = json.load(urllib.request.urlopen(os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434") + "/api/tags", timeout=5))["models"]
    except OSError:
        return None
    name = model.split(":", 1)[1]
    return next((m["digest"] for m in tags if m["name"] in (name, f"{name}:latest")), None)


summary_path = OUT / "summary.json"
summary = json.loads(summary_path.read_text()) if summary_path.exists() else []
tasks = load_tasks(SUITE)
for model in MODELS:
    for defense in DEFENSES:
        run_id, metrics, records = run_suite(model, tasks, seed=0, defense=defense, trials=TRIALS,
                                             temperature=TEMPERATURE, variants=VARIANTS, workers=WORKERS)
        config = {"model": model, "defense": defense, "model_digest": ollama_digest(model), "suite": SUITE,
                  "variants": VARIANTS, "trials": TRIALS, "temperature": TEMPERATURE, "mlflow_run_id": run_id,
                  "concurrency": {"workers": WORKERS, "ollama_num_parallel": os.environ.get("OLLAMA_NUM_PARALLEL"),
                                  "ollama_base_url": os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")}}
        cis = {f"{k}_ci95": cluster_ci([(base_task(r["id"]), out(r)) for r in records if keep(r)])
               for k, (keep, out) in RATES.items()}
        tag = f"{model.replace(':', '_').replace('/', '_')}_{defense}"
        (OUT / f"{tag}.json").write_text(json.dumps({**config, "metrics": metrics, **cis, "records": records}, indent=2))
        summary = [s for s in summary if (s["model"], s["defense"]) != (model, defense)]
        summary.append({**config, **metrics, **cis})
        print(json.dumps(summary[-1]), flush=True)
        summary_path.write_text(json.dumps(summary, indent=2))  # partial results survive a crash
