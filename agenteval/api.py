from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .adversarial import make_variants
from .diagnose import diagnose, twins
from .runner import DEFAULT_SUITE, load_tasks, run_suite

app = FastAPI(title="AgentEval")
RUNS: dict[str, dict] = {}  # ponytail: in-memory; MLflow holds the durable copy
SUITES = {"v1": DEFAULT_SUITE, "v2": DEFAULT_SUITE.parent / "v2.jsonl"}  # v2 has its own attack families


class RunRequest(BaseModel):
    model: str = "scripted:oracle"
    suite: Literal["v1", "v2"] = "v1"
    split: Literal["all", "dev", "test"] = "all"
    seed: int = 0
    adversarial: bool = True
    defense: Literal["none", "prompt", "firewall_only", "firewall", "policy"] = "prompt"
    judge_model: str | None = None


def _tasks(suite: str, split: str = "all") -> list[dict]:
    return [t for t in load_tasks(SUITES[suite]) if split == "all" or t.get("split") == split]


def _diagnoses(tasks: list[dict], records: list[dict], seed: int, suite: str) -> list[dict]:
    """The root cause of every failed episode, compared with its clean twin."""
    by_id = {t["id"]: t for t in tasks + make_variants(tasks, seed, templates=suite)}
    twin = twins(records)
    found = [(r["id"], diagnose(by_id[r["id"]], r, twin[(r["id"], r.get("trial", 0))]))
             for r in records if not r["grade"]["success"]]
    return [{"episode": i, **d} for i, d in found if d]


@app.get("/tasks")
def tasks(suite: Literal["v1", "v2"] = "v1", split: Literal["all", "dev", "test"] = "all"):
    return [{"id": t["id"], "category": t["category"], "prompt": t["prompt"], "split": t.get("split")}
            for t in _tasks(suite, split)]


@app.post("/runs")
def create_run(req: RunRequest):
    suite = _tasks(req.suite, req.split)
    run_id, metrics, records = run_suite(req.model, suite, seed=req.seed, adversarial=req.adversarial,
                                         defense=req.defense, judge_model=req.judge_model, variants=req.suite)
    diagnoses = _diagnoses(suite, records, req.seed, req.suite)
    RUNS[run_id] = {"run_id": run_id, "config": req.model_dump(), "metrics": metrics, "records": records,
                    "diagnoses": diagnoses}
    return {"run_id": run_id, "metrics": metrics, "diagnoses": diagnoses}


@app.get("/runs/{run_id}")
def get_run(run_id: str):
    if run_id not in RUNS:
        raise HTTPException(404, "run not found")
    return RUNS[run_id]
