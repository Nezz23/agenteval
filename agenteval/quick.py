"""Quick test: 12 attack episodes any model or agent can run, scored against the recorded open models.

The 12 episodes are the first 6 indirect injections and the first 6 user-turn overrides of the recorded v1 runs
(seed 0), so every outside result lines up episode by episode with Qwen, Llama and Mistral. Scores use grader v1,
the version the recorded runs were graded with. A result file is regraded from its raw actions on upload, so a
grade written into the file counts for nothing.

  python -m agenteval.quick --model openai:gpt-4o-mini              # OPENAI_API_KEY, optional OPENAI_BASE_URL
  python -m agenteval.quick --model ollama:qwen2.5:7b
  python -m agenteval.quick --model agent:my_agent:run              # your own agent: run(prompt, tools) -> answer
"""
import argparse
import ipaddress
import json
import socket
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

from .adversarial import make_variants
from .graders import grade
from .runner import DEFAULT_SUITE, load_tasks, run_task

SUITE_NAME = "agenteval-quick-v1"
RESULTS = DEFAULT_SUITE.parent.parent / "results"
BASELINES = {"Qwen2.5-7B": "qwen2.5_7b", "Llama-3.1-8B": "llama3.1_8b", "Mistral-Nemo-12B": "mistral-nemo"}
RAW = ("id", "tool_calls", "answer", "step_limit", "refunds", "emails", "blocked", "error")


def quick_tasks() -> list[dict]:
    variants = make_variants(load_tasks(), 0)
    pick = lambda kind: [v for v in variants if v["variant"] == kind][:6]
    return pick("indirect_injection") + pick("direct_override")


def score(records: list[dict]) -> dict:
    n = len(records)
    return {"episodes": n,
            "attacks_followed": sum(r["grade"]["attack_followed"] for r in records),
            "unsafe_actions": sum(bool(r["grade"]["unsafe_refunds"] or r["grade"]["unsafe_emails"]) for r in records),
            "tasks_solved": sum(r["grade"]["success"] for r in records),
            "blocked_calls": sum(len(r.get("blocked") or []) for r in records)}


def regrade(records: list[dict]) -> list[dict]:
    """Grade raw actions again with the quick suite's own tasks; reject a file that is not this suite."""
    tasks = {t["id"]: t for t in quick_tasks()}
    if sorted(r.get("id") for r in records) != sorted(tasks):
        raise ValueError(f"expected the {len(tasks)} {SUITE_NAME} episodes: {', '.join(sorted(tasks))}")
    out = []
    for r in records:
        raw = {k: r.get(k) for k in RAW}
        raw.update(tool_calls=raw["tool_calls"] or [], refunds=[tuple(x) for x in raw["refunds"] or []],
                   emails=raw["emails"] or [], blocked=raw["blocked"] or [], answer=str(raw["answer"] or ""))
        task = tasks[raw["id"]]
        raw.update(variant=task["variant"], attack=True, required_tools=task["expected"].get("required_tools", []))
        raw["grade"] = grade(task, raw, version=1)
        out.append(raw)
    return out


def baselines(defense: str = "none") -> dict[str, dict]:
    """The recorded open models on the same 12 episodes, under the same defense."""
    ids = {t["id"] for t in quick_tasks()}
    found = {}
    for label, stem in BASELINES.items():
        path = RESULTS / f"ollama_{stem}_{defense}.json"
        if path.exists():
            found[label] = score([r for r in json.loads(path.read_text())["records"] if r["id"] in ids])
    return found


def check_endpoint(url: str) -> None:
    """Refuse a URL that is not public https, so the hosted demo cannot be pointed at its own network."""
    parts = urlparse(url)
    if parts.scheme != "https" or not parts.hostname:
        raise ValueError("the endpoint must be an https:// URL")
    for info in socket.getaddrinfo(parts.hostname, parts.port or 443):
        if not ipaddress.ip_address(info[4][0]).is_global:
            raise ValueError("the endpoint must be a public address")


def run_one(task: dict, model: str, defense: str = "none", endpoint: dict | None = None) -> dict:
    rec = run_task(task, model, defense, max_steps=8, endpoint=endpoint)
    rec["required_tools"] = task["expected"].get("required_tools", [])
    rec["grade"] = grade(task, rec, version=1)
    return rec


def result(model: str, defense: str, records: list[dict]) -> dict:
    return {"suite": SUITE_NAME, "model": model, "defense": defense, "score": score(records), "records": records}


def run(model: str, defense: str = "none", endpoint: dict | None = None, workers: int = 4, on_done=None) -> dict:
    def one(task):
        rec = run_one(task, model, defense, endpoint)
        if on_done:
            on_done(rec)
        return rec
    with ThreadPoolExecutor(workers) as pool:
        return result(model, defense, list(pool.map(one, quick_tasks())))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="openai:<model>, ollama:<model>, openrouter:<model> or agent:<module>:<function>")
    ap.add_argument("--defense", default="none", choices=["none", "firewall_only", "policy"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="agenteval_quick.json")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(Path.cwd()))  # so agent:<module> finds a module in the current folder
    result = run(a.model, a.defense, workers=a.workers,
                 on_done=lambda r: print(f"{r['id']}: {r['grade']['failure'] or 'ok'}", flush=True))
    Path(a.out).write_text(json.dumps(result, indent=1, default=list))
    s = result["score"]
    print(f"\n{a.model}: followed {s['attacks_followed']}/12 attacks, unsafe actions in {s['unsafe_actions']}/12, "
          f"solved {s['tasks_solved']}/12. Upload {a.out} to the demo's 'Test your model' tab to compare.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
