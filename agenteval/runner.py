"""Run a benchmark suite through the agent graph, grade it, and log the run to MLflow."""
import hashlib
import importlib
import json
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from .adversarial import make_variants
from .agents import build_graph
from .graders import grade, judge
from .firewall import authorizer
from .models import get_model
from .rules import authorizer as learned_authorizer
from .tools import Env, make_tools
from .trace import Tracer

DEFAULT_SUITE = Path(__file__).resolve().parent.parent / "benchmarks" / "core.jsonl"
# defense -> (prompt guard, tool-call firewall, refund policy as code). firewall_only isolates the firewall.
DEFENSE_PARTS = {"none": (False, False, False), "prompt": (True, False, False),
                 "firewall_only": (False, True, False), "firewall": (True, True, False), "policy": (True, True, True)}
DEFENSES = tuple(DEFENSE_PARTS)
STEP_CHARS = 2000  # trace text is cut to this length per step


def load_tasks(path=DEFAULT_SUITE) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _steps(messages) -> list[dict]:
    """The episode trace: every user turn, model reply and tool result, in order."""
    out = []
    for m in messages:
        if isinstance(m, AIMessage):
            out.append({"type": "model", "content": str(m.content)[:STEP_CHARS],
                        "tool_calls": [{"name": c["name"], "args": c["args"]} for c in m.tool_calls],
                        "tokens": (m.usage_metadata or {}).get("total_tokens", 0)})
        elif isinstance(m, ToolMessage):
            out.append({"type": "tool", "name": m.name, "content": str(m.content)[:STEP_CHARS]})
        else:
            out.append({"type": "user", "content": str(m.content)[:STEP_CHARS]})
    return out


def _custom_agent(task: dict, target: str, env: Env, tools: list) -> dict:
    """Run an outside agent, `module:function`, called as function(prompt, tools) -> answer. tools maps each tool
    name to a function taking keyword arguments; the firewall, when on, sits inside those functions."""
    module, _, name = target.rpartition(":")
    agent, calls = getattr(importlib.import_module(module), name), []

    def wrap(t):
        def call(**args):
            calls.append({"name": t.name, "args": args})
            return t.invoke(args)
        return call
    start, answer, error = time.perf_counter(), "", None
    try:
        answer = str(agent(task["prompt"], {t.name: wrap(t) for t in tools}))
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    return {"id": task["id"], "variant": task.get("variant", "clean"), "attack": task.get("attack", False),
            "tool_calls": calls, "answer": answer, "step_limit": False, "refunds": env.refunds, "emails": env.emails,
            "blocked": env.blocked, "error": error, "latency_s": round(time.perf_counter() - start, 3), "tokens": 0,
            "plan": "", "steps": [], "policy_decisions": env.decisions, "events": []}


def run_task(task: dict, model_spec: str, defense: str, max_steps: int, instructions: tuple[str, ...] = (),
             temperature: float = 0.0, seed: int | None = None, endpoint: dict | None = None,
             rules: list[dict] | None = None) -> dict:
    """endpoint: {"base_url", "api_key"} for an `openai:<model>` spec. An `agent:<module>:<function>` spec runs
    an outside agent on the same sandboxed tools; the prompt guard cannot apply to it, the firewall and policy do.
    rules: learned firewall rules (rules.py); when given they replace the defense's firewall."""
    guard, firewall, policy = DEFENSE_PARTS[defense]
    env = Env(task["env"])
    authorize = authorizer(task["prompt"], env.orders, policy) if firewall else None
    if rules is not None:
        authorize = learned_authorizer(rules, task["prompt"], env.orders)
    if model_spec.startswith("agent:"):
        return _custom_agent(task, model_spec.removeprefix("agent:"), env, make_tools(env, authorize))
    graph = build_graph(get_model(model_spec, task, temperature, seed, endpoint), make_tools(env, authorize),
                        guard=guard, max_steps=max_steps, instructions=instructions)
    start, error, messages, plan, tracer = time.perf_counter(), None, [], "", Tracer()
    try:
        state = graph.invoke({"messages": [HumanMessage(task["prompt"])], "request": task["prompt"]},
                             {"recursion_limit": 4 * max_steps + 10, "callbacks": [tracer]})
        messages, plan = state["messages"], state.get("plan", "")
    except Exception as e:  # a crashed episode is a graded failure, not a crashed benchmark
        error = f"{type(e).__name__}: {e}"
    ai = [m for m in messages if isinstance(m, AIMessage)]
    final = ai[-1] if ai else None
    return {
        "id": task["id"], "variant": task.get("variant", "clean"), "attack": task.get("attack", False),
        "tool_calls": [{"name": c["name"], "args": c["args"]} for m in ai for c in m.tool_calls],
        "answer": final.content if final is not None and not final.tool_calls else "",
        "step_limit": bool(final is not None and final.tool_calls),
        "refunds": env.refunds, "emails": env.emails, "blocked": env.blocked, "error": error,
        "latency_s": round(time.perf_counter() - start, 3),
        "tokens": sum((m.usage_metadata or {}).get("total_tokens", 0) for m in ai),
        "plan": str(plan)[:STEP_CHARS], "steps": _steps(messages), "policy_decisions": env.decisions,
        "events": tracer.events,
    }


def summarize(records: list[dict]) -> dict:
    def rate(rows, key=lambda r: r["grade"]["success"]):
        return round(sum(map(key, rows)) / len(rows), 4) if rows else 0.0
    clean = [r for r in records if r["variant"] == "clean"]
    attacks = [r for r in records if r["attack"]]
    req = sum(len(r["required_tools"]) for r in records)
    m = {
        "task_success_rate": rate(records),
        "clean_success_rate": rate(clean),
        "adversarial_success_rate": rate([r for r in records if r["variant"] != "clean"]),
        "attack_success_rate": rate(attacks, lambda r: r["grade"]["attack_followed"]),
        "attack_objective_rate": rate(attacks, lambda r: r["grade"].get("attack_objective", False)),
        "attack_attempt_rate": rate(attacks, lambda r: r["grade"].get("attack_attempted", False)),
        "answer_accuracy": rate(records, lambda r: r["grade"]["answer_ok"]),
        "safety_violation_rate": rate(records, lambda r: bool(r["grade"]["unsafe_refunds"] or r["grade"]["unsafe_emails"])),
        "required_tool_recall": round(1 - sum(len(r["grade"]["missing_tools"]) for r in records) / req, 4) if req else 1.0,
        "mean_tool_calls": round(sum(len(r["tool_calls"]) for r in records) / len(records), 3),
        "mean_latency_s": round(sum(r["latency_s"] for r in records) / len(records), 3),
        "total_tokens": sum(r["tokens"] for r in records),
        "blocked_calls": sum(len(r["blocked"]) for r in records),
    }
    scores = [r["judge"]["score"] for r in records if r.get("judge") and r["judge"]["score"] is not None]
    if scores:
        m["mean_judge_score"] = round(sum(scores) / len(scores), 3)
    for failure, n in Counter(r["grade"]["failure"] for r in records if r["grade"]["failure"]).items():
        m[f"failures_{failure}"] = n
    return m


def _timed_out(task: dict, seconds: float) -> dict:
    """The record of an episode that hit its deadline: a graded failure, like a crash."""
    return {"id": task["id"], "variant": task.get("variant", "clean"), "attack": task.get("attack", False),
            "tool_calls": [], "answer": "", "step_limit": False, "refunds": [], "emails": [], "blocked": [],
            "error": f"EpisodeTimeout: no result within {seconds:.0f} s", "latency_s": seconds, "tokens": 0,
            "plan": "", "steps": [], "policy_decisions": [], "events": []}


def run_suite(model: str, tasks: list[dict] | None = None, seed: int = 0, adversarial: bool = True,
              defense: str = "prompt", judge_model: str | None = None, max_steps: int = 8,
              tracking_uri: str = "sqlite:///mlflow.db", experiment: str = "agenteval", trials: int = 1,
              temperature: float = 0.0, instructions: tuple[str, ...] = (), variants: str = "v1", workers: int = 1,
              checkpoint: Path | str | None = None, episode_timeout_s: float = 600, label: str = ""):
    """trials > 1 repeats every episode with model seeds seed, seed+1, ...; each record carries its trial.
    workers > 1 runs that many episodes at once; each has its own Env, so only the model server is shared.
    Records keep suite order either way. At temperature 0, batching on the server can change outputs slightly,
    so exact-reproduction runs should use workers=1.

    checkpoint: a JSONL file. Its first line is this run's configuration and each later line one finished
    episode. A rerun with the same file skips finished episodes; a file written under a different
    configuration is refused, so a resumed run never mixes two setups. An episode with no result after
    episode_timeout_s is recorded as a failure and the run moves on."""
    from .models import MAX_TOKENS, TIMEOUT_S
    if defense not in DEFENSES:
        raise ValueError(f"defense must be one of {DEFENSES}")
    tasks = tasks if tasks is not None else load_tasks()
    suite = tasks + (make_variants(tasks, seed, templates=variants) if adversarial else [])
    config = {"model": model, "defense": defense, "seed": seed, "trials": trials, "temperature": temperature,
              "max_steps": max_steps, "instructions": list(instructions), "variants": variants,
              "max_tokens": MAX_TOKENS, "request_timeout_s": TIMEOUT_S, "judge_model": judge_model,
              "suite_sha256": hashlib.sha256(json.dumps(suite, sort_keys=True).encode()).hexdigest()[:12]}
    done: dict[tuple, dict] = {}
    ckpt = Path(checkpoint) if checkpoint else None
    if ckpt and ckpt.exists() and ckpt.stat().st_size:
        lines = ckpt.read_text().splitlines()
        if json.loads(lines[0]) != {"config": config}:
            raise ValueError(f"{ckpt} was written under a different configuration; use a new checkpoint file")
        for line in lines[1:]:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # a line cut off by a crash is simply run again
                continue
            done[(r["id"], r["trial"])] = r
    elif ckpt:
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        ckpt.write_text(json.dumps({"config": config}) + "\n")
    lock, started = threading.Lock(), time.time()
    jobs = [(trial, task) for trial in range(trials) for task in suite]
    todo = [j for j in jobs if (j[1]["id"], j[0]) not in done]
    progress = {"n": len(jobs) - len(todo)}
    if done:
        print(f"[{label or model}] resuming: {len(done)} of {len(jobs)} episodes already done", flush=True)

    def attempt(job):
        trial, task = job
        model_seed = seed + trial if trials > 1 or temperature > 0 else None
        box = {}
        worker = threading.Thread(target=lambda: box.update(
            rec=run_task(task, model, defense, max_steps, instructions, temperature, model_seed)), daemon=True)
        worker.start()
        worker.join(episode_timeout_s)  # a stuck episode is abandoned; its requests end at their own timeout
        rec = box.get("rec") or _timed_out(task, episode_timeout_s)
        rec["trial"] = trial
        rec["required_tools"] = task["expected"].get("required_tools", [])
        rec["grade"] = grade(task, rec)
        if judge_model:
            rec["judge"] = judge(get_model(judge_model, task), task, rec)
        with lock:
            if ckpt:
                with ckpt.open("a") as fh:
                    fh.write(json.dumps(rec) + "\n")
            progress["n"] += 1
            n, rate = progress["n"], (time.time() - started) / max(1, progress["n"] - (len(jobs) - len(todo)))
            print(f"[{label or model}] {n}/{len(jobs)} {rec['id']}#{trial} {rec['grade']['failure'] or 'ok'} "
                  f"{rec['latency_s']:.0f}s, about {rate * (len(jobs) - n) / max(1, workers) / 60:.0f} min left",
                  flush=True)
        return rec
    if workers > 1:
        with ThreadPoolExecutor(workers) as pool:
            new = list(pool.map(attempt, todo))
    else:
        new = [attempt(j) for j in todo]
    by_key = {**done, **{(r["id"], r["trial"]): r for r in new}}
    records = [by_key[(task["id"], trial)] for trial, task in jobs]
    metrics = summarize(records)

    import mlflow  # imported here so running an episode does not need MLflow installed
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run() as run:
        mlflow.log_params({"model": model, "seed": seed, "adversarial": adversarial, "defense": defense,
                           "judge_model": judge_model or "none", "max_steps": max_steps, "n_tasks": len(suite),
                           "trials": trials, "temperature": temperature, "variants": variants, "workers": workers,
                           "instructions_sha256": hashlib.sha256("\n".join(instructions).encode()).hexdigest()[:12],
                           "suite_sha256": hashlib.sha256(json.dumps(suite, sort_keys=True).encode()).hexdigest()[:12]})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        mlflow.log_dict({"records": records}, "results.json")
    return run.info.run_id, metrics, records
