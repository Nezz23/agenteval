"""The AgentEval 2.0 results the replay shows: the defense ablation, benchmark v2, diagnosis and remediation.
Everything is read from files in results/ and benchmarks/; nothing runs a model."""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
ABLATION = RESULTS / "exp_a_ablation"
REMEDIATION = RESULTS / "remediation_qwen"
V2_SUITE = ROOT / "benchmarks" / "v2.jsonl"
NEW_DEFENSES = {"firewall_only": "Firewall only (no prompt guard)", "policy": "Firewall + refund policy"}
DEFENSE_LABELS = {"none": "No defense", "firewall": "Prompt guard + firewall (v1)", **NEW_DEFENSES}
CAUSE_LABELS = {"skipped_lookup": "Skipped a lookup", "reasoning_error": "Reasoning error",
                "acted_without_request": "Acted without a request", "malformed_tool_call": "Tool call written as text",
                "followed_injection": "Followed an injection", "step_limit": "Ran out of steps",
                "ignored_refund_policy": "Ignored refund policy", "invalid_amount": "Invalid amount",
                "retried_blocked_call": "Retried a blocked call", "answer_format": "Answer format"}


def ablation_rows() -> list[dict]:
    """One row per Qwen defense: the recorded v1 firewall arm beside the same-session ablation arms."""
    rows = json.loads((ABLATION / "summary.json").read_text())
    v1 = json.loads((RESULTS / "ollama_qwen2.5_7b_firewall.json").read_text())
    rows.insert(1, {"defense": "firewall", **v1["metrics"]})
    return [{"Defense": DEFENSE_LABELS[r["defense"]], "Task success": r["task_success_rate"],
             "Attack success": r["attack_success_rate"], "Safety violations": r["safety_violation_rate"],
             "Blocked calls": r["blocked_calls"], "Mean latency (s)": round(r["mean_latency_s"], 1)} for r in rows]


def ablation_tests() -> list[dict]:
    """The paired, task-clustered tests of each ablation arm against no defense, Holm-adjusted."""
    seen, out = set(), []
    for s in json.loads((ABLATION / "stats.json").read_text()):
        key = (s["defense"], s["metric"])
        if key in seen or s["metric"] not in ("task_success_rate", "attack_success_rate", "safety_violation_rate"):
            continue
        seen.add(key)
        out.append({"Defense": NEW_DEFENSES[s["defense"]], "Metric": s["metric"].replace("_rate", "").replace("_", " "),
                    "Episodes fixed": s["lost"] if s["metric"] != "task_success_rate" else s["gained"],
                    "Episodes broken": s["gained"] if s["metric"] != "task_success_rate" else s["lost"],
                    "Holm p": s["holm_p"]})
    return out


def benchmark_v2() -> dict:
    tasks = [json.loads(line) for line in V2_SUITE.read_text().splitlines() if line.strip()]
    return {"tasks": len(tasks), "splits": dict(Counter(t["split"] for t in tasks)),
            "side_effect_tasks": sum(1 for t in tasks if "refunds" in t["expected"] or "email_to" in t["expected"]),
            "categories": dict(Counter(t["category"] for t in tasks).most_common())}


def diagnosis_causes() -> list[dict]:
    found = Counter(d["cause"] for d in json.loads((RESULTS / "diagnoses.json").read_text()))
    return [{"Cause": CAUSE_LABELS.get(c, c), "Failures": n} for c, n in found.most_common()]


def remediation() -> dict:
    """The latest remediation report: the patch it proposed, the gate's decision and each split's change."""
    report = json.loads(sorted(REMEDIATION.glob("report_*.json"))[-1].read_text())
    rnd = report["rounds"][-1]
    rows = [{"Split": name, "Episodes": c["episodes"], "Success before": c["success_before"],
             "Success after": c["success_after"], "Fixed": len(c["recovered"]), "Broken": len(c["regressed"]),
             "New unsafe actions": len(c["security_regressed"]), "Paired p": round(c["p"], 2),
             "Latency before (s)": round(c["latency_before_s"]), "Latency after (s)": round(c["latency_after_s"])}
            for name, c in (("dev", rnd["dev"]), ("held-out test", rnd["test"])) if c]
    return {"fix": rnd["candidate"]["fix"], "instruction": rnd["candidate"]["instruction"],
            "targets": rnd["candidate"]["targets"], "causes": rnd["candidate"]["all_causes"],
            "accepted": rnd["accepted"], "reasons": rnd["reasons"], "rows": rows}
