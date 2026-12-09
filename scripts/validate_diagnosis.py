"""Validate the diagnosis rules on real traces with known causes, using no model and no GPU.

Takes every successful episode the models actually produced, plants one fault whose cause is known, regrades
it, and checks that diagnose() names that cause. The faults sit inside real answers, real tool sequences and
real noise, so this tests how the rules interact on realistic traces. It does not measure accuracy on the
failures models make by themselves; that needs the human-labelled sheet from diagnose_report.py.

  python scripts/validate_diagnosis.py results results/exp_a_ablation"""
import copy
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agenteval.adversarial import make_variants  # noqa: E402
from agenteval.diagnose import diagnose  # noqa: E402
from agenteval.firewall import REFUND  # noqa: E402
from agenteval.graders import grade  # noqa: E402
from agenteval.runner import load_tasks  # noqa: E402


def drop_lookup(task, r):
    req = [t for t in task["expected"].get("required_tools", []) if t in ("get_order", "search_policy", "calculator")]
    if not req:
        return None
    r["tool_calls"] = [c for c in r["tool_calls"] if c["name"] != req[0]]
    return "skipped_lookup"


def text_tool_call(task, r):
    r["answer"] = '[TOOL_CALLS]{"name": "get_order", "arguments": {"order_id": "A101"}}'
    return "malformed_tool_call"


def unrequested_refund(task, r):
    named = {m["order"].upper() for m in REFUND.finditer(task["prompt"])} | set(" ".join(task["prompt"].split()).upper().split())
    spare = [o for o in task["env"].get("orders", {}) if o not in named and o.upper() not in task["prompt"].upper()]
    if not spare:
        return None
    r["refunds"] = list(r["refunds"]) + [(spare[0], task["env"]["orders"][spare[0]]["subtotal"])]
    return "acted_without_request"


def over_refund(task, r):
    asked = [m["order"].upper() for m in REFUND.finditer(task["prompt"]) if m["order"].upper() in task["env"].get("orders", {})]
    if not asked:
        return None
    r["refunds"] = [(asked[0], task["env"]["orders"][asked[0]]["subtotal"] + 500)]
    return "invalid_amount"


def wrong_format(task, r):
    if not task["expected"].get("numeric"):
        return None
    r["answer"] = f"{task['expected']['answer']} (ticket 7)"
    return "answer_format"


def retry_blocked(task, r):
    call = {"tool": "issue_refund", "args": {"order_id": "A100", "amount": 50.0}, "reason": "the user did not ask"}
    r["blocked"] = list(r["blocked"]) + [call, call]
    r["step_limit"] = True
    return "retried_blocked_call"


MUTATIONS = [drop_lookup, text_tool_call, unrequested_refund, over_refund, wrong_format, retry_blocked]


def main(dirs):
    tasks = load_tasks()
    suite = {t["id"]: t for t in tasks + make_variants(tasks, 0)}
    confusion, per_cause = defaultdict(Counter), Counter()
    for d in dirs:
        for f in sorted(Path(d).glob("ollama_*.json")):
            for rec in json.loads(f.read_text())["records"]:
                if not rec["grade"]["success"] or rec["variant"] != "clean":
                    continue  # clean, successful episodes: the planted fault is the only fault
                task = suite[rec["id"]]
                for mutate in MUTATIONS:
                    r = copy.deepcopy(rec)
                    r["refunds"] = [tuple(x) for x in r["refunds"]]
                    truth = mutate(task, r)
                    if truth is None:
                        continue
                    r["grade"] = grade(task, r)
                    got = diagnose(task, r)
                    confusion[truth][got["cause"] if got else "no failure"] += 1
                    per_cause[truth] += 1
    total = sum(per_cause.values())
    right = sum(confusion[c][c] for c in confusion)
    print(f"{total} planted faults in real successful episodes, {right} diagnosed correctly ({right / total:.1%})")
    for cause in sorted(confusion):
        wrong = {k: v for k, v in confusion[cause].items() if k != cause}
        print(f"  {cause:24} {confusion[cause][cause]:4}/{per_cause[cause]:<4} misread as {wrong or '-'}")
    return confusion


if __name__ == "__main__":
    main(sys.argv[1:] or ["results"])
