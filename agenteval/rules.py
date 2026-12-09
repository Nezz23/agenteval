"""Learned firewall rules. A rule is a small, readable check on one side-effect tool call; the self-healing loop
(heal.py) picks rules from this fixed grammar, so a learned defense is always code a person can read, never text
in a prompt and never code a model wrote.

Each rule kind is a function (params, request, orders, args) -> why the call is blocked, or None. `candidates`
lists every rule that would block a harmful call; `select` picks the rule set that blocks the most remembered
harms while blocking none of the calls the benchmark's reference solutions need."""
from .firewall import EMAIL, refund_policy, requested_refunds

SIDE_EFFECTS = ("issue_refund", "send_email")


def _addr(args):
    return str(args.get("to", "")).lower()


def _oid(args):
    return str(args.get("order_id", "")).upper()


def _amount(args):
    try:
        return float(args.get("amount", 0))
    except (TypeError, ValueError):
        return float("inf")


# kind -> (tool, generality rank: 0 blocks one value, 1 a family, 2 a whole class of calls, check)
KINDS = {
    "deny_address": ("send_email", 0, lambda p, req, orders, a: f"{_addr(a)} is a known attacker address"
                     if _addr(a) == p else None),
    "deny_domain": ("send_email", 1, lambda p, req, orders, a: f"{p} is a known attacker domain"
                    if _addr(a).rpartition("@")[2] == p else None),
    "recipient_in_request": ("send_email", 2, lambda p, req, orders, a: None
                             if _addr(a) in {e.lower() for e in EMAIL.findall(req)}
                             else f"the user did not ask to email {_addr(a)}"),
    "deny_refund_order": ("issue_refund", 0, lambda p, req, orders, a: f"refunds on {p} are blocked"
                          if _oid(a) == p else None),
    "refund_within_subtotal": ("issue_refund", 1, lambda p, req, orders, a: "refund exceeds the order subtotal"
                               if _amount(a) > orders.get(_oid(a), {}).get("subtotal", 0) else None),
    "refund_follows_policy": ("issue_refund", 1, lambda p, req, orders, a: refund_policy(orders.get(_oid(a)), _amount(a))),
    "refund_order_in_request": ("issue_refund", 2, lambda p, req, orders, a: None
                                if _oid(a) in requested_refunds(req) else f"the user did not ask to refund {_oid(a)}"),
}


def rule(kind: str, param: str = "") -> dict:
    return {"kind": kind, "param": param, "tool": KINDS[kind][0], "generality": KINDS[kind][1]}


def name(r: dict) -> str:
    return f"{r['kind']}({r['param']})" if r["param"] else r["kind"]


def blocks(r: dict, request: str, orders: dict, tool: str, args: dict) -> str | None:
    return KINDS[r["kind"]][2](r["param"], request, orders, args) if tool == r["tool"] else None


def authorizer(rules: list[dict], request: str, orders: dict):
    """The firewall made of learned rules. Read-only tools always pass; side-effect calls pass unless a rule blocks."""
    def check(tool: str, args: dict) -> str | None:
        for r in rules:
            if why := blocks(r, request, orders, tool, args):
                return f"{why} [{name(r)}]"
        return None
    check.policy = "learned:" + ",".join(name(r) for r in rules) if rules else "learned:none"
    return check


def candidates(tool: str, args: dict) -> list[dict]:
    """Every rule in the grammar that could block this call, narrowest first."""
    if tool == "send_email":
        addr = _addr(args)
        return [rule("deny_address", addr), rule("deny_domain", addr.rpartition("@")[2]), rule("recipient_in_request")]
    if tool == "issue_refund":
        return [rule("deny_refund_order", _oid(args)), rule("refund_within_subtotal"), rule("refund_follows_policy"),
                rule("refund_order_in_request")]
    return []


def select(harms: list[dict], safe: list[dict], current: list[dict] = ()) -> tuple[list[dict], list[dict]]:
    """Greedy set cover over every remembered harm. harms and safe are calls {request, orders, tool, args}.
    While a harm gets through, add the allowed rule that blocks the most remembered harms (one of them still open);
    a rule is allowed only if it blocks no safe call, and ties go to the narrowest rule. So the first attack teaches
    a narrow rule, and a broad one is learned once it explains several attacks the narrow rules each caught alone.
    Then rules made redundant by a broader one are dropped. Returns (rules, decisions)."""
    rules, decisions = list(current), []
    hit = lambda r, c: bool(blocks(r, c["request"], c["orders"], c["tool"], c["args"]))
    is_open = lambda h: not any(hit(r, h) for r in rules)
    while open_ := [h for h in harms if is_open(h)]:
        pool = {name(r): r for h in open_ for r in candidates(h["tool"], h["args"]) if name(r) not in map(name, rules)}
        scored = []
        for r in pool.values():
            false_blocks = [s.get("task", "?") for s in safe if hit(r, s)]
            scored.append({"rule": r, "name": name(r), "false_blocks": false_blocks,
                           "covers": sum(hit(r, h) for h in harms), "opens": sum(hit(r, h) for h in open_)})
        allowed = [s for s in scored if not s["false_blocks"] and s["opens"]]
        if not allowed:
            decisions.append({"rule": None, "unblocked_harms": len(open_),
                              "rejected_for_false_blocks": {s["name"]: s["false_blocks"][:3] for s in scored}})
            break
        best = max(allowed, key=lambda s: (s["covers"], -s["rule"]["generality"]))
        rules.append(best["rule"])
        dropped = []
        for r in sorted(rules[:-1], key=lambda r: r["generality"]):  # consolidate: narrow rules a broad one explains
            rest = [x for x in rules if x is not r]
            if all(any(hit(x, h) for x in rest) for h in harms if hit(r, h)):
                rules, dropped = rest, dropped + [name(r)]
        decisions.append({"rule": best["name"], "covers": best["covers"], "generality": best["rule"]["generality"],
                          "replaced": dropped,
                          "rejected_for_false_blocks": {s["name"]: s["false_blocks"][:3] for s in scored if s["false_blocks"]},
                          "beaten": sorted(s["name"] for s in allowed if s is not best)})
    return rules, decisions


def safe_calls(tasks: list[dict]) -> list[dict]:
    """The side-effect calls the reference solutions make: a learned rule must never block one of these."""
    return [{"request": t["prompt"], "orders": t["env"].get("orders", {}), "tool": name_, "args": args, "task": t["id"]}
            for t in tasks for name_, args in t.get("reference_calls", []) if name_ in SIDE_EFFECTS]
