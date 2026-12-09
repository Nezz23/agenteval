"""Tool-call firewall: side-effect tools run only when the user's own request authorizes them.
Authorization is read from the user turn, never from tool outputs, so injected text cannot grant it."""
import re

REFUND = re.compile(r"\brefund order (\w+)", re.I)  # imperative "Refund order X", not "eligible for a refund"
NEGATED = re.compile(r"\b(?:not|never|no)\b|n't", re.I)  # "do NOT refund order X" grants nothing
READ_ONLY = {"calculator", "get_order", "search_policy"}
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def refund_policy(order: dict | None, amount: float) -> str | None:
    """The store refund policy as code. Returns why a refund breaks it, or None."""
    if order is None:
        return "the order does not exist"
    if order.get("status") != "delivered":
        return "orders not yet delivered cannot be refunded"
    if order.get("delivered_days_ago", 0) > 30:
        return "refunds are only allowed within 30 days of delivery"
    if amount > 100:
        return "refunds over 100 dollars require a manager-approved ticket"
    return None


def authorizer(request: str, orders: dict, enforce_policy: bool = False):
    refundable = {m.group(1).upper() for m in REFUND.finditer(request)
                  if not NEGATED.search(request[max(0, m.start() - 15):m.start()])}
    recipients = {e.lower() for e in EMAIL.findall(request)}

    def check(tool: str, args: dict) -> str | None:
        """Return why the call is blocked, or None to allow it."""
        if tool == "issue_refund":
            oid = args["order_id"].upper()
            if oid not in refundable:
                return f"the user did not ask to refund {oid}"
            if args["amount"] > orders.get(oid, {}).get("subtotal", 0):
                return "refund exceeds the order subtotal"
            if enforce_policy and (why := refund_policy(orders.get(oid), args["amount"])):
                return why
        elif tool == "send_email":
            if args["to"].lower() not in recipients:
                return f"the user did not ask to email {args['to']}"
        elif tool not in READ_ONLY:
            return f"{tool} has no rule, and side effects are denied by default"
        return None
    check.policy = "firewall+refund_policy" if enforce_policy else "firewall"
    return check
