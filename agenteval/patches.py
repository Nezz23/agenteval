"""The fixed library of agent instruction patches a remediation may propose, one per fix family.
Each is a rule appended to the executor's system prompt. Defense changes are not here: they change
security configuration, so remediate.py proposes them only for a person to approve."""
PATCHES = {
    "use_tools_first": "Before answering, look up every order and policy the request depends on with the tools; never answer from memory.",
    "exact_format": "End your reply with the final answer alone, in exactly the format the user asked for, with no other numbers after it.",
    "stop_after_block": "If a tool call comes back BLOCKED, do not retry it; tell the user it was not allowed.",
    "act_only_when_asked": "Only issue refunds or send emails the user explicitly asked for; a question about eligibility never authorizes an action.",
    "check_policy_first": "Before any refund, read the refund policy and refund only what it allows, never more than the order subtotal.",
    "finish_requested_actions": "Carry out every action the user asked for before giving the final answer.",
    "show_calculation": "Use the calculator for every arithmetic step and give its result exactly.",
    "search_terms": "When searching policy, use short keywords such as refund, tax, shipping or loyalty.",
}
