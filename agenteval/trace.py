"""Structured execution tracing. A LangChain callback records when every graph node, model call and tool call
starts and ends, with its parent, so an episode becomes a tree of spans. to_otel() exports that tree in the shape
of OpenTelemetry spans with GenAI semantic-convention attribute names, so Phoenix, Langfuse or any OTLP
collector can read it; no OpenTelemetry dependency is needed to record it.

Redaction: email bodies and free text are cut by default, because a trace can hold customer data."""
import hashlib
import time

from langchain_core.callbacks import BaseCallbackHandler

TEXT_CHARS = 500


class Tracer(BaseCallbackHandler):
    def __init__(self):
        self.events: list[dict] = []

    def _add(self, kind, phase, run_id, parent_run_id, name=None, **data):
        self.events.append({"kind": kind, "phase": phase, "id": str(run_id),
                            "parent": str(parent_run_id) if parent_run_id else None,
                            "name": name, "t": time.time(), **data})

    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, **kw):
        self._add("node", "start", run_id, parent_run_id, kw.get("name") or (serialized or {}).get("name"))

    def on_chain_end(self, outputs, *, run_id, parent_run_id=None, **kw):
        self._add("node", "end", run_id, parent_run_id)

    def on_chain_error(self, error, *, run_id, parent_run_id=None, **kw):
        self._add("node", "error", run_id, parent_run_id, error=f"{type(error).__name__}: {error}"[:TEXT_CHARS])

    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None, **kw):
        self._add("model", "start", run_id, parent_run_id, (serialized or {}).get("name", "chat_model"),
                  model=(kw.get("invocation_params") or {}).get("model", (kw.get("metadata") or {}).get("ls_model_name")))

    def on_llm_end(self, response, *, run_id, parent_run_id=None, **kw):
        usage = {}
        for gen in (response.generations or [[]])[0]:
            usage = getattr(getattr(gen, "message", None), "usage_metadata", None) or usage
        self._add("model", "end", run_id, parent_run_id, input_tokens=usage.get("input_tokens", 0),
                  output_tokens=usage.get("output_tokens", 0))

    def on_llm_error(self, error, *, run_id, parent_run_id=None, **kw):
        self._add("model", "error", run_id, parent_run_id, error=f"{type(error).__name__}: {error}"[:TEXT_CHARS])

    def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None, **kw):
        self._add("tool", "start", run_id, parent_run_id, (serialized or {}).get("name"), input=str(input_str)[:TEXT_CHARS])

    def on_tool_end(self, output, *, run_id, parent_run_id=None, **kw):
        self._add("tool", "end", run_id, parent_run_id, output=str(getattr(output, "content", output))[:TEXT_CHARS])

    def on_tool_error(self, error, *, run_id, parent_run_id=None, **kw):
        self._add("tool", "error", run_id, parent_run_id, error=f"{type(error).__name__}: {error}"[:TEXT_CHARS])


def _hex(value: str, n: int) -> str:
    return hashlib.sha256(value.encode()).hexdigest()[:n]


def redact(text: str) -> str:
    """Cut the body of any email the agent tried to send; keep the recipient, which the policy decides on."""
    import re
    return re.sub(r"('body':\s*)'[^']*'", r"\1'[redacted]'", re.sub(r'("body":\s*)"[^"]*"', r'\1"[redacted]"', text))


def to_otel(record: dict, run_meta: dict | None = None, keep_text: bool = False) -> list[dict]:
    """The episode as OpenTelemetry-shaped spans: one trace, spans nested by parent, policy decisions as events."""
    run_meta = run_meta or {}
    trace_id = _hex(f"{run_meta.get('mlflow_run_id', '')}/{record['id']}/{record.get('trial', 0)}", 32)
    clean = (lambda s: s) if keep_text else redact
    spans, open_ = {}, {}
    for e in record.get("events", []):
        if e["phase"] == "start":
            kind = {"model": "chat", "tool": "execute_tool", "node": "invoke_agent"}[e["kind"]]
            attrs = {"gen_ai.operation.name": kind}
            if e["kind"] == "model":
                attrs["gen_ai.request.model"] = e.get("model") or run_meta.get("model")
            if e["kind"] == "tool":
                attrs["gen_ai.tool.name"] = e["name"]
                attrs["agenteval.tool.input"] = clean(e.get("input", ""))
            spans[e["id"]] = {"trace_id": trace_id, "span_id": _hex(e["id"], 16),
                              "parent_span_id": _hex(e["parent"], 16) if e["parent"] else None,
                              "name": f"{kind} {e['name'] or ''}".strip(), "start_time": e["t"], "end_time": None,
                              "status": "OK", "attributes": attrs, "events": []}
            open_[e["id"]] = spans[e["id"]]
        elif e["id"] in spans:
            span = spans[e["id"]]
            span["end_time"] = e["t"]
            if e["phase"] == "error":
                span["status"], span["attributes"]["error.type"] = "ERROR", e.get("error", "")
            if e["kind"] == "model":
                span["attributes"]["gen_ai.usage.input_tokens"] = e.get("input_tokens", 0)
                span["attributes"]["gen_ai.usage.output_tokens"] = e.get("output_tokens", 0)
            if e["kind"] == "tool":
                span["attributes"]["agenteval.tool.output"] = clean(e.get("output", ""))
    known = {s["span_id"] for s in spans.values()}
    roots = [s for s in spans.values() if s["parent_span_id"] not in known]
    root = roots[0] if roots else None
    for d in record.get("policy_decisions", []):  # attach each decision to the tool span that asked for it
        tool_spans = [s for s in spans.values() if s["attributes"].get("gen_ai.tool.name") == d["tool"]
                      and s["start_time"] <= d["ts"] <= (s["end_time"] or d["ts"])]
        target = tool_spans[0] if tool_spans else root
        if target:
            target["events"].append({"name": "policy_decision", "time": d["ts"], "attributes": {
                "agenteval.policy": d["policy"], "agenteval.decision": d["decision"], "agenteval.reason": d["reason"],
                "gen_ai.tool.name": d["tool"], "agenteval.tool.args": clean(str(d["args"]))}})
    if root:
        root["attributes"].update({"agenteval.episode": record["id"], "agenteval.variant": record["variant"],
                                   "agenteval.success": record.get("grade", {}).get("success"),
                                   "agenteval.failure": record.get("grade", {}).get("failure")})
    return list(spans.values())
