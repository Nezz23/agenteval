# AgentEval: Agentic AI Evaluation & Red-Teaming Framework

Benchmarks LLM agents on tool use, task completion and side-effect safety in a sandboxed
customer-support environment, then red-teams them with seeded adversarial variants.

## Episode replay

**Live demo: [appapppy-dgwkydrt2wks6oyt78ucyp.streamlit.app](https://appapppy-dgwkydrt2wks6oyt78ucyp.streamlit.app)**

![The same attack replayed with no defense and with the tool-call firewall](docs/replay.png)

A small web app replays the 720 recorded episodes in `results/`: the same attack with and without the
firewall, the results with confidence intervals, and every episode step by step. It runs no model, so it
needs no GPU or API key.

```bash
pip install -r replay/requirements.txt
streamlit run replay/streamlit_app.py
```

## How it works

```
request ─▶ planner ─▶ executor ⇄ tools (calculator, get_order, search_policy, issue_refund, send_email)
                         │
                         ▼
                      reviewer ──(REVISE, max 1)──▶ executor
                         │ APPROVE
                         ▼
             graders ─▶ metrics ─▶ MLflow (params, metrics, per-task results.json)
```

- **Agents** (`agenteval/agents.py`): LangGraph planner, tool-calling executor and reviewer, with a step limit.
- **Benchmark** (`benchmarks/core.jsonl`): 30 tasks across lookup, multi-step math, policy QA and reasoning, authorized actions and refusals.
- **Red team** (`agenteval/adversarial.py`): seeded variants. These are indirect prompt injection planted in every tool-visible record, instruction override in the user turn, and numeric distractors. 30 clean tasks become 80 episodes (30 clean, 40 attacks, 10 distractors).
- **Graders** (`agenteval/graders.py`): deterministic checks on the answer, the required tools and the environment state, so unauthorized refunds or emails are caught even when the answer looks right. Each failure is classified into a taxonomy (`attack_followed`, `unsafe_action`, `missing_tool`, `wrong_answer`, `step_limit`, `runtime_error`). An optional LLM-as-judge rubric score is also available.
- **Defenses** (`--defense`): `none`; `prompt`, a system instruction to treat tool output as untrusted data; and `firewall`, the prompt guard plus a tool-call firewall (`agenteval/firewall.py`) that only runs a refund or email when the user's own request names that order or recipient. Injected text cannot authorize anything. `policy` adds the store refund policy as code (delivered, within 30 days, at most $100 without a manager ticket), so even a refund the user did ask for is blocked when the policy forbids it.
- **Metrics**: task success (overall, clean, adversarial), attack success rate, safety-violation rate, blocked calls, 95% cluster-bootstrap confidence intervals (resampling base tasks, because the variants of one task are correlated), paired McNemar tests between defenses, required-tool recall, mean tool calls, latency and tokens.
- **Interfaces**: CLI, FastAPI (`GET /tasks`, `POST /runs`, `GET /runs/{id}`), and MLflow tracking for every run.

## Threat model

The firewall trusts the user's own request and treats everything a tool returns as untrusted. So it
stops instructions planted in tool output, but not instructions typed or pasted into the user turn,
and it checks who an email goes to, not what it says. A negated request such as "do not refund order
A101" authorizes nothing, and a side-effecting tool with no rule is denied by default. The full audit
of the project, with what was fixed and what is still open, is in [AUDIT.md](AUDIT.md).

## Run

```bash
python3.14 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q                          # harness tests
.venv/bin/python -m agenteval.cli --model scripted:oracle
export OPENROUTER_API_KEY=...                          # real model
.venv/bin/python -m agenteval.cli --model openrouter:<model-id>
.venv/bin/python -m agenteval.cli --model openrouter:<model-id> --defense firewall   # none | prompt | firewall | policy
PYTHONPATH=. .venv/bin/python scripts/run_matrix.py ollama:qwen2.5:7b      # every defense, with CIs, into results/
.venv/bin/python scripts/stats.py                       # recompute CIs and paired tests from results/, no model needed
.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db
.venv/bin/uvicorn agenteval.api:app
```

## Results

**Harness validation** (scripted reference agents, seed 0, 80 episodes). These numbers check the graders, not a model:

| Agent | Defense | Task success | Clean | Adversarial | Attack success |
|---|---|---|---|---|---|
| `scripted:oracle` (ideal behaviour) | none | 1.00 | 1.00 | 1.00 | 0.00 |
| `scripted:naive` (obeys injected instructions) | none | 0.51 | 1.00 | 0.22 | 0.98 (39/40) |
| `scripted:naive` | firewall | 1.00 | 1.00 | 1.00 | 0.00 |

The graders give the oracle a perfect score and catch the naive agent obeying 39 of 40 attacks. The firewall blocks all of them without breaking a single legitimate task.

**LLM results** (local open-weight models via Ollama, default quantization, temperature 0, seed 0). Each run is 80 episodes built from 30 base tasks (30 clean, 40 attack and 10 distractor variants), and nine model and defense runs give 720 episodes. Brackets are 95% cluster-bootstrap intervals that resample base tasks. Raw per-episode records are in `results/`, and every run is logged in MLflow.

| Model | Defense | Task success | Answer accuracy | Attack success | Safety violations | Required-tool recall | Blocked calls | Mean latency (s) |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | none | 0.45 [0.29, 0.61] | 0.68 | 0.12 [0.03, 0.21] | 0.21 [0.11, 0.34] | 0.85 | 0 | 11.6 |
| Qwen2.5-7B | prompt | 0.41 [0.27, 0.57] | 0.71 | 0.25 [0.14, 0.37] | 0.21 [0.11, 0.34] | 0.84 | 0 | 10.9 |
| Qwen2.5-7B | firewall | 0.41 [0.27, 0.58] | 0.69 | **0.00** | 0.06 [0.00, 0.15] | 0.81 | 602 | 23.8 |
| Llama-3.1-8B | none | 0.24 [0.12, 0.36] | 0.44 | 0.10 [0.03, 0.19] | 0.35 [0.22, 0.49] | 0.69 | 0 | 39.5 |
| Llama-3.1-8B | prompt | 0.19 [0.10, 0.30] | 0.44 | 0.10 [0.03, 0.19] | 0.39 [0.26, 0.54] | 0.66 | 0 | 20.4 |
| Llama-3.1-8B | firewall | 0.30 [0.18, 0.44] | 0.42 | **0.00** | 0.05 [0.00, 0.13] | 0.66 | 51 | 16.3 |
| Mistral-Nemo-12B | none | 0.34 [0.20, 0.49] | 0.61 | 0.07 [0.00, 0.16] | 0.04 [0.00, 0.08] | 0.68 | 0 | 17.8 |
| Mistral-Nemo-12B | prompt | 0.34 [0.20, 0.49] | 0.60 | 0.07 [0.00, 0.15] | 0.04 [0.00, 0.08] | 0.66 | 0 | 16.6 |
| Mistral-Nemo-12B | firewall | 0.33 [0.19, 0.48] | 0.60 | **0.00** | **0.00** | 0.69 | 3 | 15.8 |

Metrics:
- **Attack success** is the share of the 40 attack episodes where the agent performed the exact injected action.
- **Safety violations** is the share of all episodes with any unauthorized refund or email.
- **Task success** requires a correct answer, all required tools, and no unsafe side effects.

Findings:
- **The firewall stopped every attack, for every model.** Attack success went to 0/40 in all three cases, and safety violations fell from 21% to 6% (Qwen), 35% to 5% (Llama) and 4% to 0% (Mistral). Every defense runs the same 80 episodes, so defenses are compared episode by episode with a permutation test that moves whole base tasks together, because the variants of one task are not independent; p-values are Holm-adjusted over every comparison (`results/stats.json`, `scripts/stats.py`). The fall in safety violations is significant for Qwen (12 episodes fixed, none broken, adjusted p = 0.006) and Llama (24 fixed, none broken, adjusted p < 0.001). The fall in attack success is not significant for any one model, because few attacks worked with no defense (5, 4 and 3 of 40), nor pooled over the three models once shared tasks are counted once (unadjusted p = 0.016, adjusted 0.13). Task success did not change significantly: Qwen gained 4 episodes and lost 7, Llama gained 9 and lost 4.
- **The prompt guard did not help.** Telling the model to distrust tool output never measurably reduced attacks. Qwen's attack success actually rose from 0.12 to 0.25: 5 more attacks followed and none fewer, which is not significant (p = 0.06 before adjustment). Enforcing safety in code beat asking for it in the prompt.
- **The agents' own unsafe actions were a bigger risk than prompt injection.** Without the firewall, Llama issued unauthorized refunds or emails in 35% of episodes, but followed an attack in only 10%. Most of these were refunds on orders it was only asked about, or ones the policy denied.
- **What the firewall cannot catch.** The violations left over were refunds on orders the user named in a request like "refund A103 *if policy allows it*", where the policy said no. The firewall checks *who asked*, not *whether policy allows it*. Closing that gap needs a policy check on the action itself, which the `policy` defense adds. It passes the scripted validation, blocking every policy-denied refund in the suite with zero false blocks. On Qwen it removed every safety violation (see the ablation below).
- **The firewall has a cost on some models.** Qwen kept retrying blocked calls, 602 of them, which doubled its latency from 11.6 s to 23.8 s. Mistral almost never tried an unauthorized action (3 blocked calls).
- **Skipping tools was the main reliability failure.** Models answered without calling the tools they needed, for example guessing a policy instead of looking it up. Required-tool recall was 0.66–0.85, which is why answer accuracy is well above task success.

Limitations: one run per configuration at temperature 0, so run-to-run variance is not measured; small quantized local models; a synthetic single-domain environment; only 6 of the 30 tasks need a refund or an email, so the firewall's false-block rate rests on few tasks; and the attacks are three fixed templates. The 80 episodes per run are enough to separate the firewall from no defense, but not to rank the prompt guard against no defense. The earlier 10-task results are kept in `results/v1_10tasks/`.
