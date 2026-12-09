#!/bin/zsh
# Experiments skipped on 2026-12-08 to finish the same evening. Each line is the exact configuration, ready to run.
cd "$(dirname "$0")/.."
export MLFLOW_DISABLE_AGENT_HINT=1

# 1. Check that today's Llama and Mistral weights reproduce their recorded v1 runs (the Qwen check passed 80/80).
.venv/bin/python scripts/comparability_check.py results/ollama_llama3.1_8b_none.json -n 12
.venv/bin/python scripts/comparability_check.py results/ollama_mistral-nemo_none.json -n 12

# 2. Firewall-only and policy arms for Llama and Mistral, with a same-session no-defense baseline (sequential, temperature 0).
DEFENSES=none,firewall_only,policy OUT=results/exp_a_ablation .venv/bin/python scripts/run_matrix.py ollama:llama3.1:8b ollama:mistral-nemo

# 3. v2 repeated trials (pass^k): k=3 at temperature 0.7, 4 episodes at once on a 4-slot server.
OLLAMA_HOST=127.0.0.1:11435 OLLAMA_NUM_PARALLEL=4 OLLAMA_MAX_LOADED_MODELS=1 ollama serve > results/ollama_parallel_server.log 2>&1 &
SERVER=$!; sleep 5
OLLAMA_BASE_URL=http://127.0.0.1:11435 OLLAMA_NUM_PARALLEL=4 DEFENSES=none,firewall_only,policy TRIALS=3 TEMPERATURE=0.7 \
  VARIANTS=v2 SUITE=benchmarks/v2.jsonl WORKERS=4 OUT=results/exp_b_v2_trials .venv/bin/python scripts/run_matrix.py ollama:qwen2.5:7b

# 4. Diagnosis validated by intervention on natural failures of all three models (needs step 2 for Llama and Mistral).
OLLAMA_BASE_URL=http://127.0.0.1:11435 .venv/bin/python scripts/causal_validation.py results/exp_a_ablation --defense policy --workers 4
kill $SERVER
