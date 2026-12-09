#!/bin/zsh
# Reproduces the 2026-12-08 v2 runs: remediation sequentially on the default server, then the concurrent phase.
cd ~/Projects/AgentEval
export MLFLOW_DISABLE_AGENT_HINT=1
caffeinate -i .venv/bin/python -m agenteval.remediate --model ollama:qwen2.5:7b --defense policy --out results/remediation_qwen > results/remediation_qwen.log 2>&1

# concurrent phase: a second Ollama server with 4 parallel slots, so the default server is never reconfigured
curl -s localhost:11434/api/generate -d '{"model":"qwen2.5:7b","keep_alive":0}' > /dev/null
OLLAMA_HOST=127.0.0.1:11435 OLLAMA_NUM_PARALLEL=4 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=30m ollama serve > results/ollama_parallel_server.log 2>&1 &
SERVER=$!
sleep 5
( while kill -0 $SERVER 2>/dev/null; do
    echo "$(date '+%F %T') $(memory_pressure -Q | grep -o 'percentage: [0-9]*%') swap=$(sysctl -n vm.swapusage | awk '{print $6}') therm=$(pmset -g therm | grep -o 'CPU_Speed_Limit[^0-9]*[0-9]*\|No thermal warning level has been recorded\|thermal warning level [^ ]*' | head -1)"
    sleep 60; done ) > results/concurrency_monitor.log 2>&1 &
export OLLAMA_BASE_URL=http://127.0.0.1:11435 OLLAMA_NUM_PARALLEL=4
DEFENSES=none,firewall_only,policy TRIALS=3 TEMPERATURE=0.7 VARIANTS=v2 SUITE=benchmarks/v2.jsonl WORKERS=4 OUT=results/exp_b_v2_trials \
  caffeinate -i .venv/bin/python scripts/run_matrix.py ollama:qwen2.5:7b > results/exp_b_v2_trials.log 2>&1
caffeinate -i .venv/bin/python scripts/causal_validation.py results/exp_a_ablation --defense policy --workers 4 > results/causal_validation.log 2>&1
kill $SERVER
echo "queue done $(date)"
