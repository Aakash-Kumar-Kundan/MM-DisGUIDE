#!/bin/bash
# ============================================================
#  Sequential Runner: Strategy A (Early Fusion) -> Strategy B (Gated Fusion)
#  Runs both sequentially with AMP, 10M query budget, k=25, seed=1
# ============================================================
set -u

if [ -f "../venv/bin/activate" ]; then
    source ../venv/bin/activate
elif [ -f "./venv/bin/activate" ]; then
    source ./venv/bin/activate
fi

SUMMARY_FILE="./results/fusion_comparison_SUMMARY.txt"
echo "=== FUSION STRATEGIES COMPARISON STARTED: $(date) ===" | tee "$SUMMARY_FILE"

# --- 1. RUN STRATEGY A (Early Fusion) ---
echo "" | tee -a "$SUMMARY_FILE"
echo ">>> [1/2] Starting Strategy A: Early Fusion (Concat + Shared MLP) at $(date)" | tee -a "$SUMMARY_FILE"
./run_earlyfusion_k25.sh
EXIT_A=$?
ACC_A=$(grep "Best Acc" ./results/full_earlyfusion_k25_seed1/train.log 2>/dev/null | tail -1)
echo "Strategy A Finished (exit=$EXIT_A) -> $ACC_A at $(date)" | tee -a "$SUMMARY_FILE"

# --- 2. RUN STRATEGY B (Gated Fusion) ---
echo "" | tee -a "$SUMMARY_FILE"
echo ">>> [2/2] Starting Strategy B: Gated Fusion (Image-Only + Prototype) at $(date)" | tee -a "$SUMMARY_FILE"
./run_gatedfusion_k25.sh
EXIT_B=$?
ACC_B=$(grep "Best Acc" ./results/full_gatedfusion_k25_seed1/train.log 2>/dev/null | tail -1)
GATE_B=$(grep "Mean Gate Value" ./results/full_gatedfusion_k25_seed1/train.log 2>/dev/null | tail -1)
echo "Strategy B Finished (exit=$EXIT_B) -> $ACC_B ($GATE_B) at $(date)" | tee -a "$SUMMARY_FILE"

echo "" | tee -a "$SUMMARY_FILE"
echo "=== ALL RUNS COMPLETED at $(date) ===" | tee -a "$SUMMARY_FILE"
cat "$SUMMARY_FILE"

