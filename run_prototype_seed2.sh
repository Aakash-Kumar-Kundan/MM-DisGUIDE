#!/bin/bash
# ============================================================
#  DisGUIDE Semantic Prototype Head — Seed 2 Confirmation Runs
#  Conditions: Real (none), Shuffled, Random (k=25, seed=2, 10M budget, AMP)
#  Run from: disguide/disguide/
#  Usage:    ./run_prototype_seed2.sh
# ============================================================
set -u

# Ensure virtual environment is activated
if [ -f "../venv/bin/activate" ]; then
    source ../venv/bin/activate
elif [ -f "./venv/bin/activate" ]; then
    source ./venv/bin/activate
fi

RESULTS_DIR="./results/prototype_seed2_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RESULTS_DIR"
SUMMARY_FILE="$RESULTS_DIR/SUMMARY.txt"
TEACHER_CKPT="checkpoint/teacher/cifar100-resnet18_8x.pt"
QUERY_BUDGET_FULL=10
PROTO_DIM=25
SEED=2

echo "PROTOTYPE CONFIRMATION MATRIX (k=$PROTO_DIM, seed=$SEED, AMP) STARTED: $(date)" | tee -a "$SUMMARY_FILE"
echo "Seed 1 Baseline Reference: Real=46.50%, Shuffle=43.52%, Random=39.68%" | tee -a "$SUMMARY_FILE"
echo "------------------------------------------------------------------" | tee -a "$SUMMARY_FILE"

run_experiment () {
    local label=$1 student_model=$2 text_control=$3 proto_dim=$4 seed=$5 query_budget=$6
    local logfile="$RESULTS_DIR/${label}.log"
    echo ">>> STARTING: $label (proto_dim=$proto_dim, text_control=$text_control, seed=$seed) -- $(date)"
    EXTRA_ARGS="--proto-dim $proto_dim --amp"
    if [ -n "$text_control" ]; then EXTRA_ARGS="$EXTRA_ARGS --text-control $text_control"; fi
    python3 train.py \
        --experiment-type disguide --epoch-itr 150 --log-interval 30 --d-iter 1 \
        --grayscale 8 --rep-iter 3 --replay-size 1000000 --input-space pre-transform \
        --lambda-div 0.04 --model resnet18_8x --step 0.4 0.8 --ckpt "$TEACHER_CKPT" \
        --dataset cifar100 --lr-S 0.03 --replay Classic --device 0 \
        --query-budget "$query_budget" --log-dir "$RESULTS_DIR/logdir_${label}" \
        --lr-G 1e-4 --ensemble-size 2 --batch-size 256 --loss hl --seed "$seed" \
        --student-model "$student_model" $EXTRA_ARGS > "$logfile" 2>&1
    local exit_code=$?
    local final_acc
    final_acc=$(grep "Best Acc" "$logfile" | tail -1)
    if [ $exit_code -ne 0 ] || [ -z "$final_acc" ]; then
        echo "!!! $label FAILED (exit=$exit_code) -- check $logfile" | tee -a "$SUMMARY_FILE"
    else
        echo "$label -> $final_acc" | tee -a "$SUMMARY_FILE"
    fi
    echo "<<< FINISHED: $label -- $(date)"
}

echo "=== PHASE 1: SEED 2 RUNS (k=$PROTO_DIM, seed=$SEED) ===" | tee -a "$SUMMARY_FILE"
run_experiment "SEED2_real_k25" "ensemble_resnet18_8x_prototype" "real" "$PROTO_DIM" "$SEED" "$QUERY_BUDGET_FULL"
run_experiment "SEED2_shuffle_k25" "ensemble_resnet18_8x_prototype" "shuffle" "$PROTO_DIM" "$SEED" "$QUERY_BUDGET_FULL"
run_experiment "SEED2_random_k25" "ensemble_resnet18_8x_prototype" "random" "$PROTO_DIM" "$SEED" "$QUERY_BUDGET_FULL"

echo "ALL SEED 2 RUNS COMPLETE: $(date)" | tee -a "$SUMMARY_FILE"
cat "$SUMMARY_FILE"
echo "" | tee -a "$SUMMARY_FILE"
cat << 'EOF' | tee -a "$SUMMARY_FILE"
==================================================================
COMPARISON (Seed 1 vs Seed 2):
Condition | Seed 1 Acc | Seed 2 Acc | Delta / Consistency
------------------------------------------------------------------
Real      | 46.50%     | (see above)|
Shuffle   | 43.52%     | (see above)|
Random    | 39.68%     | (see above)|
==================================================================
If Seed 2 preserves Real > Shuffle > Random, semantic ordering is
robustly confirmed across seeds.
EOF

