#!/bin/bash
# ============================================================
#  DisGUIDE Semantic Prototype Head — Pilot Experiments (k=25)
#  Run from: disguide/disguide/
#  Usage:    ./run_pilot_k25_experiments.sh
# ============================================================
set -u

# Ensure virtual environment is activated
if [ -f "../venv/bin/activate" ]; then
    source ../venv/bin/activate
elif [ -f "./venv/bin/activate" ]; then
    source ./venv/bin/activate
fi

RESULTS_DIR="./results/pilot_k25_matrix_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RESULTS_DIR"
SUMMARY_FILE="$RESULTS_DIR/SUMMARY.txt"
TEACHER_CKPT="checkpoint/teacher/cifar100-resnet18_8x.pt"
QUERY_BUDGET_FULL=10
QUERY_BUDGET_SMOKE=0.05
PROTO_DIM=25

echo "PROTOTYPE PILOT MATRIX (k=$PROTO_DIM + LEARNED CONTROL) STARTED: $(date)" | tee -a "$SUMMARY_FILE"

run_experiment () {
    local label=$1 student_model=$2 text_control=$3 proto_dim=$4 seed=$5 query_budget=$6
    local logfile="$RESULTS_DIR/${label}.log"
    echo ">>> STARTING: $label (proto_dim=$proto_dim, text_control=$text_control, seed=$seed) -- $(date)"
    EXTRA_ARGS="--proto-dim $proto_dim"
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

echo "=== PHASE 0: SMOKE TEST ===" | tee -a "$SUMMARY_FILE"
run_experiment "SMOKETEST_prototype_k25" "ensemble_resnet18_8x_prototype" "none" "$PROTO_DIM" "999" "$QUERY_BUDGET_SMOKE"
if grep -q "FAILED" "$SUMMARY_FILE"; then
    echo "SMOKE TEST FAILED. ABORTING." | tee -a "$SUMMARY_FILE"
    exit 1
fi
echo "Smoke test PASSED. Proceeding to pilot runs." | tee -a "$SUMMARY_FILE"

echo "=== PHASE 1: PILOT RUNS (k=$PROTO_DIM, seed=1) ===" | tee -a "$SUMMARY_FILE"
run_experiment "PILOT_real_k25_seed1" "ensemble_resnet18_8x_prototype" "none" "$PROTO_DIM" "1" "$QUERY_BUDGET_FULL"
run_experiment "PILOT_shuffle_k25_seed1" "ensemble_resnet18_8x_prototype" "shuffle" "$PROTO_DIM" "1" "$QUERY_BUDGET_FULL"
run_experiment "PILOT_random_k25_seed1" "ensemble_resnet18_8x_prototype" "random" "$PROTO_DIM" "1" "$QUERY_BUDGET_FULL"
run_experiment "PILOT_learned_k25_seed1" "ensemble_resnet18_8x_prototype" "learned" "$PROTO_DIM" "1" "$QUERY_BUDGET_FULL"

echo "ALL PILOT RUNS COMPLETE: $(date)" | tee -a "$SUMMARY_FILE"
cat "$SUMMARY_FILE"
echo "" | tee -a "$SUMMARY_FILE"
cat << 'EOF' | tee -a "$SUMMARY_FILE"
Compare all four. If learned >> real/shuffle/random, the bottleneck itself isn't the problem -- freezing is. If learned is ALSO far below our original 55-58% range, the k=25 bottleneck itself is too restrictive regardless of what's in the table, and this whole prototype-head direction should be abandoned in favor of the original cross-attention architecture (reported honestly as: fusion helps a little, content doesn't matter, and we couldn't find a sound architecture where content matters without destroying overall accuracy).
EOF

