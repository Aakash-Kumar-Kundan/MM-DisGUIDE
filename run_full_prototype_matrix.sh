#!/bin/bash
# ============================================================
#  DisGUIDE Semantic Prototype Head — Full Experiment Matrix
#  Run from: disguide/disguide/
#  Usage:    PROTO_DIM=10 ./run_full_prototype_matrix.sh
# ============================================================
set -u

# Configurable prototype dimension (default: 10)
PROTO_DIM="${PROTO_DIM:-10}"

# Ensure virtual environment is activated
if [ -f "../venv/bin/activate" ]; then
    source ../venv/bin/activate
elif [ -f "./venv/bin/activate" ]; then
    source ./venv/bin/activate
fi

RESULTS_DIR="./results/full_prototype_matrix_k${PROTO_DIM}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RESULTS_DIR"
SUMMARY_FILE="$RESULTS_DIR/SUMMARY.txt"
TEACHER_CKPT="checkpoint/teacher/cifar100-resnet18_8x.pt"
QUERY_BUDGET_FULL=10
QUERY_BUDGET_SMOKE=0.05

echo "FULL PROTOTYPE MATRIX STARTED (PROTO_DIM=${PROTO_DIM}): $(date)" | tee -a "$SUMMARY_FILE"

run_experiment () {
    local label=$1 student_model=$2 text_control=$3 proto_dim=$4 seed=$5 query_budget=$6
    local logfile="$RESULTS_DIR/${label}.log"
    echo ">>> STARTING: $label (proto_dim=$proto_dim, seed=$seed) -- $(date)"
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
run_experiment "SMOKETEST_prototype_k${PROTO_DIM}" "ensemble_resnet18_8x_prototype" "none" "$PROTO_DIM" "999" "$QUERY_BUDGET_SMOKE"
if grep -q "FAILED" "$SUMMARY_FILE"; then
    echo "SMOKE TEST FAILED. ABORTING." | tee -a "$SUMMARY_FILE"
    exit 1
fi
echo "Smoke test PASSED. Proceeding to full prototype runs." | tee -a "$SUMMARY_FILE"

echo "=== PHASE 1: Real GloVe Prototypes (3 seeds) ===" | tee -a "$SUMMARY_FILE"
run_experiment "P_real_k${PROTO_DIM}_seed1" "ensemble_resnet18_8x_prototype" "none" "$PROTO_DIM" "1" "$QUERY_BUDGET_FULL"
run_experiment "P_real_k${PROTO_DIM}_seed2" "ensemble_resnet18_8x_prototype" "none" "$PROTO_DIM" "2" "$QUERY_BUDGET_FULL"
run_experiment "P_real_k${PROTO_DIM}_seed3" "ensemble_resnet18_8x_prototype" "none" "$PROTO_DIM" "3" "$QUERY_BUDGET_FULL"

echo "=== PHASE 2: Shuffled GloVe Prototypes Control (3 seeds) ===" | tee -a "$SUMMARY_FILE"
run_experiment "P_shuffle_k${PROTO_DIM}_seed1" "ensemble_resnet18_8x_prototype" "shuffle" "$PROTO_DIM" "1" "$QUERY_BUDGET_FULL"
run_experiment "P_shuffle_k${PROTO_DIM}_seed2" "ensemble_resnet18_8x_prototype" "shuffle" "$PROTO_DIM" "2" "$QUERY_BUDGET_FULL"
run_experiment "P_shuffle_k${PROTO_DIM}_seed3" "ensemble_resnet18_8x_prototype" "shuffle" "$PROTO_DIM" "3" "$QUERY_BUDGET_FULL"

echo "=== PHASE 3: Random Gaussian Prototypes Control (3 seeds) ===" | tee -a "$SUMMARY_FILE"
run_experiment "P_random_k${PROTO_DIM}_seed1" "ensemble_resnet18_8x_prototype" "random" "$PROTO_DIM" "1" "$QUERY_BUDGET_FULL"
run_experiment "P_random_k${PROTO_DIM}_seed2" "ensemble_resnet18_8x_prototype" "random" "$PROTO_DIM" "2" "$QUERY_BUDGET_FULL"
run_experiment "P_random_k${PROTO_DIM}_seed3" "ensemble_resnet18_8x_prototype" "random" "$PROTO_DIM" "3" "$QUERY_BUDGET_FULL"

echo "ALL PROTOTYPE RUNS COMPLETE: $(date)" | tee -a "$SUMMARY_FILE"
cat "$SUMMARY_FILE"

