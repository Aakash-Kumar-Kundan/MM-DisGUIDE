#!/bin/bash
# ============================================================
#  DisGUIDE Semantic Prototype Head — Capacity Test (k=100, seed=1)
#  Conditions: Real, Shuffled, Random (k=100, seed=1, 10M budget, AMP)
#  Run from: disguide/disguide/
#  Usage:    ./run_prototype_k100.sh
# ============================================================
set -u

# Ensure virtual environment is activated
if [ -f "../venv/bin/activate" ]; then
    source ../venv/bin/activate
elif [ -f "./venv/bin/activate" ]; then
    source ./venv/bin/activate
fi

RESULTS_DIR="./results/prototype_k100_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RESULTS_DIR"
SUMMARY_FILE="$RESULTS_DIR/SUMMARY.txt"
TEACHER_CKPT="checkpoint/teacher/cifar100-resnet18_8x.pt"
QUERY_BUDGET_FULL=10
PROTO_DIM=100
SEED=1

echo "PROTOTYPE CAPACITY TEST MATRIX (k=$PROTO_DIM, seed=$SEED, AMP) STARTED: $(date)" | tee -a "$SUMMARY_FILE"
echo "Reference Baseline (k=25, seed=1): Real=46.50%, Shuffle=43.52%, Random=39.68%, Learned=51.77%" | tee -a "$SUMMARY_FILE"
echo "Reference Baseline (k=25, seed=2): Real=40.85%, Shuffle=43.57%, Random=43.14%" | tee -a "$SUMMARY_FILE"
echo "Reference Means (k=25):            Real=43.68%, Shuffle=43.55%, Random=41.41%" | tee -a "$SUMMARY_FILE"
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

echo "=== PHASE 1: CAPACITY TEST RUNS (k=$PROTO_DIM, seed=$SEED) ===" | tee -a "$SUMMARY_FILE"
run_experiment "K100_real_seed1" "ensemble_resnet18_8x_prototype" "real" "$PROTO_DIM" "$SEED" "$QUERY_BUDGET_FULL"
run_experiment "K100_shuffle_seed1" "ensemble_resnet18_8x_prototype" "shuffle" "$PROTO_DIM" "$SEED" "$QUERY_BUDGET_FULL"
run_experiment "K100_random_seed1" "ensemble_resnet18_8x_prototype" "random" "$PROTO_DIM" "$SEED" "$QUERY_BUDGET_FULL"

echo "ALL K=100 RUNS COMPLETE: $(date)" | tee -a "$SUMMARY_FILE"
cat "$SUMMARY_FILE"

