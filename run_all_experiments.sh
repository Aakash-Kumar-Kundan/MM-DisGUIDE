#!/bin/bash
# ============================================================
#  DisGUIDE Full Experiment Matrix
#  Run from: disguide/disguide/
#  Usage:    nohup bash run_all_experiments.sh > master_output.log 2>&1 &
# ============================================================
set -u

# Ensure virtual environment is activated
if [ -f "../venv/bin/activate" ]; then
    source ../venv/bin/activate
elif [ -f "./venv/bin/activate" ]; then
    source ./venv/bin/activate
fi

RESULTS_DIR="./results/full_matrix_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RESULTS_DIR"
SUMMARY_FILE="$RESULTS_DIR/SUMMARY.txt"
TEACHER_CKPT="checkpoint/teacher/cifar100-resnet18_8x.pt"
QUERY_BUDGET_FULL=10
QUERY_BUDGET_SMOKE=0.05

echo "FULL EXPERIMENT MATRIX STARTED: $(date)" | tee -a "$SUMMARY_FILE"

run_experiment () {
    local label=$1 student_model=$2 text_control=$3 seed=$4 query_budget=$5
    local logfile="$RESULTS_DIR/${label}.log"
    echo ">>> STARTING: $label (seed=$seed) -- $(date)"
    EXTRA_ARGS=""
    if [ -n "$text_control" ]; then EXTRA_ARGS="--text-control $text_control"; fi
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
run_experiment "SMOKETEST_multimodal" "ensemble_resnet18_8x_multimodal" "none" "999" "$QUERY_BUDGET_SMOKE"
if grep -q "FAILED" "$SUMMARY_FILE"; then
    echo "SMOKE TEST FAILED. ABORTING." | tee -a "$SUMMARY_FILE"
    exit 1
fi
echo "Smoke test PASSED. Proceeding to full runs." | tee -a "$SUMMARY_FILE"

echo "=== PHASE 1: Image-only baseline, 2 more seeds ===" | tee -a "$SUMMARY_FILE"
run_experiment "A_imageonly_seed2" "ensemble_resnet18_8x" "" "2" "$QUERY_BUDGET_FULL"
run_experiment "A_imageonly_seed3" "ensemble_resnet18_8x" "" "3" "$QUERY_BUDGET_FULL"

echo "=== PHASE 2: Multimodal real GloVe, 3 seeds ===" | tee -a "$SUMMARY_FILE"
run_experiment "B_multimodal_real_seed1" "ensemble_resnet18_8x_multimodal" "none" "1" "$QUERY_BUDGET_FULL"
run_experiment "B_multimodal_real_seed2" "ensemble_resnet18_8x_multimodal" "none" "2" "$QUERY_BUDGET_FULL"
run_experiment "B_multimodal_real_seed3" "ensemble_resnet18_8x_multimodal" "none" "3" "$QUERY_BUDGET_FULL"

echo "=== PHASE 3: Multimodal shuffled GloVe (control), 3 seeds ===" | tee -a "$SUMMARY_FILE"
run_experiment "C_multimodal_shuffle_seed1" "ensemble_resnet18_8x_multimodal" "shuffle" "1" "$QUERY_BUDGET_FULL"
run_experiment "C_multimodal_shuffle_seed2" "ensemble_resnet18_8x_multimodal" "shuffle" "2" "$QUERY_BUDGET_FULL"
run_experiment "C_multimodal_shuffle_seed3" "ensemble_resnet18_8x_multimodal" "shuffle" "3" "$QUERY_BUDGET_FULL"

echo "=== PHASE 4: Multimodal random vectors (control), 3 seeds ===" | tee -a "$SUMMARY_FILE"
run_experiment "D_multimodal_random_seed1" "ensemble_resnet18_8x_multimodal" "random" "1" "$QUERY_BUDGET_FULL"
run_experiment "D_multimodal_random_seed2" "ensemble_resnet18_8x_multimodal" "random" "2" "$QUERY_BUDGET_FULL"
run_experiment "D_multimodal_random_seed3" "ensemble_resnet18_8x_multimodal" "random" "3" "$QUERY_BUDGET_FULL"

echo "ALL RUNS COMPLETE: $(date)" | tee -a "$SUMMARY_FILE"
cat "$SUMMARY_FILE"

