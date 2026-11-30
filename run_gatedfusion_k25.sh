#!/bin/bash
# ============================================================
#  Strategy B: Gated Fusion (Image-Only + Prototype), k=25, seed=1, AMP
# ============================================================
set -u

if [ -f "../venv/bin/activate" ]; then
    source ../venv/bin/activate
elif [ -f "./venv/bin/activate" ]; then
    source ./venv/bin/activate
fi

RESULTS_DIR="./results/full_gatedfusion_k25_seed1"
mkdir -p "$RESULTS_DIR"
LOGFILE="$RESULTS_DIR/train.log"

echo "=== STARTING STRATEGY B (Gated Fusion, k=25, seed=1, AMP) ===" | tee "$LOGFILE"
python3 train.py \
    --experiment-type disguide --epoch-itr 150 --log-interval 30 --d-iter 1 \
    --grayscale 8 --rep-iter 3 --replay-size 1000000 --input-space pre-transform \
    --lambda-div 0.04 --model resnet18_8x --step 0.4 0.8 \
    --ckpt checkpoint/teacher/cifar100-resnet18_8x.pt \
    --dataset cifar100 --lr-S 0.03 --replay Classic --device 0 \
    --query-budget 10 --log-dir "$RESULTS_DIR" \
    --lr-G 1e-4 --ensemble-size 2 --batch-size 256 --loss hl --seed 1 \
    --student-model ensemble_resnet18_8x_gatedfusion \
    --proto-dim 25 --text-control none --amp 2>&1 | tee -a "$LOGFILE"

