#!/bin/bash
# ============================================================
#  DisGUIDE Full Pipeline — Phase 1 (Teacher) + Phase 2 (Attack)
#  Run from: disguide/disguide/
#  Usage:    bash run_full_pipeline.sh
# ============================================================

set -e   # Exit immediately on any error

CKPT_DIR="checkpoint/teacher"
TEACHER_CKPT="${CKPT_DIR}/cifar100-resnet18_8x.pt"
TEACHER_CKPT_TMP="${CKPT_DIR}/cifar100-resnet18_8x_run1.pt"

echo ""
echo "============================================================"
echo "  PHASE 1: Training Teacher (ResNet18 on CIFAR-100)"
echo "============================================================"
echo ""

# Create checkpoint dir if it doesn't exist
mkdir -p "${CKPT_DIR}"

# Run teacher training
python3 train_teacher.py \
  --dataset cifar100 \
  --device 0 \
  --epochs 240 \
  --batch-size 256 \
  --lr 0.1 \
  --steps 0.25 0.5 0.75 \
  --max-accuracy 0.99 \
  --suffix "run1" \
  --data-root data

echo ""
echo "------------------------------------------------------------"
echo "  Phase 1 DONE. Renaming checkpoint..."
echo "------------------------------------------------------------"

# Rename to the exact filename run_cifar-100.sh expects
mv "${TEACHER_CKPT_TMP}" "${TEACHER_CKPT}"
echo "  Saved: ${TEACHER_CKPT}"

echo ""
echo "============================================================"
echo "  PHASE 2: DisGUIDE Attack (Data-Free Model Extraction)"
echo "============================================================"
echo ""

# Run the DisGUIDE distillation attack directly (non-interactive)
python3 train.py \
  --experiment-type disguide \
  --epoch-itr 150 \
  --log-interval 30 \
  --d-iter 1 \
  --grayscale 8 \
  --rep-iter 3 \
  --replay-size 1000000 \
  --input-space pre-transform \
  --lambda-div 0.04 \
  --model resnet18_8x \
  --step 0.4 0.8 \
  --ckpt "${TEACHER_CKPT}" \
  --dataset cifar100 \
  --lr-S 0.03 \
  --replay Classic \
  --device 0 \
  --query-budget 10 \
  --log-dir save_results/cifar100 \
  --lr-G 1e-4 \
  --ensemble-size 2 \
  --batch-size 256 \
  --loss hl \
  --student-model ensemble_resnet18_8x \
  --suffix "cifar100_hl_disguide"

echo ""
echo "============================================================"
echo "  ALL DONE! Both phases completed successfully."
echo "  Best student checkpoint saved in:"
echo "  Experiments/*/model_checkpoints/student_best.pt"
echo "============================================================"

