<div align="center">

# MM-DisGUIDE

### Multimodal, Hard-Label, Data-Free Knowledge Distillation

Exploring how semantic class representations can complement visual knowledge
when extracting a student model from a black-box teacher.

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10 or later">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.0 or later">
  <img src="https://img.shields.io/badge/Task-CIFAR--100-5B6ABF" alt="Task: CIFAR-100">
  <img src="https://img.shields.io/badge/Access-Hard%20labels-2E8B57" alt="Hard-label teacher access">
  <img src="https://img.shields.io/badge/Training-Data--free-6A5ACD" alt="Data-free student extraction">
</p>

[Overview](#overview) · [Results](#results) · [Setup](#setup) · [Experiments](#running-experiments) · [Project layout](#project-layout)

</div>

---

## Overview

**MM-DisGUIDE** investigates multimodal extensions to data-free model extraction. A generator creates synthetic inputs, a black-box teacher returns hard class labels, and an ensemble of student models learns from those queries. The multimodal experiments pair visual features with GloVe-derived class semantics and compare several ways of fusing the two.

The experiments progress from an unconstrained cross-attention baseline to class-identity-bound semantic prototypes and alternative fusion architectures. Results suggest that semantic capacity and fusion design strongly affect whether text representations help the student.

### At a glance

| | |
|---|---|
| **Dataset** | CIFAR-100 |
| **Teacher access** | Predicted class labels only |
| **Student training data** | Generator-produced synthetic inputs |
| **Semantic features** | GloVe class-name embeddings |
| **Fusion approaches** | Cross-attention, cosine prototypes, early fusion, gated fusion |

### Distillation workflow

```mermaid
flowchart LR
    Z["Random noise"] --> G["Generator"]
    G --> X["Synthetic inputs"]
    X --> T["Black-box teacher"]
    T -->|Hard labels| S["Student ensemble"]
    X --> S
    X --> R["Replay buffer"]
    T --> R
    R --> S
    E["GloVe class semantics"] -. "Multimodal experiments" .-> S
```

> **Constraint:** CIFAR-100 evaluation data is used for validation, not as student-training data. The teacher's logits, probabilities, and gradients are not used by the DisGUIDE student-training path.

## Results

The figures below summarize the experiments recorded in `results/`. Treat them as experiment-specific observations, not as a guarantee that every run or environment will reproduce the same accuracy.

### Prototype heads — CIFAR-100 accuracy

| Condition | k=10 · seed 1 | k=25 · seed 1 | k=25 · seed 2 | k=25 · mean | k=100 · seed 1 |
|---|---:|---:|---:|---:|---:|
| **Real GloVe** | 29.52% | 46.50% | 40.85% | 43.68% | **54.63%** |
| Shuffled GloVe | 34.94% | 43.52% | 43.57% | 43.55% | 52.38% |
| Random prototypes | 33.23% | 39.68% | 43.14% | 41.41% | **57.14%** |
| Learned, unfrozen control | — | 51.77% | — | — | — |

### Selected findings

- At **k=25**, the frozen prototype bottleneck underperformed the learned, unfrozen control.
- At **k=100**, real GloVe prototypes scored **2.25 percentage points** above shuffled GloVe in the recorded seed-1 run.
- Random prototypes scored **57.14%** in that k=100 run, so semantic prototypes did not outperform every control.
- In the k=25 fusion runs, early fusion reached **52.95%**; gated fusion reached **60.82%**. The recorded gate value was `g = 0.9998`, indicating that this run relied predominantly on visual features.
- The Phase 1 cross-attention summary reported 57.06% for image-only, 56.84% for real GloVe, 55.87% for shuffled GloVe, and 58.57% for random Gaussian features.

See [`results/`](results/) for run logs and experiment summaries.

## Setup

The experiment runners are shell scripts intended for **Linux**. A CUDA-capable NVIDIA GPU is recommended for the full training runs.

### Requirements

- Python 3.10 or later
- PyTorch 2.0 or later
- Packages listed in [`requirements.txt`](requirements.txt)

### Install

```bash
git clone https://github.com/KunalShrivastav98/MM_DisGuide.git
cd MM_DisGuide

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Data and checkpoint

- **CIFAR-100:** downloaded through `torchvision` into `data/` when needed.
- **GloVe:** `glove_utils.py` downloads and caches the configured GloVe embeddings on first use.
- **Teacher checkpoint:** place the teacher weights at `checkpoint/teacher/cifar100-resnet18_8x.pt`. Alternatively, train a teacher with:

  ```bash
  python train_teacher.py --dataset cifar100 --epochs 240 --batch-size 256 --lr 0.1
  ```

  The checkpoint is intentionally not included in the repository.

## Running experiments

For long runs, use `tmux` so jobs continue if your terminal disconnects. From the repository root:

```bash
chmod +x ./*.sh
```

| Experiment | Script |
|---|---|
| Phase 1 ablation matrix | `./run_all_experiments.sh` |
| Prototype pilot, k=10 | `./run_pilot_experiments.sh` |
| Prototype pilot, k=25 | `./run_pilot_k25_experiments.sh` |
| Prototype seed-2 confirmation | `./run_prototype_seed2.sh` |
| Prototype capacity test, k=100 | `./run_prototype_k100.sh` |
| Early-fusion strategy | `./run_earlyfusion_k25.sh` |
| Gated-fusion strategy | `./run_gatedfusion_k25.sh` |
| Run both fusion strategies | `./run_both_strategies_sequential.sh` |
| Configurable prototype matrix | `./run_full_prototype_matrix.sh` |
| Teacher training and distillation pipeline | `./run_full_pipeline.sh` |

Example:

```bash
tmux new -s disguide-k100
./run_prototype_k100.sh
```

Detach with `Ctrl+b`, then `d`. Run the scripts from the project root so their relative paths resolve correctly.

## Project layout

| Path | Purpose |
|---|---|
| [`network/`](network/) | Generator, visual backbones, and multimodal student architectures |
| [`cifar10_models/`](cifar10_models/) | Model architecture definitions used by the project |
| [`train.py`](train.py) | Generator/student training loop |
| [`train_teacher.py`](train_teacher.py) | Supervised teacher training |
| [`teacher.py`](teacher.py) | Black-box teacher wrapper |
| [`glove_utils.py`](glove_utils.py) | GloVe download, caching, and text preprocessing |
| [`replay.py`](replay.py) | Experience replay buffer |
| [`results/`](results/) | Experiment logs and summaries |
| [`run_*.sh`](.) | Experiment and pipeline runners |

## Method constraints

1. **Hard-label queries:** the DisGUIDE training path uses teacher class predictions; it does not train against teacher logits or soft probabilities.
2. **Data-free student extraction:** synthetic generator outputs are used for querying the teacher and training students. CIFAR-100 evaluation data is used for validation.
3. **Semantic controls:** experiments compare real class-name embeddings with shuffled, random, and learned controls to distinguish semantic information from architecture and capacity effects.
