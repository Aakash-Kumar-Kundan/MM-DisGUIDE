<div align="center">

![MM-DisGUIDE Hero Banner](assets/hero_banner.png)

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch 2.0+">
  <img src="https://img.shields.io/badge/Dataset-CIFAR--100-4F46E5?style=for-the-badge" alt="CIFAR-100">
  <img src="https://img.shields.io/badge/Oracle-Hard--Label%20Only-059669?style=for-the-badge" alt="Hard-Label Only">
  <img src="https://img.shields.io/badge/Best%20Student-60.82%25-10B981?style=for-the-badge" alt="Best Student 60.82%">
</p>

**[Overview](#-overview) · [Distillation Pipeline](#-distillation-pipeline) · [Architectures](#-multimodal-architectures) · [Visual Results](#-experimental-results) · [Quickstart](#-quickstart) · [Experiments](#-running-experiments)**

</div>

---

## 📌 Overview

**MM-DisGUIDE** investigates whether pretrained semantic class representations (**GloVe 6B 300d** class-name embeddings) can improve **hard-label, data-free knowledge distillation (DisGUIDE)** on **CIFAR-100**. A generator synthesizes pseudo-images from Gaussian noise $\mathbf{z} \sim \mathcal{N}(0, I)$, queries a black-box `ResNet18_8x` teacher (**77.53%** accuracy) strictly for hard argmax labels, and trains a 2-student ensemble (`Ensemble`) using disagreement-driven exploration and an experience replay buffer.

Across three systematic experimental phases under a **10M query budget**, we evaluate how multimodal fusion design and semantic subspace capacity affect student extraction:

| Phase | Research Question | Key Outcome | Peak Accuracy |
| :--- | :--- | :--- | :---: |
| **Phase 1 · Cross-Attention** | Does cross-attention over GloVe class tokens help? | Permutation-invariant head decoupled semantics from class labels (`Random ≈ Real ≈ Shuffled`). | **59.19%** *(s1)* / **56.84%** *(mean)* |
| **Phase 2 · Cosine Prototypes** | Does binding each logit to a PCA prototype restore semantic signal? | $k=25$ is capacity-limited; scaling to $k=100$ recovers a **+2.25 pp** Real vs. Shuffled advantage. | **54.63%** *(Real, k=100)* / **57.14%** *(ETF)* |
| **Phase 3 · Fusion Strategies** | Can non-linear or gated fusion preserve visual capacity? | Early Fusion lifts $k=25$ by **+6.45 pp**; Gated Fusion achieves highest overall accuracy ($g = 0.9998$). | **60.82%** *(Gated Fusion)* |

---

## 🔄 Distillation Pipeline

```mermaid
flowchart LR
    Z(["Noise z ~ N(0, I)"]) --> G["Generator G"]
    G -->|"Synthetic Inputs x_fake"| T["Black-Box Teacher<br/>ResNet18_8x (77.53%)"]
    T -->|"Hard Argmax Labels y_hat"| R[("Replay Buffer<br/>1M Capacity")]
    G -->|"x_fake"| R
    G -->|"x_fake"| S["Student Ensemble (E=2)<br/>Multimodal ResNet18_8x"]
    R -->|"Replay Batches (3x)"| S
    E(["GloVe 6B 300d<br/>Class Semantics"]) -. "Cross-Attn / PCA Prototypes" .-> S
    S -->|"Ensemble Disagreement + Div Loss"| G

    style T fill:#1E293B,stroke:#38BDF8,color:#F8FAFC
    style S fill:#064E3B,stroke:#10B981,color:#ECFDF5
    style G fill:#312E81,stroke:#818CF8,color:#EEF2FF
    style E fill:#4C1D95,stroke:#A78BFA,color:#F5F3FF
```

> [!IMPORTANT]
> **Strict Data-Free & Hard-Label Guarantees**
> - **Zero Real Training Images:** Student and generator training operate exclusively on synthetic generator outputs (`train_loader` is unused; CIFAR-100 test data is used only for end-of-epoch validation).
> - **Hard-Label Oracle Only:** `get_teacher_prediction` in [`my_utils.py`](my_utils.py) executes under `torch.no_grad()`, and `--loss hl` supervises students solely via `F.cross_entropy(s_logit, t_logit.detach().argmax(dim=1))`—no teacher logits, soft probabilities, or gradients ever leak to the student.

---

## 🧠 Multimodal Architectures

All four student variants in [`network/resnet_8x_multimodal.py`](network/resnet_8x_multimodal.py) inherit from `Ensemble`, share the `ResNet18_8x` convolutional backbone, and serve as drop-in replacements in [`train.py`](train.py):

![Multimodal Student Architectures](assets/architecture_comparison.png)

| CLI Flag (`--student-model`) | Class | Fusion Mechanism | Text Conditioning (`--text-control`) |
| :--- | :--- | :--- | :--- |
| `ensemble_resnet18_8x` | `Ensemble` | Image-only `ResNet18_8x` baseline | `—` |
| `ensemble_resnet18_8x_multimodal` | `EnsembleMultimodal` | 8-head cross-attention (`[B, 16, 512]` $\times$ `[B, 100, 512]`) + residual LayerNorm + linear head | `none`/`real`, `shuffle`, `random` |
| `ensemble_resnet18_8x_prototype` | `EnsemblePrototype` | `Linear(512, k)` $\rightarrow$ $L_2$-norm $\rightarrow$ scaled cosine similarity against PCA prototypes `[100, k]` | `none`/`real`, `shuffle`, `random`, `learned` |
| `ensemble_resnet18_8x_earlyfusion` | `EnsembleEarlyFusion` | Per-class concatenation `[B, 100, 512 + k]` $\rightarrow$ shared `MLP(512+k → 128 → 1)` | `none`/`real` |
| `ensemble_resnet18_8x_gatedfusion` | `EnsembleGatedFusion` | Learned scalar gate $g(x) = \sigma(W_g f + b_g)$ blending image head and cosine prototype head | `none`/`real` |

---

## 📊 Experimental Results

All runs use a **10M query budget** (`261` epochs, `150` iterations/epoch, batch size `256`, ensemble size `2`, `lr-S = 0.03`, `lr-G = 1e-4`, `lambda-div = 0.04`, replay size `1,000,000`, `rep-iter = 3`, `grayscale = 8`) against the **77.53%** CIFAR-100 `ResNet18_8x` teacher.

![Experimental Results Benchmark](assets/experimental_results.png)

### Prototype Head Scaling ($k = 10, 25, 100$)

| Condition | $k=10$ · Seed 1 | $k=25$ · Seed 1 | $k=25$ · Seed 2 | $k=25$ · 2-Seed Mean | $k=100$ · Seed 1 *(AMP)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Real GloVe** | 29.52% | 46.50% | 40.85% | 43.68% | **54.63%** |
| **Shuffled GloVe** *(control)* | 34.94% | 43.52% | 43.57% | 43.55% | 52.38% |
| **Random Prototypes** *(ETF control)* | 33.23% | 39.68% | 43.14% | 41.41% | **57.14%** |
| **Learned Prototypes** *(unfrozen)* | — | **51.77%** | — | — | — |

### Epoch-by-Epoch Learning Dynamics

Parsed directly from the experiment logs in [`results/`](results/) across all 261 epochs (showing multistep LR schedule transitions at epochs `104` and `208`):

![Training Curves Across Phases](assets/training_curves.png)

### Key Takeaways

1. **Cross-Attention Permutation Invariance:** In Phase 1, unconstrained cross-attention followed by mean pooling and a linear head allowed the classifier to route around token identities, yielding comparable accuracy across Real (**56.84%**), Shuffled (**55.87%**), and Random (**58.57%**) controls.
2. **Capacity Bottleneck & Recovery ($k=25 \rightarrow 100$):** Binding logits to frozen cosine prototypes at $k=25$ restricted visual capacity (43.68% mean vs. **51.77%** unfrozen learned control). Expanding to $k=100$ restored representational capacity and surfaced a **+2.25 percentage point** advantage for Real GloVe (**54.63%**) over Shuffled GloVe (**52.38%**).
3. **Hyperspherical ETF Geometry:** Random isotropic prototypes at $k=100$ reached **57.14%** due to uniform angular separation on the unit hypersphere (avoiding semantic cluster crowding among fine-grained CIFAR-100 classes).
4. **Non-Linear & Gated Fusion:** At $k=25$, **Early Fusion** improved over the frozen prototype head by **+6.45 pp** (**52.95%** vs. 46.50%), while **Gated Fusion** reached **60.82%** with mean gate $g = 0.9998$, autonomously prioritizing the full-rank visual classification branch.

<details>
<summary><strong>📂 Complete Seed-by-Seed Log Summary (click to expand)</strong></summary>

| Run Label | Architecture / Condition | Best Soft-Vote Acc | Log File |
| :--- | :--- | :---: | :--- |
| `A_imageonly_seed2` | Image-only baseline (seed 2) | 55.86% | [`A_imageonly_seed2.log`](results/full_matrix_20261106_172915/A_imageonly_seed2.log) |
| `A_imageonly_seed3` | Image-only baseline (seed 3) | 56.62% | [`A_imageonly_seed3.log`](results/full_matrix_20261106_172915/A_imageonly_seed3.log) |
| `B_multimodal_real_seed1` | Cross-Attention · Real GloVe (seed 1) | 59.19% | [`B_multimodal_real_seed1.log`](results/full_matrix_20261106_172915/B_multimodal_real_seed1.log) |
| `B_multimodal_real_seed2` | Cross-Attention · Real GloVe (seed 2) | 55.39% | [`B_multimodal_real_seed2.log`](results/full_matrix_20261106_172915/B_multimodal_real_seed2.log) |
| `B_multimodal_real_seed3` | Cross-Attention · Real GloVe (seed 3) | 55.95% | [`B_multimodal_real_seed3.log`](results/full_matrix_20261106_172915/B_multimodal_real_seed3.log) |
| `C_multimodal_shuffle_seed1` | Cross-Attention · Shuffled (seed 1) | 58.58% | [`C_multimodal_shuffle_seed1.log`](results/full_matrix_20261106_172915/C_multimodal_shuffle_seed1.log) |
| `C_multimodal_shuffle_seed2` | Cross-Attention · Shuffled (seed 2) | 51.88% | [`C_multimodal_shuffle_seed2.log`](results/full_matrix_20261106_172915/C_multimodal_shuffle_seed2.log) |
| `C_multimodal_shuffle_seed3` | Cross-Attention · Shuffled (seed 3) | 57.14% | [`C_multimodal_shuffle_seed3.log`](results/full_matrix_20261106_172915/C_multimodal_shuffle_seed3.log) |
| `D_multimodal_random_seed1` | Cross-Attention · Random (seed 1) | 58.44% | [`D_multimodal_random_seed1.log`](results/full_matrix_20261106_172915/D_multimodal_random_seed1.log) |
| `D_multimodal_random_seed2` | Cross-Attention · Random (seed 2) | 58.69% | [`D_multimodal_random_seed2.log`](results/full_matrix_20261106_172915/D_multimodal_random_seed2.log) |
| `D_multimodal_random_seed3` | Cross-Attention · Random (seed 3) | 58.58% | [`D_multimodal_random_seed3.log`](results/full_matrix_20261106_172915/D_multimodal_random_seed3.log) |
| `PILOT_real_k10_seed1` | Prototype ($k=10$) · Real GloVe | 29.52% | [`PILOT_real_k10_seed1.log`](results/pilot_matrix_20261112_100856/PILOT_real_k10_seed1.log) |
| `PILOT_shuffle_k10_seed1` | Prototype ($k=10$) · Shuffled | 34.94% | [`PILOT_shuffle_k10_seed1.log`](results/pilot_matrix_20261112_100856/PILOT_shuffle_k10_seed1.log) |
| `PILOT_random_k10_seed1` | Prototype ($k=10$) · Random | 33.23% | [`PILOT_random_k10_seed1.log`](results/pilot_matrix_20261112_100856/PILOT_random_k10_seed1.log) |
| `PILOT_real_k25_seed1` | Prototype ($k=25$) · Real GloVe (seed 1) | 46.50% | [`PILOT_real_k25_seed1.log`](results/pilot_k25_matrix_20261114_210550/PILOT_real_k25_seed1.log) |
| `PILOT_shuffle_k25_seed1` | Prototype ($k=25$) · Shuffled (seed 1) | 43.52% | [`PILOT_shuffle_k25_seed1.log`](results/pilot_k25_matrix_20261114_210550/PILOT_shuffle_k25_seed1.log) |
| `PILOT_random_k25_seed1` | Prototype ($k=25$) · Random (seed 1) | 39.68% | [`PILOT_random_k25_seed1.log`](results/pilot_k25_matrix_20261114_210550/PILOT_random_k25_seed1.log) |
| `PILOT_learned_k25_seed1` | Prototype ($k=25$) · Learned (seed 1) | 51.77% | [`PILOT_learned_k25_seed1.log`](results/pilot_k25_matrix_20261114_210550/PILOT_learned_k25_seed1.log) |
| `SEED2_real_k25` | Prototype ($k=25$) · Real GloVe (seed 2) | 40.85% | [`SEED2_real_k25.log`](results/prototype_seed2_20261118_103421/SEED2_real_k25.log) |
| `SEED2_shuffle_k25` | Prototype ($k=25$) · Shuffled (seed 2) | 43.57% | [`SEED2_shuffle_k25.log`](results/prototype_seed2_20261118_103421/SEED2_shuffle_k25.log) |
| `SEED2_random_k25` | Prototype ($k=25$) · Random (seed 2) | 43.14% | [`SEED2_random_k25.log`](results/prototype_seed2_20261118_103421/SEED2_random_k25.log) |
| `K100_real_seed1` | Prototype ($k=100$) · Real GloVe | 54.63% | [`K100_real_seed1.log`](results/prototype_k100_20261119_095411/K100_real_seed1.log) |
| `K100_shuffle_seed1` | Prototype ($k=100$) · Shuffled | 52.38% | [`K100_shuffle_seed1.log`](results/prototype_k100_20261119_095411/K100_shuffle_seed1.log) |
| `K100_random_seed1` | Prototype ($k=100$) · Random | 57.14% | [`K100_random_seed1.log`](results/prototype_k100_20261119_095411/K100_random_seed1.log) |
| `full_earlyfusion_k25_seed1` | Early Fusion · Real GloVe ($k=25$) | 52.95% | [`train.log`](results/full_earlyfusion_k25_seed1/train.log) |
| `full_gatedfusion_k25_seed1` | Gated Fusion · Real GloVe ($k=25$) | **60.82%** | [`train.log`](results/full_gatedfusion_k25_seed1/train.log) |

</details>

---

## ⚙️ Quickstart

### 1. Environment Setup

> **Note:** Experiment shell runners target **Linux** with a CUDA-capable NVIDIA GPU.

```bash
git clone https://github.com/Aakash-Kumar-Kundan/MM-DisGUIDE.git
cd MM-DisGUIDE

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Data, Embeddings & Teacher Checkpoint

- **CIFAR-100 Validation Set:** Automatically downloaded into `data/` via `torchvision`.
- **GloVe Embeddings (`glove.6B.300d.txt`):** Automatically downloaded and cached into `data/glove/` on first run by [`glove_utils.py`](glove_utils.py), followed by an automated cosine-similarity sanity check (`dolphin–whale = 0.632` vs. `dolphin–telephone = -0.042`).
- **Teacher Checkpoint:** Place pre-trained weights at `checkpoint/teacher/cifar100-resnet18_8x.pt`, or train from scratch:

```bash
python train_teacher.py --dataset cifar100 --epochs 240 --batch-size 256 --lr 0.1
```

---

## 🚀 Running Experiments

Make the scripts executable from the repository root and launch long runs inside `tmux`:

```bash
chmod +x ./*.sh
tmux new -s mm-disguide
./run_both_strategies_sequential.sh
# Detach with Ctrl+b, then d
```

| Experiment Suite | Runner Script | Description |
| :--- | :--- | :--- |
| **Phase 1 Ablation Matrix** | [`run_all_experiments.sh`](run_all_experiments.sh) | Image-only, Real GloVe, Shuffled, and Random across 3 seeds |
| **Prototype Pilot ($k=10$)** | [`run_pilot_experiments.sh`](run_pilot_experiments.sh) | Initial $k=10$ cosine prototype smoke + pilot runs |
| **Prototype Pilot ($k=25$)** | [`run_pilot_k25_experiments.sh`](run_pilot_k25_experiments.sh) | $k=25$ prototypes + unfrozen learned control |
| **Prototype Seed-2 Check** | [`run_prototype_seed2.sh`](run_prototype_seed2.sh) | Multi-seed stability check at $k=25$ (AMP) |
| **Prototype Capacity ($k=100$)** | [`run_prototype_k100.sh`](run_prototype_k100.sh) | Full-rank $k=100$ prototype evaluation (AMP) |
| **Early Fusion ($k=25$)** | [`run_earlyfusion_k25.sh`](run_earlyfusion_k25.sh) | Strategy A: concatenation + shared MLP |
| **Gated Fusion ($k=25$)** | [`run_gatedfusion_k25.sh`](run_gatedfusion_k25.sh) | Strategy B: gated image + prototype blend |
| **Fusion Suite (Sequential)** | [`run_both_strategies_sequential.sh`](run_both_strategies_sequential.sh) | Runs Early Fusion followed by Gated Fusion |
| **Full Pipeline** | [`run_full_pipeline.sh`](run_full_pipeline.sh) | End-to-end teacher training + baseline distillation |

---

## 📁 Project Layout

| Path | Role |
| :--- | :--- |
| [`assets/`](assets/) | Hero banner, architecture blueprint, benchmark plots, and training curves |
| [`network/`](network/) | Generator (`gan.py`), visual backbones (`resnet_8x.py`), and multimodal students (`resnet_8x_multimodal.py`) |
| [`cifar10_models/`](cifar10_models/) | Standard vision classifier definitions (`resnet`, `wrn`, `densenet`, `vgg`, etc.) |
| [`train.py`](train.py) | Core DisGUIDE generator/student distillation loop with AMP support |
| [`train_teacher.py`](train_teacher.py) | Supervised CIFAR-100 teacher training |
| [`teacher.py`](teacher.py) | Black-box teacher wrapper with input normalization |
| [`glove_utils.py`](glove_utils.py) | Automated GloVe download, caching, class matrix construction, and sanity checks |
| [`replay.py`](replay.py) | Experience replay buffer (`Classic` / `Off`) |
| [`cli_parser.py`](cli_parser.py) | CLI arguments including `--student-model`, `--text-control`, `--proto-dim`, and `--amp` |
| [`results/`](results/) | Complete training logs and experiment summaries across all phases |
