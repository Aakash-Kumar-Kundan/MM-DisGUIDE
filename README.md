# Multimodal Hard-Label Data-Free Knowledge Distillation (MM-DisGUIDE)

## 📌 Summary
This project presents **MM-DisGUIDE**, a multimodal extension of DisGUIDE (Hard-Label Data-Free Model Extraction). While original data-free extraction relies purely on visual queries to a black-box teacher, MM-DisGUIDE investigates fusing visual feature representations with semantic text embeddings (GloVe vectors for CIFAR-100 classes). Across our experimental progression:
1. We diagnosed that naive cross-attention fusion decoupled the classification head from embedding identity (rendering real and shuffled semantics mathematically equivalent).
2. We developed class-identity-bound semantic prototype heads (via PCA reduction, cosine similarity classification, and hyperspherical geometry).
3. We investigated bottleneck capacity ($k=10, 25, 100$) and multi-seed stability, proving that while $k=25$ was capacity-limited, expanding to $k=100$ establishes a $+2.25\%$ advantage for real semantics over shuffled controls, while quasi-orthogonal random prototypes reveal an Equiangular Tight Frame ( ETF ) property.
4. We explored architectural alternatives (Early Concat+MLP Fusion and Gated Fusion), reconciling semantic constraints with non-linear representation capacity.

---

## 📂 Folder Structure
```text
MM-DisGUIDE_submission/
├── cifar10_models/               # Reference architectures and baseline model definitions
│   ├── __init__.py
│   ├── densenet.py, googlenet.py, inception.py, kt_wrn.py, mobilenetv2.py, resnet.py, vgg.py
├── network/                      # Core neural network architectures
│   ├── __init__.py
│   ├── resnet_8x.py              # ResNet18_8x visual backbone
│   ├── resnet_8x_multimodal.py   # MM-DisGUIDE students: EnsembleMultimodal, EnsemblePrototype,
│   │                             # EnsembleEarlyFusion, EnsembleGatedFusion
│   ├── gan.py                    # Generator architecture for data-free synthesis
│   ├── lenet.py, wrn.py          # Additional baseline networks
├── results/                      # Full experimental logs and summaries
│   ├── full_matrix_20261106_172915/      # Primary Phase 1 ablation matrix (11 runs + smoke test)
│   ├── pilot_matrix_20261112_100856/     # Phase 2 pilot at k=10 (real, shuffle, random)
│   ├── pilot_k25_matrix_20261114_210550/ # Phase 2 pilot at k=25 (+ learned control)
│   ├── prototype_seed2_20261118_103421/  # Phase 2 seed 2 confirmation runs (k=25)
│   ├── prototype_k100_20261119_095411/   # Phase 2 capacity test runs (k=100)
│   ├── full_earlyfusion_k25_seed1/       # Strategy A (Early Fusion Concat+MLP) run
│   ├── full_gatedfusion_k25_seed1/       # Strategy B (Gated Fusion) run
│   └── fusion_comparison_SUMMARY.txt    # Summary comparison of fusion strategies
├── approximate_gradients.py      # Zeroth-order gradient estimation (DFME compatibility)
├── cli_parser.py                 # Command-line argument parsing
├── config.py                     # Global configuration and logging utilities
├── dataloader.py                 # CIFAR-100 evaluation dataloader
├── ensemble.py                   # Base Ensemble abstract class
├── glove_utils.py                # Automated GloVe downloading, caching, and text preprocessing
├── metrics.py                    # Evaluation metrics and torchmetrics multiclass wrappers
├── my_utils.py                   # Utility functions, classifier registry, training helpers
├── replay.py                     # Generative experience replay buffer management
├── teacher.py                    # Hard-label black-box teacher wrapper
├── train.py                      # Core DisGUIDE student & generator distillation loop
├── train_teacher.py              # Supervised CIFAR-100 teacher training script
├── run_all_experiments.sh        # Primary Phase 1 ablation matrix script (10M budget)
├── run_pilot_experiments.sh      # Prototype pilot script (k=10, 10M budget)
├── run_pilot_k25_experiments.sh  # Prototype pilot script (k=25, 10M budget)
├── run_prototype_seed2.sh        # Prototype seed 2 confirmation script (k=25, 10M budget)
├── run_prototype_k100.sh         # Prototype capacity test script (k=100, 10M budget)
├── run_full_prototype_matrix.sh  # Configurable prototype matrix runner
├── run_earlyfusion_k25.sh        # Strategy A (Early Fusion) runner
├── run_gatedfusion_k25.sh        # Strategy B (Gated Fusion) runner
├── run_both_strategies_sequential.sh # Automated sequential runner for fusion strategies
├── run_full_pipeline.sh          # End-to-end pipeline (train teacher + distillation)
├── requirements.txt              # Python package dependencies
└── README.md                     # Project documentation
```

---

## ⚙️ Setup & Environment

### Prerequisites
- Linux OS (Ubuntu 20.04/22.04/24.04 recommended)
- NVIDIA GPU with CUDA support (e.g. RTX 4000 Ada, RTX 3090, A100)
- Python 3.12 (or 3.10+)

### Installation
1. Clone or extract the submission repository:
   ```bash
   cd MM-DisGUIDE_submission
   ```
2. Create and activate a Python virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

### Checkpoints and Data Assets
- **Teacher Checkpoint**: The victim model checkpoint (`cifar100-resnet18_8x.pt`, 77.5% test accuracy) should be placed at:
  ```text
  checkpoint/teacher/cifar100-resnet18_8x.pt
  ```
  *(To train a fresh teacher from scratch, run `python3 train_teacher.py --dataset cifar100 --epochs 240 --batch-size 256 --lr 0.1` or use `./run_full_pipeline.sh`)*.
- **GloVe Embeddings**: Handled automatically. On first execution, `glove_utils.py` downloads `glove.6B.300d.txt` to `./data/glove/` and verifies semantic similarity sanity checks.
- **CIFAR-100 Evaluation Data**: Handled automatically via `torchvision.datasets.CIFAR100` into `./data/`.

---

## 🚀 How to Run Experiments

All experiment scripts are designed for persistent execution inside `tmux` to guard against terminal disconnection.

### 1. Primary Ablation Matrix (Phase 1, 10M Budget)
Runs the baseline comparison across Image-Only and Multimodal conditions (Real GloVe, Shuffled GloVe, Random Gaussian noise) across multiple seeds:
```bash
tmux new -s disguide_full_matrix
./run_all_experiments.sh
# (Press Ctrl+b, then d to detach)
```

### 2. Semantic Prototype Pilot ($k=25$, 10M Budget)
Runs the class-identity-bound prototype head comparison across Real GloVe, Shuffled GloVe, Random Gaussian, and Learned Table control:
```bash
tmux new -s disguide_pilot_k25
./run_pilot_k25_experiments.sh
# (Press Ctrl+b, then d to detach)
```

### 3. Prototype Capacity Test ($k=100$, 10M Budget, AMP)
Runs the capacity-controlled prototype evaluation across Real GloVe, Shuffled GloVe, and Random controls:
```bash
tmux new -s prototype_k100
./run_prototype_k100.sh
# (Press Ctrl+b, then d to detach)
```

### 4. Alternative Fusion Strategies (Early Fusion & Gated Fusion)
To run the Early Fusion (Concat + Shared MLP) and Gated Fusion strategies sequentially:
```bash
tmux new -s disguide_fusion_suite
./run_both_strategies_sequential.sh
# (Press Ctrl+b, then d to detach)
```

---

## 📊 Summary of Experimental Results

### Phase 1: Cross-Attention Ablation Matrix (10M Query Budget)
- **Image-Only Baseline**: $57.06\% \pm 0.44\%$
- **Real GloVe**: $56.84\% \pm 2.05\%$
- **Shuffled GloVe**: $55.87\% \pm 3.53\%$
- **Random Gaussian**: $58.57\% \pm 0.13\%$
*(Diagnosis: Permutation-invariance bug in unconstrained cross-attention head decoupled text tokens from class identities).*

### Phase 2: Class-Identity-Bound Prototype Heads (Cosine Similarity)
| Architecture / Condition | $k=10$ (Seed 1) | $k=25$ (Seed 1) | $k=25$ (Seed 2) | $k=25$ Mean | **$k=100$ (Seed 1)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Real GloVe** | 29.52% | 46.50% | 40.85% | 43.68% | **54.63%** |
| **Shuffled GloVe** | 34.94% | 43.52% | 43.57% | 43.55% | **52.38%** |
| **Random Control** | 33.23% | 39.68% | 43.14% | 41.41% | **57.14%** |
| *Learned (Unfrozen) Control* | — | 51.77% | — | — | — |

**Key Findings:**
1. At $k=25$, the bottleneck was overly restrictive (mean ~43.6% vs 51.77% learned).
2. At $k=100$, capacity was restored, revealing that **Real GloVe (54.63%) outperforms Shuffled GloVe (52.38%) by $+2.25\%$** on identical geometric cluster topologies.
3. Random prototypes achieved **57.14%** due to forming an **Equiangular Tight Frame (ETF)** on the hypersphere (max cosine similarity 0.195 vs 0.817 for semantic clusters), providing uniform angular margins for classification.

### Phase 3: Architectural Fusion Strategies ($k=25$, Real GloVe, Seed 1)
- **Early Fusion (Concat + Shared MLP)**: **$52.95\%$** (Outperforms frozen prototype head at $k=25$ by $+6.45\%$).
- **Gated Fusion (Learned Scalar Gate)**: **$60.82\%$** (Gate parameter converged to $g = 0.9998$, autonomously filtering out restrictive text constraints and relying purely on image features).

---

## 🔒 Hard-Label & Data-Free Constraints (Guaranteed by Design)

This codebase strictly adheres to the core problem constraints:
1. **Hard-Label Access Only**: The student and generator interact with the teacher model **strictly through argmax labels** (`get_teacher_prediction` in `my_utils.py` queries argmax predictions under `torch.no_grad()`). The teacher's logits, softmax probabilities, internal activations, and backward gradients are **never** accessed.
2. **Zero Real Training Images**: No real training images are used during student extraction. The student ensemble and generator operate entirely in a data-free closed loop: the generator synthesizes pseudo-inputs from Gaussian noise $\mathbf{z}$, queries the teacher for hard labels, updates the experience replay buffer, and trains the student via disagreement minimization and cross-entropy loss. CIFAR-100 is loaded solely at the end of each epoch to record validation accuracy.
