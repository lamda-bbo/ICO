<div align="center">

# Adaptive Constrained Optimization for Neural Vehicle Routing

[![Journal](https://img.shields.io/badge/Journal-ACM%20TELO-173E46.svg)](https://dl.acm.org/journal/telo)
[![Python](https://img.shields.io/badge/Python-3.11%2B-2D6A8E.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-C04C36.svg)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-Required-3B8C7E.svg)](https://developer.nvidia.com/cuda-toolkit)

**Official implementation, pretrained checkpoints, and benchmark datasets for ICO (*ACM Transactions on Evolutionary Learning and Optimization*).**

[Overview](#-overview) • [Installation](#-installation) • [Quick Start](#-quick-start) • [Results](#-main-results) • [Citation](#-citation)

</div>

---

## 📖 Overview

Existing Lagrangian-based neural solvers for constrained Vehicle Routing Problems (VRPs) rely on a single **policy-level** Lagrange multiplier shared across all problem instances, overlooking the substantial variation in constraint hardness from one instance to another.

**ICO (Instance-level adaptive Constrained Optimization)** reformulates the Lagrangian dual by assigning each instance its own multiplier $\lambda_i$. To make instance-level optimization scalable across millions of training instances, ICO decouples policy learning from multiplier optimization via a **$\lambda$-conditioned policy** trained in two stages:

1. **Pre-training stage**: Samples random multipliers $\lambda_i \sim \mathcal{D}_\lambda$ to learn a continuous manifold of constraint-aware policies.
2. **Fine-tuning stage**: Iteratively updates instance-specific multipliers via constraint-violation feedback (Subgradient Ascent or PID Control) to align $\lambda_i$ with instance hardness.
3. **Adaptive inference**: At test time, ICO alternates between sampling solutions from $\pi_\theta(\cdot \mid \lambda_i, I_i)$ and updating $\lambda_i$ for each instance independently.

<p align="center">
  <img src="assets/framework.png" alt="Overview of the two-stage ICO training framework" width="90%">
</p>

### ✨ Highlights
- **Instance-level adaptability**: Assigns and adapts an individual multiplier $\lambda_i$ per instance during inference using Subgradient Ascent (`SG`) or `PID` control.
- **Strong feasibility & quality trade-off**: Significantly outperforms state-of-the-art single-$\lambda$ neural solvers (POMO + PIP) across **TSPTW**, **TSPDL**, and **CVRPTW** (limited-vehicle variant, denoted `VRPTWLV` in code and data paths), and achieves superior feasibility compared to strong OR solvers (LKH3, PyVRP) under aligned runtime budgets on TSPTW and TSPDL.
- **Self-contained reproduction bundle**: Includes pretrained checkpoints (with SHA-256 checksums in `checkpoints/manifest.json`), six fixed 10,000-instance test sets with full-budget LKH3 reference solutions, and one-command evaluation scripts.

---

## 📁 Repository Structure

```text
ICO/
├── assets/
│   └── framework.png           # Method overview figure
├── checkpoints/                # Pretrained ICO checkpoints (one per problem & scale)
│   ├── manifest.json           # Method, evaluation script, and SHA-256 mapping
│   ├── TSPTW50/ico_pid.pt
│   ├── TSPTW100/ico_sg.pt
│   ├── TSPDL50/ico_sg.pt
│   ├── TSPDL100/ico_sg.pt
│   ├── CVRPTW50/ico_pid.pt
│   └── CVRPTW100/ico_pid.pt
├── data/                       # Fixed 10,000-instance test sets & LKH3 references
│   ├── TSPTW/
│   ├── TSPDL/
│   └── VRPTWLV/                # Limited-vehicle CVRPTW datasets
├── scripts/                    # Per-benchmark evaluation scripts + test_all.sh
├── src/POMO-ICO/               # Policy architectures, constrained VRP envs, and Tester
├── results/                    # Output directory for redirected evaluation logs
├── REPRODUCTION.md             # Verified single-run reproduction check report
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

> **Hardware note:** A CUDA-capable NVIDIA GPU is required by the current POMO/ICO evaluation code. This release has been verified with **Python 3.11** and **PyTorch 2.x**.

```bash
git clone https://github.com/lamda-bbo/ICO.git
cd ICO

python -m venv .venv
source .venv/bin/activate

# Install PyTorch matching your local CUDA version if needed, then:
pip install -r requirements.txt
```

---

## 🚀 Quick Start

All evaluation scripts should be invoked from the repository root. Each script defaults to **10,000 test instances**, `SEED=2024`, **8-fold augmentation**, softmax sampling (`sample_size=1`), and **16 $\lambda$-update iterations**.

### Run Individual Benchmarks

```bash
# TSP with Time Windows (TSPTW)
./scripts/test_tsptw50_pid.sh
./scripts/test_tsptw100_sg.sh

# TSP with Draft Limits (TSPDL)
./scripts/test_tspdl50_sg.sh
./scripts/test_tspdl100_sg.sh

# CVRP with Time Windows & Limited Vehicles (CVRPTW / VRPTWLV)
./scripts/test_cvrptw50_pid.sh
./scripts/test_cvrptw100_pid.sh
```

### Run All Six Benchmarks Sequentially

```bash
./scripts/test_all.sh
```

### Customizing Runtime Options

You can override GPU selection, random seed, number of test instances, batch size (to fit smaller GPU memory without changing search budgets), or Python binary via environment variables—no script edits required:

```bash
GPU_ID=1 SEED=2025 EPISODES=1000 BATCH_SIZE=128 \
  ./scripts/test_cvrptw100_pid.sh
```

Set `PYTHON_BIN=/path/to/python` if your Python executable is not named `python`.

---

## 📊 Main Results

Five-run mean performance of the released ICO checkpoints on the six fixed 10,000-instance benchmarks (gaps are computed relative to full-budget LKH3 reference solutions; hypervolume reference points are $(10\%, 5\%)$ for TSPTW, $(10\%, 20\%)$ for TSPDL, and $(10\%, 40\%)$ for CVRPTW):

| Problem | Method | Update Rule | Inf. Rate (%) ↓ | Avg. Gap (%) ↓ | HV ↑ | Checkpoint | Script |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **TSPTW50** | ICO (PID control) | PID | **0.22** | **0.09** | **0.96** | `checkpoints/TSPTW50/ico_pid.pt` | `scripts/test_tsptw50_pid.sh` |
| **TSPTW100** | ICO (SG) | Subgradient | **1.43** | **0.14** | **0.83** | `checkpoints/TSPTW100/ico_sg.pt` | `scripts/test_tsptw100_sg.sh` |
| **TSPDL50** | ICO (SG) | Subgradient | **0.01** | **2.32** | **0.88** | `checkpoints/TSPDL50/ico_sg.pt` | `scripts/test_tspdl50_sg.sh` |
| **TSPDL100** | ICO (SG) | Subgradient | **0.89** | **9.23** | **0.49** | `checkpoints/TSPDL100/ico_sg.pt` | `scripts/test_tspdl100_sg.sh` |
| **CVRPTW50** | ICO (PID control) | PID | **1.01** | **23.23** | **0.38** | `checkpoints/CVRPTW50/ico_pid.pt` | `scripts/test_cvrptw50_pid.sh` |
| **CVRPTW100** | ICO (PID control) | PID | **0.18** | **20.77** | **0.47** | `checkpoints/CVRPTW100/ico_pid.pt` | `scripts/test_cvrptw100_pid.sh` |

> Minor numerical variations may occur across different CUDA / PyTorch versions. For a detailed verification log comparing a fresh end-to-end run against the reported five-run means, see [REPRODUCTION.md](REPRODUCTION.md).

---

## 📝 Citation

If you find this code, pretrained models, or datasets useful in your research, please consider citing our paper:

```bibtex
@article{gao2026ico,
  title   = {Adaptive Constrained Optimization for Neural Vehicle Routing},
  author  = {Chengrui Gao and Haopu Shang and Ke Xue and Yuyang Jiang and Jixiang Lu and Weiyong Yang and Chao Qian},
  journal = {ACM Transactions on Evolutionary Learning and Optimization (TELO)},
  year    = {2026}
}
```

---

## 🙏 Acknowledgments

- Our implementation builds upon [POMO](https://github.com/yd-kwon/POMO) and [PIP (Proactive Infeasibility Prevention)](https://github.com/jieyibi/PIP-constraint). We thank the authors for making their code publicly available.
- This work was supported by the Science and Technology Project of the State Grid Corporation of China (Key Technologies Research for AI-Based Dispatch Optimization of New-Type Power Systems, SGNR0000KJJS2504969).
