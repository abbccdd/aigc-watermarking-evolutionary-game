# Why Statically Feasible AIGC Governance Fails Dynamically: Statistical Efficiency Limits, Minimal Information Resources, and Joint Mechanism Design

Replication package (SymPy symbolic proofs, convex KKT solvers, GPU-accelerated `float64` Itô logit-SDE and DDE routines, `40,992` empirical text/image watermark scores, publication figures, and compiled manuscript) accompanying the paper by **Ziheng Gong** (Southeast University, Nanjing, China).

## Overview

This repository implements and verifies the four-population evolutionary game, two-stage signal–report enforcement chain, and minimal governance information resource framework:

1. **Static Feasibility & Zero-Delay Report-Feedback Instability (`v2/src/01_sympy_audit.py`, `v2/src/02_theory_e2_e4_xi_audit.py`):** Exact 6D-to-5D closure (`D = 0`), static deterrence/due-process/cap frontiers, selective-bribery gradient reversal wedges, 2D/3D/5D zero-delay Jacobian instabilities, and bistable low-compliance lock-in under uniform signal suppression.
2. **Dual-Modality Empirical Watermark Scores & Joint ROC Design (`v2/src/03_watermark_roc_gpu.py`, `v2/outputs/watermark_scores_empirical.npz`):** `40,992` item-level scores across LLM text (`KGW` on `Qwen2.5-0.5B-Instruct`) and natural images (`Image-FFT` and `Image-CNN` on `Flowers102`) under paraphrasing, deletion, substitution, JPEG, blur, cropping, and composite attacks.
3. **Statistical Efficiency Limits & Minimal Information Resources (`v2_2/src/t2_theory.py`, `v2_2/src/04_module3_resource_theory.py`):** Two-phase Cramér–Rao lower bounds, finite-sample Hájek empty-review bias vs. without-replacement (WOR) Cauchy–Schwarz bounds, `R-Signal` complete-square budget decomposition, `R-Truth` perspective-convexified Neyman KKT allocations, and nested technology-switching frontiers.
4. **Filter–Control Coupling & Equal-Budget Closed-Loop Benchmarks (`v2_2/src/02_t2_gpu_empirical_closedloop.py`, `v2_2/src/t2_closedloop.cu`):** 3D honest-core filter damping vs. 4D shrinkage Hopf and unbiased long-memory instability at zero physical delay, plus paired `float64` Itô logit-SDE benchmarks demonstrating MSE–welfare separation and pathwise deadweight decomposition across `255,000` archived paths.
5. **Nonlinear Delay Hopf & Global Sensitivity (`v2/src/04_phase2b_nonlinear_and_gsa.py`):** Supercritical and subcritical fractional-delay Hopf bifurcations, bimodal transient welfare, dual-compliance sign reversals, and five-scramble Sobol sensitivity indices (`102,400` designs).

## Repository Layout

```text
.
├── v2/
│   ├── src/        # Core symbolic proofs, 2D/3D/5D/6D & DDE solvers, empirical ROC pipeline
│   └── outputs/    # Empirical watermark scores (.npz), JSON certificates, Tables 2-3, baseline figures
├── v2_2/
│   ├── src/        # CRLB/WOR & Module 3 KKT solvers, CUDA logit-SDE benchmarks, plotting scripts
│   ├── outputs/    # Verified JSON/NPZ outputs, Tables 1, 4, 5, and main figures
│   └── paper/      # Manuscript source (main.tex, references.bib) and compiled main.pdf
├── requirements.txt
└── LICENSE
```

> **Note:** The earlier baseline replication package is preserved under git tag `v1.2-archive`. Large intermediate trajectory caches (`> 50 MB` `.npz`) and raw model checkpoints are excluded from git tracking and can be regenerated with the scripts below.

## Quick Reproduction

```bash
pip install -r requirements.txt

# 1. Symbolic verification & baseline theory (SymPy)
python v2/src/01_sympy_audit.py
python v2_2/src/t2_theory.py

# 2. Minimal information resources, convex KKT, & sampled stability checks
python v2_2/src/04_module3_resource_theory.py

# 3. GPU-accelerated closed-loop logit-SDE benchmark & figure generation (CUDA recommended)
python v2_2/src/02_t2_gpu_empirical_closedloop.py
python v2_2/src/03_plot_t2_figures.py
python v2_2/src/05_plot_module3_figures.py

# 4. Compile manuscript PDF
cd v2_2/paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
