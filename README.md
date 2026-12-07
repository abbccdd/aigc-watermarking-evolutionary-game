# From Static Deterrence to Stable AIGC Governance: Statistical Efficiency Limits, Minimal Information Resources, and Joint Regulatory Design

Replication package (SymPy symbolic proofs, convex KKT solvers, GPU-accelerated `float64` Itô logit-SDE and DDE routines, `40,992` repeated empirical text/image watermark scores across `1,916` base items, cluster-bootstrap/minimax diagnostics, welfare-specification robustness replay, publication figures, and compiled main manuscript + supplementary material; pinned release **`v2.3.0`**) accompanying the paper by **Ziheng Gong** (Southeast University, Nanjing, China).

## Overview

This repository implements and verifies the four-population evolutionary game, two-stage signal–report enforcement chain, and minimal governance information resource framework:

1. **Static Feasibility & Zero-Delay Report-Feedback Instability (`v2/src/01_sympy_audit.py`, `v2/src/02_theory_e2_e4_xi_audit.py`):** Exact 6D-to-5D closure (`D = 0`) with transverse neutrality, static deterrence/due-process/cap frontiers, selective-bribery gradient reversal wedges, 2D/3D/5D zero-delay Jacobian instabilities within the closed 5D manifold, and bistable low-compliance lock-in on the invariant 2D face `(w=1, x_c=0, y=0)` under uniform signal suppression.
2. **Dual-Modality Empirical Watermark Scores & Cluster-Bootstrap Inference (`v2/src/03_watermark_roc_gpu.py`, `v2_2/src/10_cluster_bootstrap_and_minimax.py`):** `40,992` repeated detector scores across `1,916` independent base units (`416` prompts on `Qwen2.5-0.5B-Instruct` with `KGW`; `1,500` held-out `Flowers102` natural images with `Image-FFT` and `Image-CNN`) under paraphrasing, deletion, substitution, JPEG, blur, cropping, and composite attacks, with `B = 2,000` cluster-bootstrap `95%` confidence intervals and fixed-`N` minimax risk ladders.
3. **Statistical Efficiency Limits & Minimal Information Resources (`v2_2/src/t2_theory.py`, `v2_2/src/04_module3_resource_theory.py`):** Two-phase Cramér–Rao lower bounds (including boundary-degenerate local limits vs. fixed-`N` minimax bounds), finite-sample Hájek empty-review bias vs. without-replacement (WOR) Cauchy–Schwarz bounds, `R-Signal` complete-square budget decomposition, `R-Truth` perspective-convexified Neyman KKT allocations, and nested technology-switching frontiers.
4. **Filter–Control Coupling, Closed-Loop Benchmarks & Welfare Robustness (`v2_2/src/02_t2_gpu_empirical_closedloop.py`, `v2_2/src/11_welfare_robustness_replay.py`):** 3D honest-core filter damping vs. 4D shrinkage Hopf and unbiased long-memory instability at zero physical delay, paired `float64` Itô logit-SDE benchmarks demonstrating conditional MSE–welfare separation across `255,000` archived paths, and `13`-specification welfare-function robustness sensitivity.
5. **Nonlinear Delay Hopf & Global Sensitivity (`v2/src/04_phase2b_nonlinear_and_gsa.py`):** Supercritical and subcritical fractional-delay Hopf bifurcations, bimodal transient welfare, dual-compliance sign reversals, and five-scramble Sobol sensitivity indices (`102,400` designs).

## Repository Layout

```text
.
├── v2/
│   ├── src/        # Core symbolic proofs, 2D/3D/5D/6D & DDE solvers, empirical ROC pipeline
│   └── outputs/    # Empirical watermark scores (.npz), JSON certificates, baseline tables/figures
├── v2_2/
│   ├── src/        # CRLB/WOR, Module 3 KKT, CUDA logit-SDE, cluster bootstrap (10), robustness (11), audit (06)
│   ├── outputs/    # Verified JSON/NPZ outputs, Tables (incl. v2.2 Table 2 & robustness), main figures
│   └── paper/      # Main manuscript (main.tex/pdf), Supplementary Material (supplementary.tex/pdf), references.bib
├── requirements.txt
└── LICENSE
```

> **Note:** Earlier baselines are preserved under git tags `v1.2-archive` and `v2.2`. Large regenerable trajectory caches (`> 50 MB` `.npz`) and raw model checkpoints are excluded from git tracking and can be regenerated with the scripts below.

## Quick Reproduction (`v2.3.0`)

```bash
pip install -r requirements.txt

# 1. Symbolic verification & baseline theory (SymPy)
python v2/src/01_sympy_audit.py
python v2_2/src/t2_theory.py

# 2. Cluster bootstrap (B=2,000) & fixed-N minimax risk ladder
python v2_2/src/10_cluster_bootstrap_and_minimax.py

# 3. Minimal information resources, convex KKT, & sampled stability checks
python v2_2/src/04_module3_resource_theory.py

# 4. GPU-accelerated closed-loop logit-SDE benchmark, welfare robustness & figures (CUDA recommended)
python v2_2/src/02_t2_gpu_empirical_closedloop.py
python v2_2/src/11_welfare_robustness_replay.py
python v2_2/src/03_plot_t2_figures.py
python v2_2/src/05_plot_module3_figures.py

# 5. Static integrity audit & dual-PDF compilation (main.pdf + supplementary.pdf)
python v2_2/src/06_audit_manuscript_v2_2.py
cd v2_2/paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
pdflatex supplementary.tex && bibtex supplementary && pdflatex supplementary.tex && pdflatex supplementary.tex
```
