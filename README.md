# From Static Deterrence to Stable AIGC Governance: Statistical Efficiency Limits, Minimum Audit-Information Budgets, and Joint Regulatory Design

Replication package (SymPy symbolic proofs, convex KKT solvers, GPU-accelerated `float64` Itô logit-SDE and DDE routines, `40,992` repeated laboratory text and natural-image watermark scores across `1,916` base items, cluster-bootstrap/minimax diagnostics, welfare-specification robustness replay, publication figures, and compiled main manuscript + supplementary material) accompanying the paper by **Ziheng Gong** (School of Information Science and Engineering, Southeast University, Nanjing 211189, China; ORCID: [0009-0002-4612-5311](https://orcid.org/0009-0002-4612-5311)). All analytical code, verification scripts, and empirical datasets are pinned under release tag **`v2.3.0`**; the exact *Applied Mathematics and Computation* (AMC) submission manuscript (`elsarticle`, 60p main + 17p supplementary, 62 verified references) is archived verbatim under `v2_2/paper_amc/`.

## Overview

This repository implements and verifies the four-population evolutionary game, two-stage signal–report enforcement chain, and minimum audit-information budget framework:

1. **Static Feasibility & Zero-Delay Report-Feedback Instability (`v2/src/01_sympy_audit.py`, `v2/src/02_theory_e2_e4_xi_audit.py`):** Exact 6D-to-5D closure (`D = 0`) with transverse neutrality, static deterrence/due-process/cap frontiers, selective-suppression gradient reversal wedges, 2D/3D/5D zero-delay Jacobian instabilities within the 5D invariant manifold, and boundary bistability with low-compliance lock-in on the invariant 2D face `(w=1, x_c=0, y=0)` under uniform signal suppression.
2. **Laboratory Text & Natural-Image Watermark Stress Tests (`v2/src/03_watermark_roc_gpu.py`, `v2_2/src/10_cluster_bootstrap_and_minimax.py`):** `40,992` repeated detector scores across `1,916` independent base units (`416` prompts on `Qwen2.5-0.5B-Instruct` with `KGW`; `1,500` held-out `Flowers102` natural photographs with `Image-FFT` and `Image-CNN`) under paraphrasing, deletion, substitution, JPEG, blur, cropping, and composite attacks, with `B = 2,000` cluster-bootstrap `95%` confidence intervals and exact fixed-`N` two-point Bayes minimax lower-bound ladders.
3. **Statistical Efficiency Limits & Minimum Audit-Information Budgets (`v2_2/src/t2_theory.py`, `v2_2/src/04_module3_resource_theory.py`):** Two-phase Cramér–Rao lower bounds (separating boundary-degenerate local limits from fixed-`N` minimax risk), finite-sample Hájek empty-review bias vs. without-replacement (WOR) Cauchy–Schwarz bounds, `R-Signal` complete-square budget decomposition, `R-Truth` perspective-convexified Neyman KKT allocations, and nested verification-technology switching frontiers.
4. **Filter–Control Coupling, Closed-Loop Benchmarks & Welfare Robustness (`v2_2/src/02_t2_gpu_empirical_closedloop.py`, `v2_2/src/11_welfare_robustness_replay.py`, `v2_2/src/12_make_supp_tables_v23.py`):** 3D honest-core filter damping vs. 4D shrinkage Hopf and unbiased long-memory instability at zero physical delay, paired `float64` Itô logit-SDE benchmarks (`255,000` replayed paths across `51` finest-step method–cell pairs; `810,000` noisy joint-ROC paths across `36` paired comparisons), and `13`-specification welfare-function robustness checks.
5. **Nonlinear Delay Hopf & Global Sensitivity (`v2/src/04_phase2b_nonlinear_and_gsa.py`):** Supercritical and subcritical fractional-delay Hopf bifurcations, bimodal transient welfare, dual-compliance sign reversals, and five-scramble Sobol sensitivity indices (`102,400` designs).

## Laboratory Watermark Hyperparameters (`v2/src/03_watermark_roc_gpu.py`, `seed = 42`)

- **Text KGW (`Qwen/Qwen2.5-0.5B-Instruct`, FP16):** `416` prompts, `max_new_tokens=128`, `do_sample=True`, `top_p=0.9`, `top_k=50`, `temperature=0.85` (paraphrase `0.65`), green-list size `|V|/4`, logit bias `+2.0`, previous-token hash seed `(15485863 * prev) mod (2^64 - 1)`.
- **Image FFT (`Flowers102`, `128x128` RGB, `3,000` train / `1,500` test):** 2D orthogonal FFT annular ring `8 <= r <= 18`, key seed `1742`, `33.0 dB` PSNR energy cap (mean PSNR `33.2 dB`, SSIM `0.923`).
- **Image CNN (`Flowers102`):** 8-bit `8x8` tiled spatial carrier (`seed=2742`), 3-layer SiLU residual encoder/decoder + `8x8` correlation head, `AdamW(lr=0.002)`, `12` epochs, batch size `24`, `BCEWithLogits + 0.1 * null^2` over 5 differentiable noise layers (mean PSNR `33.1 dB`, SSIM `0.893`, bit accuracy `83.5%`).
- **Attacks:** Text `delete20/35`, `substitute20/35`, neural paraphrase (F1 `0.48`); Image `JPEG 70/50`, `crop75` (`96x96` bicubic resize), `blur_noise` (Gaussian radius `1.0` + `N(0, 3^2)`), `composite` (`85%` crop + `JPEG 65`), seeded via `SeedSequence([42, image_id])`.

## Repository Layout

```text
.
├── v2/
│   ├── src/        # Core symbolic proofs, 2D/3D/5D/6D & DDE solvers, empirical ROC pipeline
│   └── outputs/    # Empirical watermark scores (.npz), JSON certificates, baseline tables/figures
├── v2_2/
│   ├── src/        # CRLB/WOR, Module 3 KKT, CUDA logit-SDE, cluster bootstrap (10), robustness (11), tables (12), audit (06)
│   ├── outputs/    # Verified JSON/NPZ outputs, publication tables (incl. 36-comparison & robustness), main figures
│   ├── paper/      # Generic v2.3.0 baseline manuscript (main.tex/pdf, supplementary.tex/pdf, references.bib; 59 entries)
│   └── paper_amc/  # Final AMC submission manuscript (main_amc.tex/pdf, supplementary_amc.tex/pdf, references_amc.bib; 62 entries, elsarticle)
├── requirements.txt
└── LICENSE
```

> **Note:** Earlier baselines are preserved under git tag `v1.2-archive`. Large regenerable trajectory caches (`> 50 MB` `.npz`) and raw model checkpoints are excluded from git tracking and can be regenerated with the scripts below.

## Quick Reproduction (`v2.3.0`)

```bash
pip install -r requirements.txt

# 1. Symbolic verification & baseline theory (SymPy)
python v2/src/01_sympy_audit.py
python v2_2/src/t2_theory.py

# 2. Cluster bootstrap (B=2,000), fixed-N minimax ladder & supplementary tables
python v2_2/src/10_cluster_bootstrap_and_minimax.py
python v2_2/src/12_make_supp_tables_v23.py

# 3. Minimum audit-information budgets, convex KKT, & sampled stability checks
python v2_2/src/04_module3_resource_theory.py

# 4. GPU-accelerated closed-loop logit-SDE benchmark, welfare robustness & figures (CUDA recommended)
python v2_2/src/02_t2_gpu_empirical_closedloop.py
python v2_2/src/11_welfare_robustness_replay.py
python v2_2/src/07_plot_architecture_diagram.py
python v2_2/src/03_plot_t2_figures.py
python v2_2/src/05_plot_module3_figures.py

# 5. Static integrity audit & dual-PDF compilation (generic baseline & final AMC submission)
python v2_2/src/06_audit_manuscript_v2_2.py
cd v2_2/paper_amc
pdflatex main_amc.tex && bibtex main_amc && pdflatex main_amc.tex && pdflatex main_amc.tex
pdflatex supplementary_amc.tex && bibtex supplementary_amc && pdflatex supplementary_amc.tex && pdflatex supplementary_amc.tex
```
