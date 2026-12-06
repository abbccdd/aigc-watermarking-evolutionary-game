# Dynamic Mechanism Design, Dual-Boundary Bifurcations, and Stochastic Evolutionary Game Analysis of AIGC Watermarking and Copyright Governance

Replication package (symbolic verification scripts, GPU-accelerated ODE/logit-SDE/DDE solvers, archived numerical metrics, LaTeX tables, and publication-grade figures) accompanying the manuscript by **Ziheng Gong** (Southeast University, Nanjing, China).

## Overview

This repository implements and verifies a four-party coupled evolutionary game model of AI-generated content (AIGC) watermarking and copyright governance among:
- **Regulators ($w$):** strict vs. lax supervision
- **AI Platforms ($x$):** composite provenance compliance vs. non-compliance
- **Creators ($y$):** active enforcement vs. passive tolerance
- **Third-Party Forensic Auditors ($z$):** objective auditing vs. collusion

Core analytical and computational components:
1. **Deterministic Dynamics & Global Face Stabilization (`src/01_verify_sympy.py`, `experiments/exp_revision_rigor/verify_theory_v12.py`):** Exact rational/multiprecision SymPy verification of 16 pure-strategy vertex instabilities, static nonlinear center first integral ($\dot{H}\equiv 0$), Hurwitz--Lyapunov stabilization, and separable nonlinear global Lyapunov stability on $\mathrm{relint}\,\mathcal{M}$ for $0 < k_p \le 80$.
2. **Vectorized Baseline ODE/SDE & Global Sobol Sensitivity (`src/02_sim_gpu_torch.py`, `src/03_plot_figures.py`):** Deterministic RK4 simulations, legacy clamped Euler--Maruyama sweeps, and $45{,}056$-run Saltelli--Sobol global sensitivity analysis (fixed seed `42`).
3. **Compliance-Cost Paradox & Anti-Collusion Surcharges (`experiments/exp_cost_paradox/run.py`):** General-gain center-manifold transcritical bifurcation at $C_p^{\text{crit}} = 172/15 \approx 11.4667$, infeasibility of linear slack feedback, and exact infimum $\gamma_a^{\inf} = (936 + 24\sqrt{21})/5 \approx 209.20$ for smooth symmetric and $C^1$ one-sided quadratic collusion surcharges.
4. **Enforcement-Delay Supercritical Hopf Bifurcation (`experiments/exp_delay_hopf/run.py`):** Closed-form critical delay curve $\tau_c(k_p)$, third-order harmonic-balance supercriticality proof ($\tau_2 = 0.8790, l = -4.3985 < 0$ at $k_p=20$), batched `float64` RK4 ring-buffer DDE simulations, and initial connected $(C_p, \tau)$ stability window up to the linear zero--Hopf intersection.
5. **Unclamped Itô Logit-SDE & Statistical Rigor Suite (`experiments/exp_revision_rigor/run_sde_rigor_gpu.py`, `plot_sde_rigor.py`):** Boundary-preserving `float64` Itô logit SDE integration without state projection, multi-horizon ($T \in \{10, 20, 40, 80\}$) bounded-moment verification, $M=4{,}096$ refined $90\%$ safety ceilings with Clopper--Pearson $95\%$ intervals, and coupled-Brownian time-step convergence checks.

## Repository Structure

```text
.
├── src/
│   ├── 01_verify_sympy.py              # Baseline symbolic proofs & Tables 1-3
│   ├── 02_sim_gpu_torch.py             # Baseline ODE/SDE & Saltelli-Sobol GPU runs
│   └── 03_plot_figures.py              # Baseline Figures 1-4, 6-8
├── experiments/
│   ├── exp_cost_paradox/               # Transcritical cost-floor bifurcation & Fig. 9
│   ├── exp_delay_hopf/                 # Delay Hopf bifurcation & Fig. 10
│   └── exp_revision_rigor/             # Extended proofs, unclamped logit-SDE & Figs. 5, 11
├── outputs/
│   ├── math_verified.json              # Verified symbolic baseline record
│   ├── metrics.json                    # Archived baseline simulation metrics
│   ├── tables/                         # LaTeX tables (tab1-tab4)
│   └── figures/                        # Publication-ready PDF (300 DPI) & PNG figures
├── requirements.txt
└── LICENSE
```

> **Note on large binary trajectory archives (`.npz`):** Intermediate `.npz` arrays are excluded from Git tracking via `.gitignore` to keep the repository lightweight; all `.npz` datasets can be regenerated deterministically (seed `42`) by running the commands below.

## Quickstart & Full Reproduction

```bash
# 1. Create environment and install dependencies (CUDA-enabled PyTorch recommended)
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Symbolic verification (baseline + extended v1.2 machine proofs)
python src/01_verify_sympy.py
python experiments/exp_revision_rigor/verify_theory_v12.py

# 3. Baseline simulations and figures
python src/02_sim_gpu_torch.py
python src/03_plot_figures.py

# 4. Dual-boundary bifurcation experiments (Figs. 9 and 10)
python experiments/exp_cost_paradox/run.py
python experiments/exp_delay_hopf/run.py

# 5. Unclamped float64 Itô logit-SDE verification suite (Figs. 5 and 11)
python experiments/exp_revision_rigor/run_sde_rigor_gpu.py
python experiments/exp_revision_rigor/plot_sde_rigor.py
```

All simulations run with fixed random seed `42` and execute on either CUDA GPUs (tested on NVIDIA GeForce RTX 5060 Ti with PyTorch 2.11 / CUDA 12.8, peak VRAM $< 600$ MiB) or CPU fallback.

## Contact & License

- **Author:** Ziheng Gong, Southeast University, Nanjing 211189, China (`gzh.veritas@gmail.com`)
- **License:** MIT License (see `LICENSE`).
