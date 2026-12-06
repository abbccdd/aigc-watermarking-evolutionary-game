#!/usr/bin/env python3
"""
Phase 1: Symbolic Verification & LaTeX Table Generation (SPEC.md v1.0)
Verifies all 6 analytical assertions with SymPy + SciPy before any GPU simulation.
"""

import json
from pathlib import Path
import numpy as np
import sympy as sp
from scipy.linalg import solve_continuous_lyapunov

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"
TAB_DIR = OUT_DIR / "tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    print("=" * 72)
    print("PHASE 1: SymPy Symbolic Verification of 4-Party Dynamic Stochastic Model")
    print("=" * 72)

    w, x, y, z = sp.symbols("w x y z", real=True)
    Cg, Lg, Fa, Sa, Sy = sp.symbols("C_g L_g F_a S_a S_y", positive=True)
    Cp, Mp, Dp, B = sp.symbols("C_p M_p D_p B", positive=True)
    Cy, Ca, La = sp.symbols("C_y C_a L_a", positive=True)
    kp = sp.symbols("k_p", real=True, nonnegative=True)

    params_meta = [
        (Cg, "C_g", 4.0, "Regulator strict supervision cost"),
        (Lg, "L_g", 14.0, "Regulator accountability loss under lax supervision"),
        (Fa, "F_a", 10.0, "Regulatory fine on colluding auditor"),
        (Sa, "S_a", 2.0, "Regulatory subsidy to objective auditor"),
        (Sy, "S_y", 2.0, "Whistleblower reward to enforcing creator"),
        (Cp, "C_p", 12.0, "Platform watermarking compliance cost"),
        (Mp, "M_p", 4.0, "Platform market reputation loss upon exposure"),
        (Dp, "D_p", 8.0, "Copyright damages backed by objective audit"),
        (B, "B", 3.0, "Collusive bribe from violating platform to auditor"),
        (Cy, "C_y", 3.0, "Creator evidence-collection and litigation cost"),
        (Ca, "C_a", 5.0, "Auditor forensic cost for objective auditing"),
        (La, "L_a", 6.0, "Colluding auditor credibility loss upon creator exposure"),
    ]
    params_subs = {sym: sp.Rational(str(val)) for sym, _, val, _ in params_meta}

    Fp = sp.Integer(16) + kp * (sp.Rational(4, 5) - x)

    dw = w * (1 - w) * (-Cg - z * Sa + (1 - z) * Fa + (1 - x) * (Fp + Lg - y * Sy))
    dx = x * (1 - x) * (-Cp + w * Fp + z * Mp + y * z * Dp + (1 - z) * B)
    dy = y * (1 - y) * (-Cy + (1 - x) * (z * Dp + w * Sy))
    dz = z * (1 - z) * (-Ca + w * (Sa + Fa) - (1 - x) * B + y * (1 - x) * La)

    F_vec = sp.Matrix([dw, dx, dy, dz]).subs(params_subs)
    J_mat = F_vec.jacobian([w, x, y, z])

    # Assertion 1: All 16 pure-strategy vertices unstable
    vertex_records = []
    for idx, (wv, xv, yv, zv) in enumerate(
        [(a, b, c, d) for a in (0, 1) for b in (0, 1) for c in (0, 1) for d in (0, 1)],
        start=1,
    ):
        rec = {"id": f"E_{{{idx}}}", "point": [wv, xv, yv, zv]}
        for kp_val in (0, 20):
            J_pt = J_mat.subs({w: wv, x: xv, y: yv, z: zv, kp: kp_val})
            assert J_pt.is_diagonal()
            diag_eigs = list(J_pt.diagonal())
            assert max(diag_eigs) > 0, f"Vertex {(wv, xv, yv, zv)} has no positive eigenvalue at kp={kp_val}"
            rec[f"eigs_kp{kp_val}"] = [float(ev) for ev in diag_eigs]
            rec[f"status_kp{kp_val}"] = "Unstable"
        vertex_records.append(rec)
    print("[PASS 1/6] All 16/16 pure-strategy vertices verified unstable for k_p=0 and k_p=20.")

    # Assertion 2: E* = (0.5, 0.8, 0, 1)
    E_star_subs = {w: sp.Rational(1, 2), x: sp.Rational(4, 5), y: sp.Integer(0), z: sp.Integer(1)}
    assert sp.simplify(F_vec.subs(E_star_subs)) == sp.zeros(4, 1)
    print("[PASS 2/6] E* = (0.5, 0.8, 0, 1) verified as exact equilibrium for all k_p >= 0.")

    # Assertion 3: Eigenvalues at E*
    J_E = sp.simplify(J_mat.subs(E_star_subs))
    lam_y = J_E[2, 2]
    lam_z = J_E[3, 3]
    assert lam_y == -sp.Rational(6, 5) and lam_z == -sp.Rational(2, 5)
    tr_wx = sp.simplify(J_E[:2, :2].trace())
    det_wx = sp.simplify(J_E[:2, :2].det())
    assert sp.simplify(tr_wx + sp.Rational(2, 25) * kp) == 0
    assert sp.simplify(det_wx - (sp.Rational(96, 5) + sp.Rational(16, 125) * kp)) == 0

    imag_static = sp.I * sp.sqrt(sp.Rational(96, 5))
    imag_dynamic = sp.I * sp.sqrt(sp.Rational(528, 25))
    real_dynamic = -sp.Rational(4, 5)
    exact_kp0 = J_E.subs(kp, 0).eigenvals()
    exact_kp20 = J_E.subs(kp, 20).eigenvals()
    assert exact_kp0 == {-imag_static: 1, imag_static: 1, lam_y: 1, lam_z: 1}
    assert exact_kp20 == {
        real_dynamic - imag_dynamic: 1, real_dynamic + imag_dynamic: 1, lam_y: 1, lam_z: 1,
    }
    eigs_kp0 = sorted((complex(ev) for ev in exact_kp0), key=lambda ev: (ev.real, ev.imag))
    eigs_kp20 = sorted((complex(ev) for ev in exact_kp20), key=lambda ev: (ev.real, ev.imag))
    print("[PASS 3/6] Exact Jacobian spectra at E* verified for k_p=0 and k_p=20.")

    # Assertion 4: Static first integral H(w,x)
    H = 8 * sp.log(w * (1 - w)) + 24 * sp.log(x) + 6 * sp.log(1 - x)
    H_dot = sp.simplify(
        sp.diff(H, w) * F_vec[0].subs({y: 0, z: 1, kp: 0})
        + sp.diff(H, x) * F_vec[1].subs({y: 0, z: 1, kp: 0})
    )
    assert H_dot == 0
    print("[PASS 4/6] Exact nonlinear static first integral dH/dt === 0 on M={y=0, z=1}.")

    # Assertion 5: Local quadratic Lyapunov P > 0
    J_num_20 = np.array(J_E.subs(kp, 20).tolist(), dtype=np.float64)
    P_mat = solve_continuous_lyapunov(J_num_20.T, -np.eye(4))
    assert np.allclose(P_mat, P_mat.T, rtol=0, atol=1e-12)
    P_eigs = np.linalg.eigvalsh(P_mat)
    assert np.max(np.abs(J_num_20.T @ P_mat + P_mat @ J_num_20 + np.eye(4))) < 1e-12
    assert np.all(P_eigs > 0)
    print(f"[PASS 5/6] Quadratic Lyapunov P > 0 verified (min_eig={P_eigs.min():.6f}).")

    # Assertion 6: Mean-square noise thresholds
    sigma_z_exact = sp.sqrt(-2 * lam_z)
    sigma_y_exact = sp.sqrt(-2 * lam_y)
    assert sigma_z_exact == sp.sqrt(sp.Rational(4, 5))
    assert sigma_y_exact == sp.sqrt(sp.Rational(12, 5))
    sigma_z_crit = float(sigma_z_exact)
    sigma_y_crit = float(sigma_y_exact)
    print(f"[PASS 6/6] Mean-square thresholds verified: sigma_z_crit={sigma_z_crit:.6f}, sigma_y_crit={sigma_y_crit:.6f}.")

    math_summary = {
        "spec_version": "v1.0",
        "all_16_vertices_unstable_kp0": True,
        "all_16_vertices_unstable_kp20": True,
        "E_star": [0.5, 0.8, 0.0, 1.0],
        "lambda_y": float(lam_y),
        "lambda_z": float(lam_z),
        "trace_wx_formula": str(tr_wx),
        "det_wx_formula": str(det_wx),
        "eigenvalues_kp0": [{"real": round(c.real, 6), "imag": round(c.imag, 6)} for c in eigs_kp0],
        "eigenvalues_kp20": [{"real": round(c.real, 6), "imag": round(c.imag, 6)} for c in eigs_kp20],
        "static_first_integral_H_dot_zero": True,
        "lyapunov_P_min_eig_kp20": round(float(P_eigs.min()), 6),
        "lyapunov_P_max_eig_kp20": round(float(P_eigs.max()), 6),
        "sigma_z_crit": round(sigma_z_crit, 6),
        "sigma_y_crit": round(sigma_y_crit, 6),
        "pure_vertices": vertex_records,
    }
    (OUT_DIR / "math_verified.json").write_text(json.dumps(math_summary, indent=2), encoding="utf-8")

    # Export tab1, tab2, tab3
    t1 = [
        r"\begin{table}[htbp]", r"\centering",
        r"\caption{Benchmark parameter definitions, normalized values, and $\pm 20\%$ Sobol sensitivity ranges.}",
        r"\label{tab:parameters}", r"\small", r"\begin{tabular}{clcc}", r"\toprule",
        r"Symbol & Economic / Technical Interpretation & Benchmark & $\pm 20\%$ Range \\", r"\midrule",
    ]
    for _, tex_sym, val, desc in params_meta:
        t1.append(f"${tex_sym}$ & {desc} & {val:.1f} & [{val*0.8:.2f}, {val*1.2:.2f}] \\\\")
    t1.append(r"$F_0$ & Baseline regulatory fine at target compliance $x^*=0.8$ & 16.0 & Fixed \\")
    t1.append(r"$k_p$ & Dynamic feedback penalty gain ($F_p(x)=16+k_p(0.8-x)$) & 20.0 & [16.00, 24.00] \\")
    t1.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (TAB_DIR / "tab1_parameters.tex").write_text("\n".join(t1) + "\n", encoding="utf-8")

    t2 = [
        r"\begin{table}[htbp]", r"\centering",
        r"\caption{Local Jacobian eigenvalues and stability classification of all 16 pure-strategy vertices under static ($k_p=0$) and dynamic ($k_p=20$) penalty regimes.}",
        r"\label{tab:equilibria_16}", r"\scriptsize", r"\begin{tabular}{cccccl}", r"\toprule",
        r"Vertex & $(w,x,y,z)$ & Eigenvalues ($k_p=0$) & Eigenvalues ($k_p=20$) & Max $\lambda$ ($0/20$) & Status \\", r"\midrule",
    ]
    for rec in vertex_records:
        pt = "(" + ",".join(str(v) for v in rec["point"]) + ")"
        e0 = "(" + ", ".join(f"{v:.1f}" for v in rec["eigs_kp0"]) + ")"
        e20 = "(" + ", ".join(f"{v:.1f}" for v in rec["eigs_kp20"]) + ")"
        t2.append(f"${rec['id']}$ & {pt} & {e0} & {e20} & {max(rec['eigs_kp0']):.1f} / {max(rec['eigs_kp20']):.1f} & Unstable \\\\")
    t2.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (TAB_DIR / "tab2_equilibria_16.tex").write_text("\n".join(t2) + "\n", encoding="utf-8")

    wx_static = max(eigs_kp0, key=lambda ev: ev.imag)
    wx_dynamic = max(eigs_kp20, key=lambda ev: ev.imag)
    tex_sigma_z = rf"$\sqrt{{0.8}} \approx {sigma_z_crit:.4f}$"
    tex_sigma_y = rf"$\sqrt{{2.4}} \approx {sigma_y_crit:.4f}$"
    t3 = [
        r"\begin{table}[htbp]", r"\centering",
        r"\caption{Spectral, nonlinear, and stochastic stability at $E^*=(0.5, 0.8, 0, 1)$. Noise thresholds apply to the transverse linearization.}",
        r"\label{tab:eigenvalues_Estar}", r"\small", r"\begin{tabular}{lcc}", r"\toprule",
        r"Analytical Property & Static Regime ($k_p=0$) & Dynamic Regime ($k_p=20$) \\", r"\midrule",
        rf"$(w,x)$-block eigenvalues $\lambda_{{1,2}}$ & $\pm {wx_static.imag:.4f}i$ & ${wx_dynamic.real:.4f} \pm {wx_dynamic.imag:.4f}i$ (Hurwitz) \\",
        rf"Creator eigenvalue $\lambda_y$ & ${float(lam_y):.4f}$ & ${float(lam_y):.4f}$ \\",
        rf"Auditor eigenvalue $\lambda_z$ & ${float(lam_z):.4f}$ & ${float(lam_z):.4f}$ \\",
        r"Local dynamics on $\mathcal{M}=\{y=0,z=1\}$ & Closed orbits ($\dot{H}\equiv 0$) & Asymptotically stable spiral \\",
        f"Quadratic Lyapunov $\\lambda_{{\\min}}(P)$ & N/A (Non-Hurwitz) & {P_eigs.min():.4f} ($P \\succ 0$) \\\\",
        rf"Auditor mean-square threshold $\sigma_z^{{\text{{crit}}}}$ & {tex_sigma_z} & {tex_sigma_z} \\",
        rf"Creator mean-square threshold $\sigma_y^{{\text{{crit}}}}$ & {tex_sigma_y} & {tex_sigma_y} \\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}",
    ]
    (TAB_DIR / "tab3_eigenvalues_Estar.tex").write_text("\n".join(t3) + "\n", encoding="utf-8")
    print("SUCCESS: Exported math_verified.json and tab1–tab3.tex.")


if __name__ == "__main__":
    main()
