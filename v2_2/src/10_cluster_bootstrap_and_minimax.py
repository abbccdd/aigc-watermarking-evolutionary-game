"""Cluster bootstrap for empirical watermark scores and fixed-N minimax risk ladder."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import differential_evolution, minimize_scalar
from scipy.special import gammaln, xlogy
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
NPZ_PATH = ROOT.parent / "v2" / "outputs" / "watermark_scores_empirical.npz"
OUT_JSON = ROOT / "outputs" / "cluster_bootstrap_and_minimax.json"
OUT_TEX = ROOT / "outputs" / "tables" / "table2_empirical_watermarks_v22.tex"

COND_META = [
    ("kgw", "KGW", "clean", "Clean"),
    ("kgw", "KGW", "delete20", "Delete 20\\%"),
    ("kgw", "KGW", "delete35", "Delete 35\\%"),
    ("kgw", "KGW", "substitute20", "Replace 20\\%"),
    ("kgw", "KGW", "substitute35", "Replace 35\\%"),
    ("kgw", "KGW", "paraphrase", "Paraphrase"),
    ("fft", "Image FFT", "clean", "Clean"),
    ("fft", "Image FFT", "jpeg70", "JPEG 70"),
    ("fft", "Image FFT", "jpeg50", "JPEG 50"),
    ("fft", "Image FFT", "crop75", "Crop 75\\%"),
    ("fft", "Image FFT", "blur_noise", "Blur + noise"),
    ("fft", "Image FFT", "composite", "Composite"),
    ("cnn", "Image CNN", "clean", "Clean"),
    ("cnn", "Image CNN", "jpeg70", "JPEG 70"),
    ("cnn", "Image CNN", "jpeg50", "JPEG 50"),
    ("cnn", "Image CNN", "crop75", "Crop 75\\%"),
    ("cnn", "Image CNN", "blur_noise", "Blur + noise"),
    ("cnn", "Image CNN", "composite", "Composite"),
]


def auc_and_tpr(neg, pos, fpr_cap=0.01):
    n0, n1 = len(neg), len(pos)
    scores = np.concatenate([neg, pos])
    auc = float((rankdata(scores, method="average")[n0:].sum() - n1 * (n1 + 1) / 2.0) / (n0 * n1))
    cands = np.unique(scores)
    neg_s, pos_s = np.sort(neg), np.sort(pos)
    fprs = (n0 - np.searchsorted(neg_s, cands, side="left")) / n0
    tprs = (n1 - np.searchsorted(pos_s, cands, side="left")) / n1
    valid = fprs <= fpr_cap + 1e-12
    tpr = float(np.max(tprs[valid])) if np.any(valid) else 0.0
    fpr = float(np.max(fprs[valid & (tprs == tpr)])) if np.any(valid) else 0.0
    return auc, fpr * 100.0, tpr * 100.0


def run_cluster_bootstrap(z, B=2000, seed=42):
    rng = np.random.default_rng(seed)
    n_text, n_img = len(z["prompt"]), len(z["flowers_test_ids"])
    text_idx = rng.integers(0, n_text, size=(B, n_text))
    img_idx = rng.integers(0, n_img, size=(B, n_img))

    rows, pt_auc, pt_tpr, boot_auc, boot_tpr = [], {}, {}, {}, {}
    for det, det_lbl, cond, cond_lbl in COND_META:
        neg, pos = z[f"{det}__{cond}__negative"], z[f"{det}__{cond}__positive"]
        auc0, fpr0, tpr0 = auc_and_tpr(neg, pos)
        idx_mat = text_idx if det == "kgw" else img_idx
        aucs, tprs = np.empty(B), np.empty(B)
        for b in range(B):
            idx = idx_mat[b]
            aucs[b], _, tprs[b] = auc_and_tpr(neg[idx], pos[idx])
        key = f"{det}__{cond}"
        pt_auc[key], pt_tpr[key] = auc0, tpr0
        boot_auc[key], boot_tpr[key] = aucs, tprs
        rows.append(dict(
            detector=det, detector_label=det_lbl, condition=cond, condition_label=cond_lbl,
            n_clusters=int(n_text if det == "kgw" else n_img),
            auc=auc0, auc_ci95=[float(np.quantile(aucs, 0.025)), float(np.quantile(aucs, 0.975))],
            fpr_pct=fpr0, tpr_pct=tpr0,
            tpr_ci95=[float(np.quantile(tprs, 0.025)), float(np.quantile(tprs, 0.975))],
        ))

    def diff_ci(pt_a, pt_b, a, b):
        d = a - b
        return dict(point_diff=float(pt_a - pt_b), boot_mean=float(d.mean()),
                    ci95=[float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))])

    paired = {
        "kgw_clean_minus_paraphrase_auc": diff_ci(pt_auc["kgw__clean"], pt_auc["kgw__paraphrase"], boot_auc["kgw__clean"], boot_auc["kgw__paraphrase"]),
        "kgw_clean_minus_paraphrase_tpr": diff_ci(pt_tpr["kgw__clean"], pt_tpr["kgw__paraphrase"], boot_tpr["kgw__clean"], boot_tpr["kgw__paraphrase"]),
        "fft_clean_minus_crop75_auc": diff_ci(pt_auc["fft__clean"], pt_auc["fft__crop75"], boot_auc["fft__clean"], boot_auc["fft__crop75"]),
        "fft_clean_minus_composite_auc": diff_ci(pt_auc["fft__clean"], pt_auc["fft__composite"], boot_auc["fft__clean"], boot_auc["fft__composite"]),
        "cnn_clean_minus_crop75_auc": diff_ci(pt_auc["cnn__clean"], pt_auc["cnn__crop75"], boot_auc["cnn__clean"], boot_auc["cnn__crop75"]),
        "cnn_clean_minus_composite_auc": diff_ci(pt_auc["cnn__clean"], pt_auc["cnn__composite"], boot_auc["cnn__clean"], boot_auc["cnn__composite"]),
        "fft_minus_cnn_crop75_auc": diff_ci(pt_auc["fft__crop75"], pt_auc["cnn__crop75"], boot_auc["fft__crop75"], boot_auc["cnn__crop75"]),
        "fft_minus_cnn_composite_auc": diff_ci(pt_auc["fft__composite"], pt_auc["cnn__composite"], boot_auc["fft__composite"], boot_auc["cnn__composite"]),
        "fft_minus_cnn_composite_tpr": diff_ci(pt_tpr["fft__composite"], pt_tpr["cnn__composite"], boot_tpr["fft__composite"], boot_tpr["cnn__composite"]),
    }
    return dict(B=B, seed=seed, n_text_clusters=int(n_text), n_image_clusters=int(n_img),
                total_scores=40992, rows=rows, paired_contrasts=paired)


def minimax_ladder(p_grid=(0.12, 0.05, 0.02, 0.01, 0.005, 0.001, 0.0), N=32, a=0.98, b=0.12, hmax=0.9):
    counts = np.array([(i, j, k, N - i - j - k) for i in range(N + 1)
                       for j in range(N - i + 1) for k in range(N - i - j + 1)])
    constants = gammaln(N + 1) - gammaln(counts + 1).sum(axis=1)
    d = a - b
    def lhood(u, h, p):
        s, sup = b + d * u, a * h * u
        q = np.array([s - sup, p * sup, p * (1.0 - s), (1.0 - p) * (1.0 - s + sup)])
        return np.exp(constants + xlogy(counts, q).sum(axis=1))
    out = []
    for p in p_grid:
        def risk(pt):
            u0, u1, h0, h1 = pt
            L0, L1 = lhood(u0, h0, p), lhood(u1, h1, p)
            den = L0 + L1
            return float(0.5 * (u0 - u1) ** 2 * np.sum(np.divide(L0 * L1, den, out=np.zeros_like(den), where=den > 0)))
        opt = differential_evolution(lambda x: -risk(x), [(0., 1.), (0., 1.), (0., hmax), (0., hmax)],
                                     rng=np.random.default_rng(42), maxiter=100, popsize=8, tol=1e-7)
        upper_val, upper_w = None, None
        if p > 0.0:
            def r_up(w):
                sc = (1.0 - w) ** 2 / (N * d * d)
                c2 = w * w - sc * d * d
                c1 = sc * (d * (1.0 - 2.0 * b) + (1.0 / p - 1.0) * a * hmax) - w * w
                c0 = sc * b * (1.0 - b) + 0.25 * w * w
                cands = [0.0, 1.0] + ([float(np.clip(-c1 / (2.0 * c2), 0.0, 1.0))] if c2 < 0 else [])
                return max(c2 * u * u + c1 * u + c0 for u in cands)
            up = minimize_scalar(r_up, bounds=(0.0, 1.0), method="bounded")
            upper_val, upper_w = float(up.fun), float(up.x)
        # Empty-review prob P(M=0, L>0) at benchmark u=0.8, h=0.9
        u_ex, h_ex = 0.8, 0.9
        p_R_ex = b + d * u_ex - a * h_ex * u_ex
        p_m0 = float((1.0 - p * (1.0 - p_R_ex)) ** N - p_R_ex ** N)
        out.append(dict(p_rev=float(p), minimax_lower=risk(opt.x), minimax_upper=upper_val,
                        upper_shrink=upper_w, P_M0_Lgt0_at_u08=p_m0))
    return out


def write_table2_tex(boot):
    lines = [
        "\\begin{table}[tbp]", "\\centering",
        "\\caption{Empirical watermark detection under attack with cluster-bootstrap $95\\%$ confidence intervals ($B=2{,}000$ resamples by base text prompt or image).}",
        "\\label{tab:v2-watermarks}", "\\footnotesize", "\\setlength{\\tabcolsep}{4.5pt}",
        "\\begin{tabular}{@{}llrrcc@{}}", "\\toprule",
        "Detector & Condition & $n_{\\mathrm{base}}$ & FPR (\\%) & AUC $[95\\%\\text{ CI}]$ & TPR (\\%) $[95\\%\\text{ CI}]$ \\\\",
        "\\midrule",
    ]
    for r in boot["rows"]:
        a_lo, a_hi = r["auc_ci95"]
        t_lo, t_hi = r["tpr_ci95"]
        lines.append(f"{r['detector_label']} & {r['condition_label']} & {r['n_clusters']} & {r['fpr_pct']:.2f} & "
                     f"{r['auc']:.4f} [{a_lo:.4f}, {a_hi:.4f}] & {r['tpr_pct']:.2f} [{t_lo:.2f}, {t_hi:.2f}] \\\\")
    lines.extend([
        "\\bottomrule", "\\end{tabular}", "\\par\\smallskip",
        "\\begin{minipage}{0.98\\linewidth}",
        "\\footnotesize Each row evaluates matched attacked positives and negatives on $n_{\\mathrm{base}}=416$ independent text prompts (KGW; $4{,}992$ repeated scores) or $n_{\\mathrm{base}}=1{,}500$ held-out \\texttt{Flowers102} natural images (FFT and CNN; $36{,}000$ repeated scores; $40{,}992$ total evaluations across $1{,}916$ independent base clusters). Cluster bootstrap resamples base items with replacement to preserve cross-attack and paired-modality dependence. Reported TPR maximizes empirical recall subject to $\\mathrm{FPR}\\le 1\\%$.",
        "\\end{minipage}", "\\end{table}",
    ])
    OUT_TEX.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    z = np.load(NPZ_PATH, allow_pickle=True)
    boot = run_cluster_bootstrap(z, B=2000, seed=42)
    ladder = minimax_ladder()
    write_table2_tex(boot)
    res = dict(cluster_bootstrap=boot, minimax_ladder=ladder)
    OUT_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("Wrote", OUT_JSON, "and", OUT_TEX)
    for row in ladder:
        print(f"p_rev={row['p_rev']:.3f} | lower={row['minimax_lower']:.6f} | upper={row['minimax_upper']} | P(M=0,L>0)={row['P_M0_Lgt0_at_u08']:.6f}")
    for k, v in boot["paired_contrasts"].items():
        print(f"{k}: pt={v['point_diff']:.4f} boot={v['boot_mean']:.4f} {v['ci95']}")
