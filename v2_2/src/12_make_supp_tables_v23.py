"""Generate v2.3 supplementary 36-comparison table and spacious Table 6 in v2_2/outputs/tables/."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P2_JSON = ROOT.parent / "v2" / "outputs" / "phase2b_nonlinear_gsa_results.json"
EMB_JSON = ROOT.parent / "v2" / "outputs" / "empirical_mechanism_bridge.json"
OUT_DIR = ROOT / "outputs" / "tables"

CASE_LBL = {
    "kgw__paraphrase__moderate": ("KGW", "Paraphrase (mod.)"),
    "kgw__paraphrase__severe": ("KGW", "Paraphrase (sev.)"),
    "cnn__composite__moderate": ("CNN", "Composite (mod.)"),
    "cnn__composite__severe": ("CNN", "Composite (sev.)"),
}
REG_LBL = {"fixed_honesty": "Fixed", "evolving_honesty": "Evolving"}
BENCH_LBL = {"FPR_1pct": r"Fixed $1\%$ FPR", "Youden": "Mixed Youden"}
CTRL_LBL = {"HT": "HT+RG", "EMA": "EMA", "report": "Raw report"}


def build_36_table(p2):
    st = p2["stochastic"]
    rows = []
    min_row = None
    for reg in ("fixed_honesty", "evolving_honesty"):
        for case, obj in st["runs"][reg]["0.00625"].items():
            det, sc = CASE_LBL[case]
            psg = obj["paired_social_gains"]
            for bi, bkey in enumerate(("FPR_1pct", "Youden")):
                for ci, ckey in enumerate(st["control_order"]):
                    mean, lo, hi = psg[bi][ci]
                    item = (det, sc, REG_LBL[reg], BENCH_LBL[bkey], CTRL_LBL[ckey], mean, lo, hi)
                    rows.append(item)
                    if min_row is None or lo < min_row[6]:
                        min_row = item
    assert len(rows) == 36 and all(r[6] > 0 for r in rows)

    lines = [
        r"\begingroup",
        r"\footnotesize",
        r"\renewcommand{\arraystretch}{0.99}",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{longtable}{@{}llllllr@{}}",
        r"\caption{Complete breakdown of the $36$ finest-step ($\Delta t=0.00625$) paired noisy joint-ROC welfare comparisons grouped by detector ($5{,}000$ CRN path pairs per row; $6\text{ scenarios}\times 3\text{ step sizes}\times 3\text{ policies}\times 3\text{ controllers}\times 5{,}000 = 810{,}000$ total paths).}\label{tab:s-36-joint-roc}\\",
        r"\toprule",
        r"Attack & Honesty & Baseline & Controller & Pairs & Mean $\Delta J$ & Conditional 95\% CI \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"Attack & Honesty & Baseline & Controller & Pairs & Mean $\Delta J$ & Conditional 95\% CI \\",
        r"\midrule",
        r"\endhead",
        r"\midrule",
        r"\multicolumn{7}{r}{Continued on the next page} \\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]
    for det_key, panel_title in (
        ("KGW", r"\textbf{Panel A: LLM Text Watermark (KGW Paraphrase, 18 comparisons)}"),
        ("CNN", r"\textbf{Panel B: Natural-Image Watermark (CNN Composite, 18 comparisons)}"),
    ):
        lines.append(r"\addlinespace[3pt]")
        lines.append(rf"\multicolumn{{7}}{{@{{}}l}}{{{panel_title}}} \\*")
        for det, sc, reg, bench, ctrl, mean, lo, hi in rows:
            if det != det_key:
                continue
            mark = r"$^{\star}$" if (det, sc, reg, bench, ctrl) == min_row[:5] else ""
            lines.append(
                f"{sc} & {reg} & {bench} & {ctrl} & $5{{,}}000$ & "
                f"$+{mean:.4f}$ & $[+{lo:.4f},\\,+{hi:.4f}]${mark} \\\\"
            )
    lines.extend([
        r"\end{longtable}",
        r"\noindent All $36$ finest-step paired comparisons are strictly positive under common random numbers conditional on the empirical ROC operating points. "
        f"$^{{\\star}}$Minimum lower 95\\% CI bound across all $36$ comparisons: $+{min_row[6]:.4f}$ "
        f"({min_row[0]} {min_row[1]}, {min_row[2]} honesty, vs.\\ {min_row[3]}, {min_row[4]} controller). "
        r"Image-FFT comparisons appear deterministically in main Table~7 and in Table~\ref{tab:t2-deepening-summary}.",
        r"\endgroup",
        "",
    ])
    (OUT_DIR / "table_s_36_joint_roc_pairs.tex").write_text("\n".join(lines), encoding="utf-8")
    return len(rows), min_row


def build_spacious_table6(emb, p2):
    spec = [
        ("KGW", "kgw__paraphrase__severe", True),
        ("Image FFT", "fft__composite__severe", False),
        ("Image CNN", "cnn__composite__severe", True),
    ]
    rules = [("Social opt.", "social", 0), (r"Fixed $1\%$ FPR", "FPR_1pct", 1), ("Mixed Youden", "Youden", 2)]
    lines = [
        r"\begin{table}[tbp]",
        r"\centering",
        r"\caption{In-sample empirical-ROC joint regulatory optimization under severe suppression ($h_w=0.80$) and attack prevalence ($\gamma_{\mathrm{rem}}=0.80$).}",
        r"\label{tab:v2-joint}",
        r"\footnotesize",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{@{}llrrrrrl@{}}",
        r"\toprule",
        r"Detector & Threshold rule & $\tau_{\mathrm{det}}$ & $\xi$ & $F_{w0}$ & $k_w$ & Det.\ $J$ & Noisy HT+RG $J$ [95\% cond.\ CI] \\",
        r"\midrule",
    ]
    for di, (dlbl, ckey, has_noisy) in enumerate(spec):
        case = emb["optimization_cases"][ckey]
        st_sum = p2["stochastic"]["runs"]["fixed_honesty"]["0.00625"][ckey]["summary"] if has_noisy else None
        for rlbl, rkey, pidx in rules:
            src = case["social"] if rkey == "social" else case["benchmarks"][rkey]
            tau, xi, f0, kw, det_j = src["threshold"], src["xi"], src["F0"], src["k"], src["welfare"]
            if has_noisy:
                m, lo, hi = st_sum[0][pidx][0]
                assert m < -5.0 and lo <= m <= hi, f"Unexpected J triple: {(m, lo, hi)}"
                noisy_s = f"${m:.2f}$ $[{lo:.2f},\\,{hi:.2f}]$"
            else:
                noisy_s = r"\textemdash"
            lines.append(f"{dlbl} & {rlbl} & ${tau:.4f}$ & ${xi:.3f}$ & ${f0:.3f}$ & ${kw:.3f}$ & ${det_j:.2f}$ & {noisy_s} \\\\")
        if di < len(spec) - 1:
            lines.append(r"\addlinespace[3pt]")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\begin{minipage}{0.98\linewidth}",
        r"\footnotesize \emph{Notes:} Each threshold rule is paired with its own constrained optimization of $(\xi,F_{w0},k_w)$ on the $w=1$ ($e=1$, $\tilde{\beta}_w^{\mathrm{II}}=\beta_w$) slice subject to total monitoring budget $C_g+c_\xi\xi+S_a(1-h_w)\le B_{\max}=0.40$ ($\xi\le 0.90625$ at $h_w=0.80$) and due-process cap $\beta_w F_w\le 1.35$. Gains represent in-sample empirical-ROC calibrated policy improvements; noisy HT+RG entries report conditional Monte Carlo means and marginal $95\%$ CIs ($5{,}000$ paths, $\Delta t=0.00625$, fixed honesty) for KGW paraphrase and CNN composite (full $36$-comparison noisy breakdown in Supplementary Table~S6).",
        r"\end{minipage}",
        r"\end{table}",
        "",
    ])
    (OUT_DIR / "table6_joint_mechanism_comparison_v22.tex").write_text("\n".join(lines), encoding="utf-8")


def main():
    p2 = json.loads(P2_JSON.read_text(encoding="utf-8"))
    emb = json.loads(EMB_JSON.read_text(encoding="utf-8"))
    n_rows, min_row = build_36_table(p2)
    build_spacious_table6(emb, p2)
    print(f"Wrote 36-row table (n={n_rows}, min_lo={min_row[6]:.6f}) and spacious Table 6.")


if __name__ == "__main__":
    main()
