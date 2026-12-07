"""Regenerate clean v2 figures (fig1, fig3, fig5, fig8) in v2_2/outputs/figures/ without internal code tags."""
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import offset_copy
import numpy as np
from scipy.stats import t as student

V22_ROOT = Path(__file__).resolve().parents[1]
V2_OUT = V22_ROOT.parent / "v2" / "outputs"
V22_FIG = V22_ROOT / "outputs" / "figures"
QA = V22_ROOT / "reviews" / "figure_qa"
AUDIT = Path("C:/Users/20938/.codex/skills/nature-figure/scripts")
sys.path.insert(0, str(AUDIT))
from audit_panel_alignment import require_matplotlib_panel_alignment

BLUE, ORANGE, GREEN, PINK, SKY = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9")
INK, GRAY, LIGHT = "#26323A", "#66727A", "#DCE2E5"
METHODS = {"kgw": "KGW", "fft": "Image FFT", "cnn": "Image CNN"}
CONTROL_NAMES = {"HT": "HT+RG", "shrink35": "Shrinkage 35%", "EMA": "EMA", "report": "Report", "truth": "True state"}
CONTROLS = {"HT": (BLUE, "-"), "shrink35": (PINK, "-."), "EMA": (GREEN, "-"), "report": (ORANGE, "--"), "truth": (INK, ":")}
OPS = {"social": ("Social optimum", BLUE, "o"), "FPR_1pct": ("Fixed 1% FPR", ORANGE, "s"), "Youden": ("Mixed Youden", GREEN, "^")}
STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 9, "axes.titlesize": 11, "axes.titleweight": "normal",
    "axes.labelsize": 10, "axes.labelcolor": INK, "text.color": INK, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": GRAY, "axes.linewidth": .7, "legend.fontsize": 8.5,
    "legend.frameon": False, "legend.handlelength": 1.65, "legend.columnspacing": .95,
    "legend.borderaxespad": .35, "xtick.major.size": 3, "ytick.major.size": 3,
    "pdf.fonttype": 42, "svg.fonttype": "none", "lines.linewidth": 1.45, "axes.axisbelow": True,
    "figure.facecolor": "white", "mathtext.fontset": "dejavusans", "savefig.facecolor": "white",
}


def load(name):
    return json.loads((V2_OUT / f"{name}.json").read_text(encoding="utf-8"))


def layout(rows, cols, height, width=7.5, left=.11, right=.98, bottom=.09, top=.92, wspace=.42, hspace=.75):
    fig, axes = plt.subplots(rows, cols, figsize=(width, height), squeeze=False)
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top, wspace=wspace, hspace=hspace)
    for i, ax in enumerate(axes.flat):
        tr = offset_copy(ax.transAxes, fig=fig, x=-20, y=9, units="points")
        ax.text(0, 1, f"({chr(97+i)})", transform=tr, fontweight="bold", fontsize=10, ha="left", va="bottom", gid="panel-label")
        ax.grid(axis="y", color="#9BA9B1", alpha=.25, linewidth=.55)
    return fig, axes.ravel()


def axis(ax, title, xlabel, ylabel, *, grid=True):
    ax.set_title(title, pad=8, loc="center")
    ax.set_xlabel(xlabel, labelpad=3)
    ax.set_ylabel(ylabel, labelpad=4)
    if not grid:
        ax.grid(False)


def legend_above(ax, ncol=2):
    pos = offset_copy(ax.transAxes, fig=ax.figure, y=23, units="points")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), bbox_transform=pos, ncol=ncol)


def save(fig, name):
    QA.mkdir(parents=True, exist_ok=True)
    V22_FIG.mkdir(parents=True, exist_ok=True)
    labels = [lbl for ax in fig.axes for lbl in ax.texts if lbl.get_gid() == "panel-label"]
    for lbl in labels:
        lbl.set_text(lbl.get_text()[1])
    try:
        fig.canvas.draw()
        require_matplotlib_panel_alignment(fig, json_out=QA / f"{name}.alignment.json", require_panel_labels=True, strict=True)
    finally:
        for lbl in labels:
            lbl.set_text(f"({lbl.get_text()})")
    fig.savefig((V22_FIG / name).with_suffix(".pdf"), dpi=300, bbox_inches="tight", pad_inches=.055)
    fig.savefig((V22_FIG / name).with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=.055)
    plt.close(fig)


def fig1(result, data):
    cfg = result["e2_frontier"]
    h, beta, report, deterrence, feasible, minimum = (data[f"front_{k}"] for k in ("h", "beta", "report", "deterrence", "e2", "xi_min"))
    fig, ax = layout(2, 2, 6.4, top=.89, hspace=.85)
    classes = np.where(beta[:, None] > cfg["honest_beta_max"], 0, np.where(beta[:, None] <= feasible, 2, 1))
    regions = ["#F3E1D4", "#DAEAF4", "#CEE8DE"]
    ax[0].pcolormesh(h, beta, classes, shading="nearest", cmap=ListedColormap(regions), rasterized=True)
    ax[0].plot(h, np.maximum(feasible, 0), color=GREEN, label="Static feasibility")
    ax[0].axhline(cfg["honest_beta_max"], color=ORANGE, ls="--", label="Honest-audit frontier")
    axis(ax[0], "Static feasibility", "Suppression, h", "False-violation rate, β", grid=False)
    ax[0].legend(
        handles=[Patch(facecolor=c, label=l) for c, l in zip(regions, ("Technology-limited", "Suppression-limited", "Feasible"))],
        loc="lower center", bbox_to_anchor=(.5, 1.02),
        bbox_transform=offset_copy(ax[0].transAxes, fig=fig, y=23, units="points"), ncol=2,
    )
    ax[1].fill_between(h, report, deterrence, color=SKY, alpha=.28)
    ax[1].plot(h, report, color=ORANGE, label="Report-gradient reversal")
    ax[1].plot(h, deterrence, color=BLUE, label="Zero final deterrence")
    ax[1].plot(h, feasible, color=GREEN, ls="--", label="Feasibility frontier")
    axis(ax[1], "Gradient-reversal wedge", "Suppression, h", "False-violation rate, β")
    legend_above(ax[1], 2)
    for level, color in zip((.2, .4, .6), (GREEN, BLUE, ORANGE)):
        idx = np.argmin(abs(beta - level))
        required = minimum[idx].copy()
        required[~np.isfinite(required) | (required > 1.22)] = np.nan
        ax[2].plot(h, required, color=color, label=f"β = {beta[idx]:.1f}")
    ax[2].axhline(cfg["xi"], color=GRAY, ls="--", label=f"Reference ξ = {cfg['xi']:g}")
    axis(ax[2], "Minimum review for feasibility", "Suppression, h", r"Required review, $\xi_{\min}$")
    ax[2].set(ylim=(-.03, 1.07))
    legend_above(ax[2], 2)
    i = np.argmin(abs(h - .7))
    positive = slice(1, None)
    delta = deterrence[i] - beta
    with np.errstate(divide="ignore", invalid="ignore"):
        low = np.where(delta > 0, cfg["Cw"] / delta, np.nan)
    upper = np.minimum(cfg["Fmax"], cfg["Lfp"] / beta[positive])
    ax[3].plot(beta, np.where((low <= 8) & (beta <= .8), low, np.nan), color=BLUE, label="Deterrence minimum")
    ax[3].axhline(cfg["Fmax"], color=GRAY, ls=":", label="Statutory cap")
    cap = cfg["Lfp"] / beta[positive]
    ax[3].plot(beta[positive], np.where((cap <= 8) & (beta[positive] <= .8), cap, np.nan), color=ORANGE, ls="--", label="False-penalty cap")
    ax[3].fill_between(beta[positive], low[positive], upper, where=low[positive] <= upper, color=GREEN, alpha=.21)
    ax[3].set(xlim=(0, .8), ylim=(0, 8))
    axis(ax[3], f"Fine interval at h = {h[i]:.2f}", "False-violation rate, β", "Fine")
    legend_above(ax[3], 2)
    return fig


def t2_profile(ax, rows, controls):
    xi = np.array([r["xi"] for r in rows])
    for name in controls:
        color, ls = CONTROLS[name]
        avg = np.array([r["conditions"][name]["welfare"] for r in rows])
        half = 1.96 * np.array([r["conditions"][name]["welfare_se"] for r in rows])
        ax.plot(xi, avg, color=color, ls=ls, label=CONTROL_NAMES[name])
        ax.fill_between(xi, avg - half, avg + half, color=color, alpha=.15, linewidth=0)


def fig3(theory, old_data):
    t2 = theory["T2"]
    high, mid = t2["scenarios"]["high"], t2["scenarios"]["moderate"]
    xi = np.array([r["xi"] for r in high["rows"]])
    p = t2["parameters"]
    fig, ax = layout(3, 2, 8.55, top=.92, hspace=.82, bottom=.075)
    for scenario, color, name in [(mid, BLUE, "Moderate suppression"), (high, ORANGE, "High suppression")]:
        values = np.array([r["variance"] for r in scenario["rows"]])
        leading = scenario["rows"][0]["p_suppressed"] / (p["batch_items"] * p["w"] * (p["alpha"] - p["beta"]) ** 2)
        ax[0].loglog(xi, values, color=color, label=name)
        ax[0].loglog(xi[:6], leading / xi[:6], ls=":", color=color, lw=1.1)
    axis(ax[0], r"HT+RG variance and $1/\xi$ asymptote", "Review probability, ξ", "Conditional variance")
    ax[0].legend(loc="upper right")
    for j, scenario, color in [(0, mid, BLUE), (1, high, ORANGE)]:
        bounds = [scenario["xi_e2"], scenario["xi_dyn"]]
        ax[1].plot(bounds, [j, j], color=color, lw=2)
        ax[1].scatter(bounds[0], j, facecolors="white", edgecolors=color, s=35, zorder=4, label=r"Incentive floor ($\xi_{\mathrm{inc}}$)" if j == 0 else None)
        ax[1].scatter(bounds[1], j, color=color, s=32, marker="D", zorder=4, label=r"Stat. floor ($\xi_{\mathrm{stat}}$)" if j == 0 else None)
    axis(ax[1], "Review thresholds", "Minimum review, ξ", "", grid=False)
    ax[1].set(xlim=(-.04, 1), yticks=[0, 1], yticklabels=["Moderate", "High"], ylim=(-.5, 1.65))
    ax[1].legend(loc="upper right")
    for a, key_name, scenario in [(ax[2], "Moderate", mid), (ax[3], "High", high)]:
        t2_profile(a, scenario["rows"], t2["controls"])
        axis(a, f"{key_name} suppression", "Review probability, ξ", "Discounted welfare J")
        a.set(xlim=(0, 1.01))
    legend_above(ax[2], 3)
    for name, color in [("moderate", BLUE), ("high", ORANGE)]:
        scenario = t2["scenarios"][name]
        runs = old_data[f"{name}_welfare"]
        names = list(t2["controls"])
        diff = runs[:, names.index("shrink35")] - runs[:, names.index("HT")]
        center = diff.mean(-1)
        half = student.ppf(.975, diff.shape[-1] - 1) * diff.std(-1, ddof=1) / np.sqrt(diff.shape[-1])
        ax[4].plot(xi, center, color=color, label=name.capitalize())
        ax[4].fill_between(xi, center - half, center + half, color=color, alpha=.18, linewidth=0)
        price = scenario["review_price_multiplier_sensitivity"]
        levels = np.array(list(map(int, price)))
        ax[5].plot(levels, [price[str(k)]["HT"]["xi"] for k in levels], "o-", color=color, label=name.capitalize(), ms=4)
        ax[5].axhline(scenario["xi_dyn"], color=color, ls=":", lw=1)
    ax[4].axhline(0, color=GRAY, ls="--", lw=.8)
    axis(ax[4], "Shrinkage versus HT+RG", "Review probability, ξ", "Paired welfare difference")
    legend_above(ax[4])
    axis(ax[5], "Review-price sensitivity", "Review price multiplier", "Welfare-maximizing ξ")
    ax[5].set(xticks=levels, ylim=(.28, 1.08))
    legend_above(ax[5])
    return fig


def fig5(bridge, result):
    fig, ax = layout(2, 2, 6.75, top=.88, hspace=.97, left=.12, wspace=.48)
    primary = (("kgw", "paraphrase"), ("fft", "composite"), ("cnn", "composite"))
    for (method, attack), color in zip(primary, (BLUE, ORANGE, GREEN)):
        scan = bridge["scans"][f"{method}__{attack}"]
        counts = np.asarray(scan["counts"])
        j = scan["xi"].index(.5)
        feasible = counts[j, :, :, 0] > 0
        upper = np.max(np.where(feasible, np.asarray(scan["gammas"])[:, None], -1.), axis=0)
        ax[0].step(scan["h"], np.where(feasible.any(axis=0), upper, np.nan), where="post", color=color, label=METHODS[method])
    axis(ax[0], "Empirical feasibility at ξ = 0.5", "Suppression, h", "Max. feasible attack share, γ")
    ax[0].set(ylim=(0, 1.04))
    legend_above(ax[0], 3)
    cases = [(k, record["witnesses"][0]) for k, record in bridge["scans"].items()]
    assert len(cases) == 15
    x = np.arange(len(cases))
    ax[1].axhline(0, color=GRAY, ls="--", lw=.8)
    ax[1].vlines(x, [r["truth_abscissa"] for _, r in cases], [r["report_abscissa"] for _, r in cases], color=LIGHT, lw=1.1)
    ax[1].scatter(x, [r["report_abscissa"] for _, r in cases], color=ORANGE, s=17, marker="s", label="Report")
    ax[1].scatter(x, [r["truth_abscissa"] for _, r in cases], color=BLUE, s=17, label="True state")
    ax[1].set(xticks=[2, 7, 12], xticklabels=list(METHODS.values()), ylim=(-.025, .155))
    axis(ax[1], f"Report instability · {len(cases)}/{len(bridge['scans'])} attacks", "Detector family", "Spectral abscissa")
    legend_above(ax[1])
    for j, (rule, color) in enumerate((("FPR_1pct", ORANGE), ("Youden", GREEN))):
        values = [bridge["optimization_cases"][f"{m}__{a}__severe"]["benchmarks"][rule]["social_gain"] for m, a in primary]
        ax[2].bar(np.arange(3) + (j - .5) * .32, values, width=.29, color=color, label=OPS[rule][0])
    ax[2].set(xticks=np.arange(3), xticklabels=list(METHODS.values()), ylim=(0, 9.2))
    axis(ax[2], "Expected-feedback welfare", "", "Social-optimum welfare gain")
    legend_above(ax[2])
    stoch = result["stochastic"]
    rows = stoch["runs"]["fixed_honesty"]["0.00625"]
    categories = ["kgw__paraphrase__severe", "cnn__composite__severe"]
    for j, (rule, color, marker) in enumerate((("FPR_1pct", ORANGE, "s"), ("Youden", GREEN, "^"))):
        for i, name in enumerate(categories):
            values = np.asarray(rows[name]["paired_social_gains"][j])
            center, low, high = values.T
            x_i = np.arange(3) + i * 4 + (j - .5) * .33
            ax[3].errorbar(x_i, center, yerr=[center - low, high - center], color=color, fmt=marker, ms=4, capsize=2, label=OPS[rule][0] if i == 0 else None)
    ax[3].axhline(0, color=GRAY, ls="--", lw=.8)
    ax[3].set(xticks=[0, 1, 2, 4, 5, 6], xticklabels=["HT", "EMA", "Report"] * 2)
    legend_above(ax[3])
    axis(ax[3], "Finite audits · paired 95% CI", "KGW                         Image CNN", "Social-policy welfare gain")
    return fig


def fig8(result):
    gsa = result["gsa"]
    estimates = np.asarray(gsa["estimates"])
    fig, axes = layout(1, 3, 3.7, width=8.8, left=.105, bottom=.235, top=.79, wspace=.62)
    names = [r"$\alpha_w$", r"$\beta_w$ clean", r"$\gamma_{\rm rem}$", "h", "ξ", r"$k_w$", r"$F_{w0}$", r"$C_w$"]
    titles = ["Feasibility slack", "Report abscissa", "Discounted welfare"]
    largest = max(.35, np.ceil(estimates[:, :, :, 2].max() * 4) / 4)
    smallest = min(-.04, np.floor(estimates[:, :, :, 1].min() * 20) / 20)
    for a, metric, title in zip(axes, estimates, titles):
        order = np.argsort(-metric[1, :, 0], kind="stable")
        y = np.arange(len(order))
        a.axvline(0, color=GRAY, ls=":", lw=.85)
        for j, (label, color, marker) in enumerate(((r"First order, $S_i$", BLUE, "o"), (r"Total order, $S_{Ti}$", ORANGE, "s"))):
            center, low, high = metric[j, order].T
            a.errorbar(center, y + (j - .5) * .26, xerr=[center - low, high - center], fmt=marker, color=color, ms=3.5, capsize=2, label=label)
        a.set(yticks=y, yticklabels=[names[i] for i in order], ylim=(len(order) - .53, -.47), xlim=(smallest - .025, largest + .04))
        a.xaxis.set_major_locator(MaxNLocator(4))
        axis(a, title, "Sobol index · 95% CI", "", grid=False)
    axes[1].legend(loc="lower center", bbox_to_anchor=(.5, -.47), ncol=2)
    return fig


def main():
    mpl.rcParams.update(STYLE)
    theory = load("theory_e2_e4_xi_results")
    bridge = load("empirical_mechanism_bridge")
    result = load("phase2b_nonlinear_gsa_results")
    with (np.load(V2_OUT / "phase2b_arrays.npz") as data,
          np.load(V2_OUT / "theory_e2_e4_xi_arrays.npz") as old_data):
        save(fig1(result, data), "fig1_feasibility_and_wedge")
        save(fig3(theory, old_data), "fig3_xi_variance_and_tradeoff")
        save(fig5(bridge, result), "fig5_empirical_mechanism_bridge")
        save(fig8(result), "fig8_multi_scramble_sobol_gsa")
    print("Regenerated clean fig1, fig3, fig5, fig8 in v2_2/outputs/figures/.")


if __name__ == "__main__":
    main()
