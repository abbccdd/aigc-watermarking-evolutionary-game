"""Render the two revision figures from the completed GPU results."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FormatStrFormatter, LogFormatterMathtext, NullLocator
from matplotlib.transforms import offset_copy
import numpy as np


HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
INK = "#242424"
GRAY = "#616161"
GRID = "#a1a1a1"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "legend.title_fontsize": 8.5,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


def triptych(figsize, titles):
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    fig.subplots_adjust(left=0.093, right=0.981, bottom=0.365, top=0.883, wspace=0.48)
    for letter, title, ax in zip("abc", titles, axes):
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25, color=GRID, linewidth=0.6)
        ax.tick_params(length=3, width=0.65, pad=3)
        ax.set_title(title, loc="center", pad=9)
        for glyph, x_offset in zip(f"({letter})", (0, 4.0, 10.6)):
            anchor = offset_copy(ax.transAxes, fig=fig, x=x_offset, y=6, units="points")
            ax.text(0, 1, glyph, transform=anchor, ha="left", va="bottom",
                    fontsize=10, fontweight="bold")
    return fig, axes


def below(ax, **kwargs):
    return ax.legend(loc="upper left", bbox_to_anchor=(0, -0.285),
                     borderaxespad=0, borderpad=0, frameon=False, handlelength=2.15,
                     labelspacing=0.42, columnspacing=0.9, **kwargs)


def noise_x(ax, low=-0.035, high=1.535):
    ax.set(xlabel=r"Noise intensity, $\sigma$", xlim=(low, high),
           xticks=[0, 0.3, 0.6, 0.9, 1.2, 1.5])
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))


def log_y(ax, ticks, ylim):
    ax.set(yscale="log", ylim=ylim)
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.yaxis.set_minor_locator(NullLocator())


def fig5(results):
    rows = results["R1"]["rows"]
    sigma = np.array([r["sigma"] for r in rows])
    logit_moment = np.array([r["z_deficit_sq"]["estimate"] for r in rows])
    clamped_moment = np.array([r["clamped_em_baseline"]["z_deficit_sq"] for r in rows])
    p = np.array([r["z_gt_0_9"]["estimate"] for r in rows]) * 100
    p_ci = np.array([r["z_gt_0_9"]["cp95"] for r in rows]).T * 100
    x = np.array([r["x_mean"] for r in rows])
    lo, _, hi = np.array([r["x_q025_q50_q975"] for r in rows]).T
    floor = results["R1"]["original_floor_squared_float32"]
    assert np.all(logit_moment > 0) and np.all(clamped_moment > 0)
    assert np.all(p_ci[0] <= p) and np.all(p <= p_ci[1]) and np.all(lo <= hi)

    fig, (moment, reliability, platform) = triptych(
        (8.8, 3.25), ("Auditor deficit", "Auditor reliability", "Platform compliance"))
    for ax in (moment, reliability, platform):
        noise_x(ax)

    moment.plot(sigma, logit_moment, color=BLUE, lw=1.65, label="Logit SDE (20,000)")
    moment.plot(sigma, clamped_moment, color=ORANGE, lw=1.35,
                ls=(0, (4, 2.2)), label="Clamped EM (10,000)")
    moment.axvline(np.sqrt(0.8), color=GRAY, lw=0.9, ls=":",
                   label="Linearized GBM threshold")
    moment.axhline(floor, color=GRAY, lw=0.75, ls="-.", label="Squared clamp floor")
    log_y(moment, [1e-10, 1e-8, 1e-6, 1e-4],
          (min(floor, logit_moment.min())/2, 2*max(logit_moment.max(), clamped_moment.max())))
    moment.set_ylabel(r"$\mathrm{E}[(1-z(20))^2]$")
    below(moment)

    reliability.plot(sigma, p, color=BLUE, lw=1.45, label="Logit SDE")
    reliability.fill_between(sigma, *p_ci, color=BLUE, alpha=0.19, linewidth=0,
                             label="Binomial 95% CI")
    bottom = np.floor(p_ci[0].min()/0.025)*0.025
    reliability.set(ylim=(bottom, 100.008),
                    yticks=np.round(np.arange(bottom, 100.002, 0.025), 3),
                    ylabel=r"$P(z(20)>0.9)$ (% of paths)")
    reliability.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    below(reliability)

    platform.plot(sigma, x, color=BLUE, lw=1.65, label="Mean")
    platform.fill_between(sigma, lo, hi, color=BLUE, alpha=0.16, linewidth=0,
                          label="Central 95% of paths")
    platform.axhline(0.8, color=GRAY, lw=0.9, ls=":", label=r"Equilibrium $x^*=0.8$")
    platform.set(ylim=(max(0, lo.min()-0.04), 1.035), ylabel=r"Compliance $x(20)$")
    platform.set_yticks([t for t in (0.2, 0.4, 0.6, 0.8, 1.0) if t >= platform.get_ylim()[0]])
    below(platform)
    return fig


def fig11(results):
    rows = results["R3"]["rows"]
    kp = np.array([r["k_p"] for r in rows])
    crossing = np.array([r["sigma_max_90"] for r in rows])
    lo, hi = np.array([r["interpolated_pointwise_cp95"] for r in rows]).T
    coarse_kp = [r["clamped_em_coarse"]["k_p"] for r in rows]
    coarse = [r["clamped_em_coarse"]["first_crossing"] for r in rows]
    assert np.all(lo <= crossing) and np.all(crossing <= hi)

    fig, (safety, horizon, exponent) = triptych(
        (9.3, 3.25), ("90% safety ceiling", "Deficit over time", "Transverse exponent"))
    refined = safety.errorbar(kp, crossing, yerr=[crossing-lo, hi-crossing], color=BLUE,
                             marker="o", markersize=4, linewidth=1.4, capsize=2,
                             label="Logit SDE (4,096 per point)")
    (coarse_line,) = safety.plot(coarse_kp, coarse, ls="none", color=ORANGE, marker="D",
                                 markersize=4, markerfacecolor="white", markeredgewidth=1.0,
                                 label="Clamped EM (32 per cell)")
    safety.set(xlabel=r"Feedback gain, $k_p$", ylabel=r"Noise ceiling, $\sigma_{\mathrm{max},90}$",
               xticks=kp, ylim=(min(coarse)-0.035, max(hi)+0.045))
    below(safety, handles=[refined, coarse_line], title="Bars from pointwise 95% CIs")

    horizons = (10., 20., 40., 80.)
    rows = results["R2"]["rows"]
    values = np.array([r["z_deficit_sq"]["estimate"] for r in rows])
    gbm = np.array([r["gbm_second_moment"] for r in rows])
    assert np.all((0 < values) & (values <= 1)) and np.all(gbm > 0)
    handles = []
    for t, color, marker in zip(horizons, (BLUE, ORANGE, GREEN, PURPLE), ("o", "s", "^", "D")):
        group = [r for r in rows if r["T"] == t]
        sigma = np.array([r["sigma"] for r in group])
        gbm_curve = [r["gbm_second_moment"] for r in group]
        dense = np.linspace(sigma[0], sigma[-1], 101)
        reference = 0.25**2 * np.exp((-0.8 + dense**2)*t)
        assert np.allclose(gbm_curve, 0.25**2*np.exp((-0.8 + sigma**2)*t), rtol=1e-13, atol=0)
        horizon.plot(dense, reference, color=color, lw=1.0, ls=(0, (3.5, 2.3)), alpha=0.87)
        horizon.plot(sigma, [r["z_deficit_sq"]["estimate"] for r in group],
                     color=color, lw=1.5, marker=marker, markersize=3.7)
        handles.append(Line2D([], [], color=color, lw=1.5, marker=marker,
                              markersize=3.7, label=f"T = {t:g}"))
    horizon.axhline(1, ls=":", lw=0.8, color=GRAY)
    log_y(horizon, 10.**np.arange(-45, 46, 15), (min(values.min(), gbm.min())/150, 25*gbm.max()))
    horizon.set(xlabel=r"Noise intensity, $\sigma$", ylabel=r"$\mathrm{E}[(1-z(T))^2]$",
                xlim=(0.46, 1.54), xticks=[0.5, 0.75, 1, 1.25, 1.5])
    horizon.set_xticklabels(["0.5", "0.75", "1.0", "1.25", "1.5"])
    below(horizon, handles=handles, ncol=2, title="Bounded (solid)   GBM (dashed)")

    rows = results["R1"]["rows"]
    sigma = np.array([r["sigma"] for r in rows])
    lo, hi = np.array([r["lambda_z_full"]["normal_se95"] for r in rows]).T
    lam = [r["lambda_z_full"]["estimate"] for r in rows]
    frozen = [r["lambda_z_frozen"] for r in rows]
    exponent.fill_between(sigma, lo, hi, color=BLUE, alpha=0.16, linewidth=0)
    exponent.plot(sigma, lam, color=BLUE, lw=1.65, label="Full SDE (95% SE band)")
    exponent.plot(sigma, frozen, color=ORANGE, lw=1.35, ls=(0, (4, 2.2)),
                  label=r"Frozen $E^*$")
    noise_x(exponent)
    exponent.set_ylabel(r"Auditor exponent, $\Lambda_z$")
    below(exponent)
    return fig


def export(fig, name, audit_tools):
    fig.canvas.draw()
    boxes = np.array([ax.get_position().bounds for ax in fig.axes])
    np.testing.assert_allclose(boxes[:, 1:], np.repeat(boxes[:1, 1:], 3, axis=0),
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.diff(boxes[:, 0]), np.repeat(boxes[1, 0]-boxes[0, 0], 2),
                               rtol=0, atol=1e-12)
    if audit_tools is not None:
        sys.path.insert(0, str(audit_tools))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        qa = HERE / "qa"
        qa.mkdir(exist_ok=True)
        require_matplotlib_panel_alignment(fig, json_out=qa/f"{name}.alignment.json",
                                           require_panel_labels=True, strict=True)
    fig.savefig(OUT / f"{name}.pdf", dpi=300)
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-tools", type=Path, help="Directory with the optional alignment auditor.")
    args = parser.parse_args()
    started = perf_counter()
    results = json.loads((HERE / "sde_rigor_metrics.json").read_text(encoding="utf-8"))
    OUT.mkdir(exist_ok=True)
    export(fig5(results), "fig5_v12_logit_noise_transition", args.audit_tools)
    export(fig11(results), "fig11_sde_rigor_verification", args.audit_tools)
    print(f"Exported both figures in {perf_counter()-started:.3f} s.")


if __name__ == "__main__":
    main()
