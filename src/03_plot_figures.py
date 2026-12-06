"""Render the eight baseline Gate 3 figures from the saved simulation results."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from matplotlib.transforms import ScaledTranslation
from scipy.ndimage import gaussian_filter


OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"
STATE_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
BLUE, ORANGE, GREEN, PURPLE = STATE_COLORS
INK = "#24303C"
GRAY = "#607080"
THRESHOLD = "#9B225A"
DASH = (0, (4, 3))
DOT = (0, (1, 2))
DASH_DOT = (0, (5, 2, 1, 2))

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 9,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "axes.linewidth": 0.75,
    "axes.edgecolor": GRAY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "legend.frameon": False,
    "grid.color": "#A1AAB3",
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "pdf.compression": 6,
})


def heading(ax, letter, title):
    draw_text = ax.text2D if ax.name == "3d" else ax.text
    offset = ScaledTranslation(0, 8 / 72, ax.figure.dpi_scale_trans)
    draw_text(0, 1, f"({letter})", transform=ax.transAxes + offset,
              va="baseline", fontweight="bold", fontsize=11)
    title_offset = ScaledTranslation(25 / 72, 8 / 72, ax.figure.dpi_scale_trans)
    draw_text(0, 1, title, transform=ax.transAxes + title_offset,
              va="baseline", fontsize=11)


def grid(ax, axis="both"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis)


def note(fig, label, y=0.025):
    fig.text(0.5, y, label, ha="center", va="bottom", fontsize=8.5, color=GRAY)


def shared_legend(fig, handles, y=0.075, ncols=None):
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y),
               borderaxespad=0, ncols=ncols or len(handles),
               handlelength=2.3, columnspacing=1.65)


def state_handles(metrics):
    return [Line2D([], [], color=color, lw=1.6, label=f"${name}$")
            for name, color in zip(metrics["meta"]["state_order"], STATE_COLORS)]


def coordinates(values):
    return ", ".join(f"{value:g}" for value in values)


def scientific(value, digits=2):
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return rf"{mantissa}\times 10^{{{int(exponent)}}}"


def equilibrium_marker(size=12, label=None, color=INK, edge="white"):
    return Line2D([], [], marker="*", linestyle="none", markersize=size,
                  markerfacecolor=color, markeredgecolor=edge, label=label)


def threshold_label(metrics):
    math = metrics["math_verification"]
    return rf"$\sigma_{{z,\mathrm{{crit}}}}=\sqrt{{{-2 * math['lambda_z']:g}}}\approx {math['sigma_z_crit']:.4f}$"


def fig1(data, metrics):
    fig, axes = plt.subplots(1, 2, figsize=(8.15, 3.2),
                             sharex=True, sharey=True)
    fig.subplots_adjust(left=.085, right=.975, bottom=.28, top=.89, wspace=.13)
    t = data["exp1_time"]
    target = metrics["meta"]["E_star"]
    summaries = metrics["exp1_static_vs_dynamic"]["interior"]
    for ax, letter, title, states, summary in zip(
        axes, "ab", ("Static penalty", "Dynamic penalty"),
        data["exp1_interior_states"], summaries,
    ):
        heading(ax, letter, rf"{title} ($k_p={summary['k_p']:g}$)")
        for j, color in enumerate(STATE_COLORS):
            ax.axhline(target[j], color=color, lw=.8, ls=DASH, alpha=.65)
            ax.plot(t, states[:, j], color=color, lw=1.35)
        ax.set(xlim=(t[0], t[-1]), ylim=(-.045, 1.045),
               xticks=np.linspace(t[0], t[-1], 4), xlabel="Time $t$")
        grid(ax, "y")
        settling = summary["settling_time"]
        if settling is not None:
            ax.axvline(settling, color=GRAY, ls=DOT, lw=1)
            ax.text(settling + .35, .27, rf"Settled at $t={settling:.3f}$", color=INK)
    axes[0].set_ylabel("Strategy frequency")
    shared_legend(fig, state_handles(metrics), y=.089)
    note(fig, rf"Dashed levels mark $E^*=({coordinates(target)})$")
    return fig, []


def trajectory_arrow(ax, x, y, time, at, color):
    start, end = np.searchsorted(time, [at, at + .045])
    ax.annotate("", xy=(x[end], y[end]), xytext=(x[start], y[start]),
                arrowprops=dict(arrowstyle="-|>", lw=1, color=color,
                                shrinkA=0, shrinkB=0, mutation_scale=12))


def fig2(data, metrics):
    fig, (phase, integral) = plt.subplots(1, 2, figsize=(8.35, 3.35))
    fig.subplots_adjust(left=.09, right=.97, bottom=.24, top=.88, wspace=.29)
    summaries = metrics["exp1_static_vs_dynamic"]["manifold"]
    kp = data["exp1_kp"]
    states = data["exp1_manifold_states"]
    t = data["exp1_time"]
    delta = data["exp1_manifold_delta_H"]
    w_star, x_star, y_star, z_star = metrics["meta"]["E_star"]
    handles = []
    for index, (color, style) in enumerate(((GRAY, DASH), (BLUE, "-"))):
        w, x = states[index, :, :2].T
        line, = phase.plot(x, w, color=color, ls=style, lw=1.45,
                           label=rf"$k_p={kp[index]:g}$")
        handles.append(line)
        integral.plot(t, delta[index], color=color, ls=style, lw=1.45)
        trajectory_arrow(phase, x, w, t, (.82, .52)[index], color)

    start_w, start_x = states[0, 0, :2]
    phase.plot(start_x, start_w, "o", ms=5.5, mec=INK, mfc="white", zorder=5)
    phase.plot(x_star, w_star, marker="*", ms=12, mec="white", mfc=INK, zorder=5)
    phase.annotate("Start", (start_x, start_w), xytext=(-7, -10),
                   textcoords="offset points", ha="right", va="top",
                   arrowprops=dict(arrowstyle="-", color=GRAY, lw=.65))
    phase.annotate(rf"$E^*\!: (x^*, w^*)=({coordinates((x_star, w_star))})$",
                   (x_star, w_star), xytext=(0, -45), textcoords="offset points",
                   ha="center", va="top",
                   arrowprops=dict(arrowstyle="-", color=GRAY, lw=.65))
    phase.set(xlabel="Platform compliance $x$", ylabel="Government regulation $w$",
              xlim=(.59, .95), ylim=(.21, .79))
    phase.set_xticks([.6, .7, .8, .9])
    heading(phase, "a", rf"Orbits on $\mathcal{{M}}=\{{y={y_star:g},\ z={z_star:g}\}}$")

    integral.set(xlabel="Time $t$", ylabel=r"$H(t)-H(0)$",
                 xlim=(t[0], t[-1]), ylim=(-.21, 2.84))
    integral.set_xticks(np.linspace(t[0], t[-1], 4))
    heading(integral, "b", "Conservation and drift of $H$")
    integral.text(.97, .95, rf"Dynamic net $\Delta H={summaries[1]['final_delta_H']:+.3f}$",
                  transform=integral.transAxes, ha="right", va="top")
    drift = scientific(summaries[0]["max_abs_delta_H"])
    integral.text(.97, .11, rf"Static max drift ${drift}$",
                  transform=integral.transAxes, ha="right", va="bottom")

    peak = np.flatnonzero((np.diff(delta[1])[:-1] > 0)
                          & (np.diff(delta[1])[1:] < 0))[0] + 1
    trough = np.flatnonzero(np.diff(delta[1])[peak:] >= 0)[0] + peak
    zoom = (t >= t[peak] - .04) & (t <= t[trough] + .03)
    local = integral.inset_axes([.48, .265, .44, .40])
    local.plot(t[zoom], delta[1, zoom], color=BLUE, lw=1.15)
    local.set_title("Local dip", fontsize=8.5, pad=3)
    local.set_xticks([t[peak], t[trough]], [f"{t[peak]:.3f}", f"{t[trough]:.3f}"])
    local.yaxis.set_major_locator(MaxNLocator(nbins=2))
    local.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    local.tick_params(length=2, pad=2)
    local.spines[["top", "right"]].set_visible(True)
    shared_legend(fig, handles, y=.032)
    return fig, [local]


def fig3(data, metrics):
    fig = plt.figure(figsize=(8.9, 4.3))
    layout = fig.add_gridspec(1, 2, left=.08, right=.94, bottom=.265,
                             top=.89, wspace=.24)
    sweep = fig.add_subplot(layout[0])
    basin = fig.add_subplot(layout[1], projection="3d", computed_zorder=False)
    exp = metrics["exp2_kp_sweep"]
    display_time = exp["display_horizon"]
    t = data["exp2_time"]
    mask = t <= display_time
    target = np.array(metrics["meta"]["E_star"])
    sweep.axhline(target[1], color="#A1AAB3", lw=.85, ls=DOT)
    styles = [(GRAY, DASH), (PURPLE, DASH_DOT), (GREEN, DOT), (BLUE, "-"), (ORANGE, DASH)]
    for states, summary, (color, style) in zip(
        data["exp2_sweep_states"], exp["sweep"], styles,
    ):
        time = summary[f"through_{display_time:g}"]["settling_time"]
        time_label = "unsettled" if time is None else f"{time:.3f}"
        sweep.plot(t[mask], states[mask, 1], lw=1.3, color=color, ls=style,
                   label=rf"$k_p={summary['k_p']:g}$ ({time_label})")
    sweep.set(xlabel="Time $t$", ylabel="Platform compliance $x$",
              xlim=(t[0], display_time), ylim=(.43, 1.01))
    sweep.set_xticks(np.linspace(t[0], display_time, 5))
    sweep.legend(loc="upper center", bbox_to_anchor=(.5, -.215), ncols=3,
                 title="Penalty gain (four-state settling time)",
                 title_fontsize=8.5, labelspacing=.4, columnspacing=.9,
                 borderaxespad=0)
    grid(sweep, "y")
    heading(sweep, "a", "Damping across penalty gains")

    # The w/x/z projection preserves all paths; hide only redundant time samples.
    paths = data["exp2_basin_states"][:, ::4, :][:, :, [0, 1, 3]]
    starts = data["exp2_basin_initial"][:, [0, 1, 3]]
    goal = target[[0, 1, 3]]
    for path in paths:
        basin.plot(*path.T, color=BLUE, lw=.85, alpha=.48, zorder=2)
    basin.scatter(*starts.T, s=17, facecolor="white", edgecolor=BLUE, lw=.85,
                  depthshade=False, zorder=4)
    basin.scatter(*goal, s=120, c=INK, marker="*", edgecolor="white",
                  lw=.7, depthshade=False, zorder=5)
    basin.set(xlabel="$w$", ylabel="$x$", xlim=(0, 1),
              ylim=(0, 1), zlim=(0, 1.08))
    for axis in (basin.xaxis, basin.yaxis, basin.zaxis):
        axis.set_ticks([0, .5, 1])
        axis.set_major_formatter(FormatStrFormatter("%g"))
        axis.labelpad = 3
        axis.pane.set_fill(False)
        axis.pane.set_edgecolor("#DBE2E6")
    basin.tick_params(pad=2, labelsize=8.5)
    basin.view_init(elev=22, azim=-57)
    basin.set_box_aspect((1, 1, .9), zoom=.91)
    basin.text2D(1.055, .52, "$z$", transform=basin.transAxes,
                 ha="center", va="center", fontsize=10)
    basin_info = exp["basin"]
    heading(basin, "b", rf"${basin_info['settled']}/{basin_info['count']}$ settle at $k_p={basin_info['k_p']:g}$")
    basin.legend(handles=[
        Line2D([], [], marker="o", linestyle="none", ms=4.5,
               mfc="white", mec=BLUE, label="Projected starts"),
        equilibrium_marker(label=rf"$E^*=({coordinates(goal)})$"),
    ], loc="upper center", bbox_to_anchor=(.5, -.215), borderaxespad=0,
        handlelength=1.2, ncols=2)
    return fig, []


def fig4(data, metrics):
    fig, axes = plt.subplots(2, 2, figsize=(8.1, 5.3),
                             sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.98, bottom=.195, top=.905,
                        wspace=.12, hspace=.30)
    t = data["exp3_band_time"]
    sigma = data["exp3_band_sigma"]
    mean = data["exp3_band_mean"]
    lower = data["exp3_band_q025"]
    upper = data["exp3_band_q975"]
    for ax, letter, requested in zip(axes.flat, "abcd", (.2, .5, .85, 1.1)):
        index, = np.flatnonzero(np.isclose(sigma, requested))
        for j, color in enumerate(STATE_COLORS):
            ax.fill_between(t, lower[index, :, j], upper[index, :, j],
                            facecolor=color, alpha=.18, linewidth=0)
        for j, color in enumerate(STATE_COLORS):
            ax.plot(t, mean[index, :, j], color=color, lw=1.35)
        heading(ax, letter, rf"$\sigma={sigma[index]:g}$")
        ax.set(xlim=(t[0], t[-1]), ylim=(-.035, 1.035),
               xticks=np.linspace(t[0], t[-1], 5), yticks=[0, .25, .5, .75, 1])
        grid(ax, "y")
    for ax in axes[-1]:
        ax.set_xlabel("Time $t$")
    for ax in axes[:, 0]:
        ax.set_ylabel("Strategy frequency")
    shared_legend(fig, state_handles(metrics), y=.061)
    paths = metrics["exp3_noise_transition"]["paths_per_sigma"]
    note(fig, f"Means and pointwise central 95% path intervals  |  {paths:,} paths per panel")
    return fig, []


def fig5(data, metrics):
    fig, (deficit, reliability, compliance) = plt.subplots(1, 3, figsize=(8.65, 3.25))
    fig.subplots_adjust(left=.085, right=.985, bottom=.305, top=.88, wspace=.40)
    exp = metrics["exp3_noise_transition"]
    sigma = data["exp3_fine_sigma"]
    moment = data["exp3_fine_mean_z_deficit_sq"]
    probability = data["exp3_fine_p_z_gt_0_9"]
    terminal_x = data["exp3_fine_terminal_means"][:, 1]
    fine_sweep = exp["fine_sweep"]
    np.testing.assert_allclose(sigma, [record["sigma"] for record in fine_sweep],
                               rtol=0, atol=1e-12)
    lower_x = [record["q025"][1] for record in fine_sweep]
    upper_x = [record["q975"][1] for record in fine_sweep]
    _, x_star, _, z_star = metrics["meta"]["E_star"]
    z_cutoff = z_star - .1
    threshold = metrics["math_verification"]["sigma_z_crit"]

    deficit.semilogy(sigma, moment, color=PURPLE, marker="o", ms=3, lw=1.3)
    deficit.set(ylim=(5e-10, 1.2e-2), ylabel=r"$\mathbb{E}[(1-z(T))^2]$")
    deficit.set_yticks(10.0 ** np.arange(-9, -2))
    heading(deficit, "a", "Auditor squared deficit")
    deficit.annotate(rf"${scientific(moment[-1])}$", (sigma[-1], moment[-1]),
                     textcoords="offset points", xytext=(-9, 6), ha="right",
                     va="bottom", color=INK)

    reliability.plot(sigma, probability, color=PURPLE, marker="o", ms=3, lw=1.3)
    reliability.set(ylim=(.985, 1.0015), yticks=[.985, .990, .995, 1],
                    ylabel=rf"$P(z(T)>{z_cutoff:g})$")
    reliability.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    heading(reliability, "b", "Auditor reliability")
    reliability.annotate(f"{probability[-1]:.2%}", (sigma[-1], probability[-1]),
                         textcoords="offset points", xytext=(-10, -6),
                         ha="right", va="top")

    compliance.fill_between(sigma, lower_x, upper_x, color=ORANGE, alpha=.19, lw=0)
    equilibrium_line = compliance.axhline(x_star, color=GRAY, lw=.8, ls=DASH,
                                          alpha=.7, label=rf"$x^*={x_star:g}$")
    compliance.plot(sigma, terminal_x, color=ORANGE, marker="o", ms=3, lw=1.3)
    compliance.set(ylim=(.18, 1.02), yticks=[.2, .4, .6, .8, 1],
                   ylabel=r"$\mathbb{E}[x(T)]$")
    heading(compliance, "c", "Platform compliance")

    for ax in (deficit, reliability, compliance):
        ax.axvline(threshold, color=THRESHOLD, lw=1.15, ls=DASH, zorder=2)
        ax.set(xlim=(sigma[0] - .035, sigma[-1] + .045),
               xticks=np.linspace(sigma[0], sigma[-1], 4),
               xlabel=r"Noise intensity $\sigma$")
        grid(ax, "y")
    shared_legend(fig, [
        Line2D([], [], color=THRESHOLD, ls=DASH, lw=1.15,
               label="Linearized mean-square threshold  " + threshold_label(metrics)),
        Patch(facecolor=ORANGE, alpha=.19, label="Central 95% path interval"),
        equilibrium_line,
    ], y=.097)
    note(fig, rf"${sigma.size}$ sampled noise levels  |  {exp['fine_sweep_paths']:,} paths  |  $T={exp['horizon']:g}$")
    return fig, []


def vector_mesh(fig, ax, cax, horizontal, vertical, values, cmap, limits, ticks):
    # Face-colored hairlines cover anti-aliasing seams in vector PDF viewers.
    mesh = ax.pcolormesh(horizontal, vertical, values, shading="nearest",
                         cmap=cmap, vmin=limits[0], vmax=limits[1],
                         rasterized=False, antialiased=False,
                         edgecolors="face", linewidth=.2)
    bar = fig.colorbar(mesh, cax=cax, ticks=ticks)
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")
    bar.solids.set_linewidth(.2)
    bar.outline.set_linewidth(.6)
    ax.set(xlim=(horizontal[0], horizontal[-1]), ylim=(vertical[0], vertical[-1]))
    return bar


def fig6(data, metrics):
    fig = plt.figure(figsize=(8.7, 3.85))
    layout = fig.add_gridspec(1, 7, width_ratios=[1, .05, .045, .20, 1, .05, .045],
                              left=.075, right=.95, bottom=.35, top=.89, wspace=0)
    axes = [fig.add_subplot(layout[0, j]) for j in (0, 4)]
    bars = [fig.add_subplot(layout[0, j]) for j in (2, 6)]
    map_a = metrics["exp4_phase_diagrams"]["map_a"]
    kp = data["exp4a_kp"]
    sigma = data["exp4a_sigma"]
    governance = data["exp4a_governance_success"]
    reliability = data["exp4a_p_z_gt_0_9"]
    threshold = metrics["math_verification"]["sigma_z_crit"]
    x_star, z_star = np.array(metrics["meta"]["E_star"])[[1, 3]]
    z_cutoff = z_star - .1
    heading(axes[0], "a", "Composite governance success")
    heading(axes[1], "b", "Auditor reliability")
    vector_mesh(fig, axes[0], bars[0], kp, sigma, governance,
                "viridis", (0, 1), [0, .25, .5, .75, 1])
    reliability_min = reliability.min()
    vector_mesh(fig, axes[1], bars[1], kp, sigma, reliability,
                "cividis", (reliability_min, 1), [reliability_min, .75, .875, 1])
    for ax in axes:
        ax.axhline(threshold, color="white", lw=1.65, ls=DASH, zorder=4)
        ax.axhline(threshold, color=THRESHOLD, lw=.85, ls=DASH, zorder=5)
        ax.set(xlabel="Penalty gain $k_p$", xticks=np.linspace(kp[0], kp[-1], 4),
               yticks=np.linspace(sigma[0], sigma[-1], 5))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    axes[0].set_ylabel(r"Noise intensity $\sigma$")
    axes[1].tick_params(labelleft=False)
    # Keep the measured cells intact and reduce cell-scale sampling noise in
    # the probability contours, for which each cell estimates only 32 paths.
    levels = (.50, .70, .90)
    styles = ("solid", DASH, DASH_DOT)
    axes[0].contour(kp, sigma, gaussian_filter(governance, sigma=2),
                    levels=levels, colors=INK, linewidths=1.05, linestyles=styles)
    handles = [Line2D([], [], color=INK, ls=style, lw=1, label=f"{level:.2f}")
               for level, style in zip(levels, styles)]
    for ax, label in zip(axes, [
        rf"$P(|x(T)-{x_star:g}|<0.1,\ z(T)>{z_cutoff:g})$",
        rf"$P(z(T)>{z_cutoff:g})$",
    ]):
        ax.text(.5, -.245, label, transform=ax.transAxes, ha="center", va="top")
    handles.append(Line2D([], [], color=THRESHOLD, ls=DASH, lw=1,
                          label=threshold_label(metrics)))
    shared_legend(fig, handles, y=.076)
    rows, columns = map_a["grid_shape"]
    note(fig, rf"${rows}\times {columns}$ grid  |  {map_a['paths_per_cell']} paths per cell  |  "
              rf"$T={map_a['horizon']:g}$  |  Contours use Gaussian smoothing")
    return fig, bars


def fig7(data, metrics):
    fig = plt.figure(figsize=(6.35, 4.3))
    layout = fig.add_gridspec(1, 3, width_ratios=[1, .035, .04],
                              left=.12, right=.90, bottom=.29, top=.89, wspace=0)
    ax = fig.add_subplot(layout[0, 0])
    cax = fig.add_subplot(layout[0, 2])
    w0 = data["exp4b_w0"]
    x0 = data["exp4b_x0"]
    settling = data["exp4b_settling_time"]
    map_b = metrics["exp4_phase_diagrams"]["map_b"]
    earliest, _, latest = map_b["settling_time_min_median_max"]
    levels = (6, 7, 8)
    styles = ("solid", DASH, DASH_DOT)
    bar = vector_mesh(fig, ax, cax, w0, x0, settling, "viridis",
                      (earliest, latest), levels)
    bar.set_label("Settling time")
    ax.contour(w0, x0, settling, levels=levels,
               colors="white", linewidths=.8, alpha=.8, linestyles=styles)
    ax.set(xlabel="Initial government regulation $w_0$",
           ylabel="Initial platform compliance $x_0$",
           xticks=[.1, .3, .5, .7, .9], yticks=[.1, .3, .5, .7, .9],
           facecolor="white")
    ax.set_title(rf"Settling landscape ($k_p={map_b['k_p']:g}$, $\sigma={map_b['sigma']:g}$)",
                 loc="left", pad=8)
    goal = metrics["meta"]["E_star"][:2]
    initial = metrics["meta"]["initial_state"][:2]
    slowest = map_b["slowest_settled_initial_w0_x0"]
    markers = [
        equilibrium_marker(label=rf"$E^*=({coordinates(goal)})$", color="white", edge=INK),
        Line2D([], [], marker="o", ls="none", ms=6, mfc="white",
               mec=INK, label=rf"Benchmark $({coordinates(initial)})$"),
        Line2D([], [], marker="D", ls="none", ms=5.8, mfc="#F0E442",
               mec=INK, label=rf"Slowest $({coordinates(slowest)})$, ${latest:.3f}$"),
    ]
    for (w, x), marker in zip((goal, initial, slowest), markers):
        ax.plot(w, x, marker=marker.get_marker(), ms=marker.get_markersize(),
                mfc=marker.get_markerfacecolor(), mec=marker.get_markeredgecolor(),
                ls="none", zorder=5, clip_on=marker is not markers[-1])
    shared_legend(fig, markers, y=.115)
    shared_legend(fig, [
        Line2D([], [], color=INK, ls=style, lw=.9, label=f"Settling time {level}")
        for level, style in zip(levels, styles)
    ], y=.071)
    rows, columns = map_b["grid_shape"]
    note(fig, rf"${rows}\times {columns}$ grid  |  $y_0={map_b['y0']:g}$, $z_0={map_b['z0']:g}$")
    return fig, [cax]


def fig8(data, metrics):
    fig, axes = plt.subplots(1, 2, figsize=(8.45, 4.62), sharex=True)
    fig.subplots_adjust(left=.085, right=.98, bottom=.20, top=.86, wspace=.19)
    parameters = data["exp5_parameters"]
    s1, st = data["exp5_S1"], data["exp5_ST"]
    s1_ci, st_ci = data["exp5_S1_ci95"], data["exp5_ST_ci95"]
    positions = np.arange(parameters.size)
    for j, (ax, letter, title) in enumerate(zip(
        axes, "ab", ("Platform compliance", "Auditor objectivity"),
    )):
        order = np.argsort(-st[:, j])
        for estimates, limits, shift, color in (
            (s1, s1_ci, -.18, BLUE), (st, st_ci, .18, ORANGE),
        ):
            values = estimates[order, j]
            bounds = limits[order, j].T
            y = positions + shift
            ax.barh(y, values, height=.32, color=color, linewidth=0, zorder=2)
            ax.errorbar(values, y, xerr=(values - bounds[0], bounds[1] - values),
                        fmt="none", ecolor=INK, elinewidth=.65, capsize=2,
                        zorder=3)
        output = data["exp5_output_names"][j]
        heading(ax, letter, rf"{title} ${output}$")
        totals = "\n".join((rf"$\sum S_1={s1[:, j].sum():.3f}$",
                            rf"$\sum S_T={st[:, j].sum():.3f}$"))
        ax.text(.72, .16, totals, transform=ax.get_xaxis_transform(),
                ha="right", va="center", fontsize=9, color=GRAY,
                bbox=dict(boxstyle="round,pad=.35", facecolor="white",
                          edgecolor="#DBE2E6", linewidth=.65))
        ax.set_yticks(positions, [rf"${param}$" for param in parameters[order]])
        ax.set(xlim=(-.09, .76), ylim=(positions[-1] + .6, -.6),
               xlabel="Sobol sensitivity index", xticks=np.linspace(0, .7, 8))
        ax.axvline(0, color=GRAY, lw=.7, zorder=1)
        ax.tick_params(axis="y", length=0)
    shared_legend(fig, [
        Patch(facecolor=BLUE, label=r"First-order $S_1$"),
        Patch(facecolor=ORANGE, label=r"Total-order $S_T$"),
        Line2D([], [], color=INK, lw=.65, marker="|", label="95% bootstrap interval"),
    ], y=.037)
    return fig, []


FIGURES = (
    ("fig1_static_vs_dynamic", fig1),
    ("fig2_phase_portrait_and_H", fig2),
    ("fig3_kp_damping_and_3d", fig3),
    ("fig4_sde_ensemble_bands", fig4),
    ("fig5_noise_phase_transition", fig5),
    ("fig6_heatmap_kp_sigma", fig6),
    ("fig7_basin_w0_x0", fig7),
    ("fig8_sobol_sensitivity", fig8),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alignment-dir", type=Path,
                        help="Run the optional nature-figure alignment audit and write JSON reports.")
    args = parser.parse_args()
    if args.alignment_dir:
        from audit_panel_alignment import require_matplotlib_panel_alignment

        args.alignment_dir.mkdir(parents=True, exist_ok=True)

    start = perf_counter()
    directory = OUTPUTS / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((OUTPUTS / "metrics.json").read_text(encoding="utf-8"))
    with np.load(OUTPUTS / "data" / "sim_results.npz") as data:
        for name, plot in FIGURES:
            fig, excluded_axes = plot(data, metrics)
            if args.alignment_dir:
                require_matplotlib_panel_alignment(
                    fig, exclude_axes=excluded_axes, strict=True,
                    require_panel_labels=len(fig.axes) - len(excluded_axes) > 1,
                    json_out=args.alignment_dir / f"{name}.alignment.json",
                )
            pdf = directory / f"{name}.pdf"
            png = directory / f"{name}.png"
            fig.savefig(pdf, dpi=300, bbox_inches="tight", pad_inches=.08)
            fig.savefig(png, dpi=200, bbox_inches="tight", pad_inches=.08)
            for path in (pdf, png):
                print(f"{path.relative_to(OUTPUTS.parent).as_posix()}  {path.stat().st_size:,} bytes",
                      flush=True)
            plt.close(fig)
    print(f"Rendering wall-clock time: {perf_counter() - start:.3f} s")


if __name__ == "__main__":
    main()
