"""Regenerate Figure 2 inside v2_2/ with explicit interior-grid labels (v2/ strictly read-only)."""
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.transforms import offset_copy
import numpy as np

V22_ROOT = Path(__file__).resolve().parents[1]
V2_OUT = V22_ROOT.parent / "v2" / "outputs"
V22_FIG = V22_ROOT / "outputs" / "figures"
QA = V22_ROOT / "reviews" / "figure_qa"
AUDIT = Path("C:/Users/20938/.codex/skills/nature-figure/scripts")
sys.path.insert(0, str(AUDIT))
from audit_panel_alignment import require_matplotlib_panel_alignment

BLUE, ORANGE = "#0072B2", "#D55E00"
INK, GRAY, LIGHT = "#26323A", "#66727A", "#DCE2E5"

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "normal",
    "axes.labelsize": 10, "axes.labelcolor": INK, "text.color": INK,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRAY,
    "axes.linewidth": .7, "legend.fontsize": 8.5, "legend.frameon": False,
    "pdf.fonttype": 42, "svg.fonttype": "none", "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def main():
    theory = json.loads((V2_OUT / "theory_e2_e4_xi_results.json").read_text(encoding="utf-8"))
    bridge = json.loads((V2_OUT / "empirical_mechanism_bridge.json").read_text(encoding="utf-8"))
    old_data = np.load(V2_OUT / "theory_e2_e4_xi_arrays.npz")

    centers = old_data["basin_axis"]
    np.testing.assert_allclose(centers, (np.arange(101) + 0.5) / 101.0, atol=1e-14)
    rectangle = theory["basins"]["certification_rectangles"]["00"]

    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.25))
    fig.subplots_adjust(left=.085, right=.985, bottom=.21, top=.76, wspace=.42)
    ax = axes.ravel()
    for i, a in enumerate(ax):
        tr = offset_copy(a.transAxes, fig=fig, x=-22, y=14, units="points")
        a.text(0, 1, f"({chr(97 + i)})", transform=tr, fontweight="bold",
               fontsize=10, ha="left", va="bottom", gid="panel-label")

    witness = bridge["scans"]["kgw__paraphrase"]["witnesses"][0]
    e3 = theory["full_ledger"]["3"]["examples"]["report_unstable_truth_stable"]
    e5 = theory["full_ledger"]["5"]["examples"]
    unstable, stable = e5["report_unstable"], e5["report_stable"]
    labels = ("2D", "3D", "5D", "5D stable")
    report = [witness["report_abscissa"], max(re for re, _ in e3["spectrum"]),
              unstable["report_abscissa_full"], stable["report_abscissa_full"]]
    true = [witness["truth_abscissa"], e3["truth_abscissa_full"],
            unstable["truth_abscissa_full"], stable["truth_abscissa_full"]]
    y = np.arange(len(labels))
    ax[0].axvline(0, color=GRAY, ls="--", lw=.95)
    ax[0].hlines(y, true, report, color=LIGHT, lw=1.5)
    ax[0].scatter(report, y, c=ORANGE, marker="s", s=22, label="Report", zorder=4)
    ax[0].scatter(true, y, c=BLUE, s=22, label="True state", zorder=3)
    ax[0].set(yticks=y, yticklabels=labels, ylim=(3.63, -.63), xlim=(-.12, 1.02))
    ax[0].set_xticks([0, .4, .8])
    ax[0].set_title("Zero-delay spectra", pad=8)
    ax[0].set_xlabel("Spectral abscissa", labelpad=3)
    ax[0].legend(loc="lower right")

    for a, name in zip(ax[1:], ("report", "truth")):
        endpoint = old_data[f"basin_{name}_endpoint"]
        field = old_data[f"basin_{name}_field"]
        locked = (endpoint[:, :, 0] <= rectangle[1]) & (endpoint[:, :, 1] <= rectangle[3])
        row = theory["basins"]["results"][name]["certified_basin_counts"]
        assert int(locked.sum()) == int(row["00"])
        if name == "report":
            assert int(row["00"]) == 1325
            title = f"Report (interior grid)\n{100*row['00']/len(centers)**2:.2f}% locked to (0,0)"
        else:
            assert int(row["11"]) == 10201
            title = "True state (interior grid)\n100% converge to (1,1)"
        a.pcolormesh(centers, centers, locked, shading="nearest",
                     cmap=ListedColormap(["#D7EAF4", "#F0C9AE"]), vmin=0, vmax=1, rasterized=True)
        a.streamplot(centers, centers, field[:, :, 0], field[:, :, 1], density=.79,
                     color="#4A626E", linewidth=.58, arrowsize=.62)
        a.set_title(title, fontsize=9.8, pad=6)
        a.set_xlabel(r"Initial watermarked share, $x_w$", labelpad=3)
        a.set_ylabel("Initial honesty, z", labelpad=4)
        a.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, .5, 1], yticks=[0, .5, 1])

    QA.mkdir(parents=True, exist_ok=True)
    V22_FIG.mkdir(parents=True, exist_ok=True)
    p_labels = [lbl for axis in fig.axes for lbl in axis.texts if lbl.get_gid() == "panel-label"]
    for lbl in p_labels:
        lbl.set_text(lbl.get_text()[1])
    try:
        fig.canvas.draw()
        require_matplotlib_panel_alignment(
            fig, json_out=QA / "fig2_zero_delay_instability_and_basins.alignment.json",
            require_panel_labels=True, strict=True,
        )
    finally:
        for lbl in p_labels:
            lbl.set_text(f"({lbl.get_text()})")
    fig.savefig(V22_FIG / "fig2_zero_delay_instability_and_basins.pdf", dpi=300, bbox_inches="tight", pad_inches=.055)
    fig.savefig(V22_FIG / "fig2_zero_delay_instability_and_basins.png", dpi=200, bbox_inches="tight", pad_inches=.055)
    plt.close(fig)
    print("Regenerated v2_2 fig2 cleanly: 10201/10201 interior points, 1325/10201 (12.99%) locked.")


if __name__ == "__main__":
    main()
