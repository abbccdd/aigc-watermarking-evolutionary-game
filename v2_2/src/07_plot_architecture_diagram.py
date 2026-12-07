"""Publication-grade system architecture diagram for the AIGC governance model."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_FIG = Path(__file__).resolve().parents[1] / 'outputs' / 'figures'
BLUE, ORANGE, GREEN, PINK, DARK, SLATE = '#0072B2', '#D55E00', '#009E73', '#CC79A7', '#1F2933', '#52606D'

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 10.0,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})


def box(ax, x, y, w, h, title, body, edge, fill, lw=1.45, title_pad=0.038):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle='round,pad=0.008,rounding_size=0.016',
        facecolor=fill, edgecolor=edge, linewidth=lw, zorder=2
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h - title_pad, title, ha='center', va='top',
            fontsize=11.0, fontweight='bold', color=edge, zorder=3)
    ax.text(x + w / 2, y + (h - title_pad - 0.055) / 2, body, ha='center', va='center',
            fontsize=10.0, color=DARK, linespacing=1.45, zorder=3)


def arrow(ax, p1, p2, color=SLATE, label=None, lpos=(0, 0), rad=0.0, ls='-'):
    arr = FancyArrowPatch(
        p1, p2, arrowstyle='-|>,head_length=6.0,head_width=3.6',
        connectionstyle=f'arc3,rad={rad}', color=color, linewidth=1.55,
        linestyle=ls, zorder=4
    )
    ax.add_patch(arr)
    if label:
        ax.text(lpos[0], lpos[1], label, ha='center', va='center',
                fontsize=9.4, fontweight='bold', color=color,
                bbox=dict(boxstyle='round,pad=0.14', fc='white', ec='none', alpha=0.92),
                zorder=5)


def main():
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.2, 3.95))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # Stage 1: Platform compliance & noisy signal
    box(ax, 0.010, 0.35, 0.212, 0.58,
        '1. Platform & Detection',
        'Actions $(a_w, a_c)$\n'
        'Attack $\\gamma_{\\mathrm{rem}}$, cutoff $\\tau_{\\mathrm{det}}$\n'
        'Rates $(\\alpha_k, \\beta_k)$',
        BLUE, '#F0F6FA')

    # Stage 2: Auditor collusion chain
    box(ax, 0.266, 0.35, 0.212, 0.58,
        '2. Auditor Reporting',
        'Honesty $z$, hazard $h_k$\n'
        'Struct. I: uniform\n'
        'Struct. II: selective',
        ORANGE, '#FDF3EC')

    # Stage 3: Stratified enforcement & review
    box(ax, 0.522, 0.35, 0.216, 0.58,
        '3. Stratified Review',
        '$R_k=1$: sanction $e(w)$\n'
        '$R_k=0$: review $p_{\\mathrm{rev}}$\n'
        'R-Signal vs. R-Truth',
        GREEN, '#EEF8F4')

    # Stage 4: Estimator, filter & dynamic control
    box(ax, 0.782, 0.35, 0.208, 0.58,
        '4. Estimation & Control',
        'Two-phase $\\hat{u}_w$\n'
        'Filter $(\\tau_f, \\lambda) \\to \\hat{u}_t$\n'
        'Dynamic fine $F_w(\\hat{u}_t)$',
        PINK, '#FAF1F6')

    # Bottom feedback bar representing 4-population replicator payoffs
    box(ax, 0.05, 0.020, 0.90, 0.205,
        'Closed-Loop Evolutionary Payoff & Welfare Feedback',
        'Dynamic fines $F_w, F_c$, litigation $y$, enforcement $w$, and honesty $z$ co-evolve\n'
        'under discounted social welfare $J(\\theta)$ and due-process cap $\\bar{L}_{\\mathrm{fp}}$',
        DARK, '#F4F6F8', lw=1.2, title_pad=0.025)

    # Forward chain arrows
    arrow(ax, (0.231, 0.63), (0.257, 0.63), BLUE, '$S_k$', (0.244, 0.72))
    arrow(ax, (0.487, 0.63), (0.513, 0.63), ORANGE, '$R_k$', (0.500, 0.72))
    arrow(ax, (0.747, 0.63), (0.773, 0.63), GREEN, '$(R,Z)$', (0.760, 0.72))

    # Feedback arrows
    arrow(ax, (0.886, 0.340), (0.865, 0.235), PINK, 'Fine $F_w$', (0.930, 0.288))
    arrow(ax, (0.630, 0.340), (0.630, 0.235), GREEN, 'Costs', (0.630, 0.288))
    arrow(ax, (0.145, 0.235), (0.116, 0.340), BLUE, 'Payoff $\\Delta U$', (0.075, 0.288))
    arrow(ax, (0.372, 0.235), (0.372, 0.340), ORANGE, 'Honesty $\\dot{z}$', (0.422, 0.288))

    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
    fig.savefig(OUT_FIG / 'fig0_system_architecture.pdf', dpi=300, bbox_inches='tight', pad_inches=0.04)
    fig.savefig(OUT_FIG / 'fig0_system_architecture.png', dpi=200, bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)
    print('Saved fig0_system_architecture.{pdf,png}')


if __name__ == '__main__':
    main()
