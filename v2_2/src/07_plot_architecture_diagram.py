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
    'font.size': 8.5,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})


def box(ax, x, y, w, h, title, body, edge, fill, lw=1.15, title_pad=0.032):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle='round,pad=0.008,rounding_size=0.015',
        facecolor=fill, edgecolor=edge, linewidth=lw, zorder=2
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h - title_pad, title, ha='center', va='top',
            fontsize=8.2, fontweight='bold', color=edge, zorder=3)
    ax.text(x + w / 2, y + (h - title_pad - 0.045) / 2, body, ha='center', va='center',
            fontsize=7.0, color=DARK, linespacing=1.36, zorder=3)


def arrow(ax, p1, p2, color=SLATE, label=None, lpos=(0, 0), rad=0.0, ls='-'):
    arr = FancyArrowPatch(
        p1, p2, arrowstyle='-|>,head_length=4.5,head_width=2.8',
        connectionstyle=f'arc3,rad={rad}', color=color, linewidth=1.2,
        linestyle=ls, zorder=4
    )
    ax.add_patch(arr)
    if label:
        ax.text(lpos[0], lpos[1], label, ha='center', va='center',
                fontsize=7.0, color=color,
                bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.92),
                zorder=5)


def main():
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.6, 3.25))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # Stage 1: Platform compliance & noisy signal
    box(ax, 0.012, 0.34, 0.206, 0.56,
        '1. Platform & Detection',
        'Compliance $(a_w, a_c)\\in\\{0,1\\}^2$\n'
        'Shares $(x_w, x_c)$, coupling $D$\n'
        'Attack $\\gamma_{\\mathrm{rem}}$, cutoff $\\tau_{\\mathrm{det}}$\n'
        'Signal $S_k\\in\\{0,1\\}$: $(\\alpha_k, \\beta_k)$',
        BLUE, '#F0F6FA')

    # Stage 2: Auditor collusion chain
    box(ax, 0.268, 0.34, 0.206, 0.56,
        '2. Auditor Reporting',
        'Honest ($z$) vs. collusive ($1-z$)\n'
        'Suppression hazard $h_k=\\eta_k(1-z)$\n'
        'Struct. I: uniform suppression\n'
        'Struct. II: selective bribery\n'
        'Observable report $R_k\\in\\{0,1\\}$',
        ORANGE, '#FDF3EC')

    # Stage 3: Stratified enforcement & review
    box(ax, 0.526, 0.34, 0.214, 0.56,
        '3. Stratified Verification',
        '$R_k=1$: enforcement $e(w)$\n'
        '$R_k=0$: review rate $p_{\\mathrm{rev}}=w\\xi$\n'
        'R-Signal: audit $R=0$ only\n'
        'R-Truth: verify $a_k$ on $R\\in\\{0,1\\}$\n'
        'Strata rates $(p_0, p_1)$',
        GREEN, '#EEF8F4')

    # Stage 4: Estimator, filter & dynamic control
    box(ax, 0.790, 0.34, 0.198, 0.56,
        '4. Estimation & Control',
        'Debias $(R_i,Z_i,S_i) \\to \\hat{u}_w$\n'
        'HT+RG, MLE, WOR, Truth\n'
        'Filter $(\\tau_f, \\lambda) \\to \\hat{u}_t$\n'
        'Dynamic fine $F_w(\\hat{u}_t)$',
        PINK, '#FAF1F6')

    # Bottom feedback bar representing 4-population replicator payoffs
    box(ax, 0.09, 0.025, 0.82, 0.19,
        'Closed-Loop Evolutionary Payoff & Welfare Feedback',
        'Fines $F_w, F_c$, creator litigation $y$, regulator intensity $w$, and auditor honesty $z$ co-evolve\n'
        'via replicator / Itô logit-SDEs under discounted welfare $J(\\theta)$ and due-process cap $\\bar{L}_{\\mathrm{fp}}$',
        DARK, '#F4F6F8', lw=1.0, title_pad=0.022)

    # Forward chain arrows (gaps: 0.218->0.268, 0.474->0.526, 0.740->0.790)
    arrow(ax, (0.227, 0.62), (0.259, 0.62), BLUE, '$S_k$', (0.243, 0.68))
    arrow(ax, (0.483, 0.62), (0.517, 0.62), ORANGE, '$R_k$', (0.500, 0.68))
    arrow(ax, (0.749, 0.62), (0.781, 0.62), GREEN, 'Sample', (0.765, 0.68))

    # Feedback arrows between y=0.332 and y=0.223
    arrow(ax, (0.889, 0.330), (0.865, 0.225), PINK, 'Penalty $F_w$', (0.922, 0.278))
    arrow(ax, (0.633, 0.330), (0.633, 0.225), GREEN, 'Costs & sanctions', (0.633, 0.278))
    arrow(ax, (0.145, 0.225), (0.115, 0.330), BLUE, 'Payoff $\\Delta U$', (0.088, 0.278))
    arrow(ax, (0.371, 0.225), (0.371, 0.330), ORANGE, 'Honesty $\\dot{z}$', (0.408, 0.278))

    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
    fig.savefig(OUT_FIG / 'fig0_system_architecture.pdf', dpi=300, bbox_inches='tight', pad_inches=0.04)
    fig.savefig(OUT_FIG / 'fig0_system_architecture.png', dpi=200, bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)
    print('Saved fig0_system_architecture.{pdf,png}')


if __name__ == '__main__':
    main()
