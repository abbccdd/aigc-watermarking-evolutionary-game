"""Write the matched-budget T2 longtable from the executed GPU results."""
import json

from t2_theory import OUT


METHOD_LABELS = {
    'HT': r'HT+RG',
    'TwoPhase_Hajek': r'Two-Phase H\'ajek',
    'WOR_Stratified': r'WOR Stratified',
    'EMA_fixed': r'Fixed EMA',
    'Adaptive_Kalman': r'Adaptive Kalman',
    'Adaptive_Xi': r'Adaptive Review ($\xi_t$)',
    'Empirical_Bayes_Shrink': r'Empirical Bayes Shrinkage',
    'RTruth_Neyman': r'\textsc{R-Truth} Neyman',
    'Fixed_Shrink_35': r'Fixed 35\% Shrinkage',
    'Report_reference': r'Raw Report (Ref.)$^{\dagger}$',
    'Oracle_truth_reference': r'Oracle Truth (Ref.)$^{\dagger}$',
}
OUTPUT = OUT/'tables'/'table5_t2_deepening_summary.tex'


def latex_method(method):
    return METHOD_LABELS.get(method, method.replace('_', r'\_'))


def row_cells(row):
    effect = row['paired_J_minus_HT']
    low,high = effect['ci95']
    return (f"{row['mse_controller']:.5f} & {row['J']:.5f} & "
            f"${effect['mean']:+.5f}$ & $[{low:+.5f},\\,{high:+.5f}]$")


def make_table(gpu):
    lines = [
        r'% Preamble requires \usepackage{booktabs,longtable}.',
        r'\begingroup',
        r'\scriptsize',
        r'\renewcommand{\arraystretch}{0.94}',
        r'\setlength{\tabcolsep}{4pt}',
        r'\begin{longtable}{@{}lrrrr@{}}',
        r'\caption{Complete closed-loop estimator and controller benchmark at the finest step ($\Delta t=0.00625$).}'
        r'\label{tab:t2-deepening-summary}\\',
        r'\toprule',
        r'Method & $\mathrm{MSE}_{\rm ctrl}$ & $J$ & $J-J_{\rm HT+RG}$ & Paired 95\% CI \\',
        r'\midrule',
        r'\endfirsthead',
        r'\toprule',
        r'Method & $\mathrm{MSE}_{\rm ctrl}$ & $J$ & $J-J_{\rm HT+RG}$ & Paired 95\% CI \\',
        r'\midrule',
        r'\endhead',
        r'\midrule',
        r'\multicolumn{5}{r}{Continued on the next page} \\',
        r'\endfoot',
        r'\bottomrule',
        r'\endlastfoot',
    ]
    cases = gpu['benchmark']
    for regime in ('fixed_honesty','evolving_honesty','proposition2'):
        for key,entry in cases.items():
            if entry['regime']!=regime:
                continue
            if regime=='proposition2':
                p = entry['parameters']
                heading = (fr'High-variance calibration, $z_0={p["z0"]:.2f}$, '
                           fr'$\xi={p["xi"]:.2f}$, $\xi_{{\mathrm{{inc}}}}={entry["xi_e2_bridge"]:.3f}$')
                methods = entry['methods']
            else:
                _,detector,attack,severity = key.split('__')
                honesty = regime.split('_')[0].capitalize()+' honesty'
                heading = f'{honesty}, {detector.upper()} ({attack}, {severity})'
                methods = entry['methods']
            lines.extend([r'\addlinespace[2pt]', r'\multicolumn{5}{@{}l}{\textbf{'+heading+r'}} \\*'])
            for index,method in enumerate(methods):
                row = entry['steps']['0.00625'][method]
                label = latex_method(method)
                row_end = r'\\*' if index<len(methods)-1 else r'\\'
                lines.append(f'{label} & {row_cells(row)} '+row_end)
    lines.extend([
        r'\end{longtable}',
        r'\noindent $J$ denotes mean discounted social welfare evaluated at calibrated expected review cost. '
        r'Intervals use 5,000 common-random-number pairs conditional on the selected ROC points and pilot-calibrated '
        r'policies; $\mathrm{MSE}_{\rm ctrl}$ is measured at audit refreshes.',
        r'$^\dagger$ Raw Report and Oracle Truth reproduce the benchmark observation rules '
        r'at the HT+RG nominal review rate; all other rows maintain matched expected review budgets.',
        r'\endgroup',
    ])
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    gpu = json.loads((OUT/'t2_gpu_closedloop_results.json').read_text(encoding='utf-8'))
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(make_table(gpu),encoding='utf-8')
    print(OUTPUT)
