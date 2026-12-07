"""Publication figures generated exclusively from the audited T2 arrays."""
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from t2_theory import DETECTORS, OUT


QA = OUT.parent/'reviews'/'figure_qa'
FIG = OUT/'figures'
SKILL = Path('C:/Users/20938/.codex/skills/nature-figure/scripts')
sys.path.insert(0,str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment

BLUE, ORANGE, GREEN, PINK, GOLD = '#0072B2','#D55E00','#009E73','#CC79A7','#E69F00'
GREY = '#4B5761'

mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
                     'font.size':9, 'axes.labelsize':10,
                     'axes.titlesize':10,'xtick.labelsize':8.5,'ytick.labelsize':8.5,
                     'legend.fontsize':8.5,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.linewidth':.65,'lines.linewidth':1.55,
                     'pdf.fonttype':42,'svg.fonttype':'none','ps.fonttype':42,'axes.axisbelow':True})


def layout(titles):
    fig, ax = plt.subplots(2,2,figsize=(183/25.4,6.0))
    fig.subplots_adjust(left=.11, right=.975, bottom=.11, top=.85, wspace=.39, hspace=.75)
    for i,(axis,title) in enumerate(zip(ax.flat,titles)):
        axis.set_gid(chr(97+i))
        axis.text(0,1.285,f'({chr(97+i)})',transform=axis.transAxes,fontsize=11,fontweight='bold')
        axis.text(.145,1.29,title,transform=axis.transAxes,fontsize=10,fontweight='bold')
        axis.grid(axis='y',alpha=.25,color='#7C8791',linewidth=.5)
        axis.margins(x=.035)
    return fig,ax.ravel()


def export(fig, stem):
    fig.canvas.draw()
    audit = require_matplotlib_panel_alignment(fig,strict=True)
    # The installed auditor detects bare letters. Verify the rendered parenthesized anchors.
    px_per_pt = fig.dpi/72
    anchors = np.array([axis.texts[0].get_window_extent().p0-axis.bbox.p0
                        for axis in fig.axes])/px_per_pt
    deviations = np.ptp(anchors,axis=0)
    if np.max(deviations)>1.5:
        raise ValueError(f'Parenthesized panel labels are misaligned: {deviations} pt')
    audit['parenthesized_panel_label_anchor_range_pt'] = deviations.tolist()
    (QA/f'{stem}.alignment.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    fig.savefig(FIG/f'{stem}.pdf', dpi=300, bbox_inches='tight', pad_inches=.10)
    fig.savefig(FIG/f'{stem}.png', dpi=200, bbox_inches='tight', pad_inches=.10)
    plt.close(fig)


def above(axis, columns=3):
    axis.legend(loc='lower left', bbox_to_anchor=(0,1.01,1,.12), ncols=columns,
                mode='expand', frameon=False, borderaxespad=0, handlelength=1.35,
                columnspacing=.9, handletextpad=.45)


def fisher(data):
    fig,(a,b,c,d)=layout(['Variance at the same nominal rate','Information retained',
                          'Empty review and finite-sample risk','Worst-case regular variance'])
    u,p,risks,worst = [data[k] for k in ('finite_u','finite_p','finite_risk','worsts')]
    for y,label,color,style in [(data['ht'],'HT + RG',GREY,'-'),(data['crlb'],'CRLB',BLUE,'--'),
                                (risks[:,2],'WOR',GREEN,'-')]:
        a.plot(u,y,label=label,color=color,ls=style)
    a.set(xlabel='Violation prevalence $u$',ylabel='Variance of prevalence estimate',ylim=(0,.38))
    above(a)
    b.plot(u,data['psi'],color=BLUE)
    b.plot(u,risks[:,3],color=ORANGE,ls='--',label=r'$\Pr(M=0,\ L>0)$')
    b.lines[0].set_label(r'$\psi_{\mathrm{info}}$')
    b.set(xlabel='Violation prevalence $u$',ylabel='Fraction or probability',ylim=(0,1.05))
    above(b,2)
    c.plot(u,risks[:,1],label='Hájek MSE',color=BLUE)
    c.plot(u,risks[:,0],label='Hájek bias',color=ORANGE)
    c.plot(u,risks[:,2],label='WOR MSE',color=GREEN,ls='--')
    c.axhline(0,color=GREY,lw=.6)
    c.set(xlabel='Violation prevalence $u$',ylabel='Exact risk or bias',ylim=(-.032,.125))
    above(c)
    d.plot(p,worst[:,0,1]/worst[:,1,1],color=BLUE)
    d.axhline(1,color=GREY,lw=.75,ls=':')
    d.set(xscale='log',xlabel=r'Nominal review probability $p$',ylabel='Worst HT / worst CRLB')
    export(fig,'fig_t2_1_fisher_crlb_and_minimax')


def acquisition(data, report):
    fig,(a,b,c,d)=layout(['Neyman review allocation','Precision-only technology switch',
                          'Empirical score mixtures','Fixed-sample saturation'])
    gamma=data['acquisition_gammas']
    example=data['acquisition_gamma__cnn__composite']
    a.plot(gamma,example[:,10],color=BLUE,label='Truth R=0')
    a.plot(gamma,example[:,11],color=GREEN,label='Truth R=1')
    a.plot(gamma,example[:,9],color=GREY,ls='--',label='Signal R=0')
    a.set(xlabel=r'CNN attacked share $\gamma_{\mathrm{rem}}$',ylabel='Optimal review probability',ylim=(0,1.14))
    above(a)
    x,r,s=(data[k] for k in ('acquisition_gap','acquisition_cost_ratio','acquisition_surface'))
    b.grid(False)
    b.contourf(x,r,s,levels=[-30,0,30],colors=['#CDE8DF','#F7DDCB'])
    b.contour(x,r,s,levels=[0],colors=[GREY],linewidths=1.3)
    b.text(.065,.67,'Truth cheaper',color='#005942')
    b.text(.65,7.0,'Signal cheaper',color='#873100')
    b.set(yscale='log',xlabel=r'Detector gap $\alpha_w-\beta_w$',ylabel=r'Cost ratio $c_{\mathrm{truth}}/c_{\mathrm{sig}}$')
    for detector,label,color in zip(DETECTORS,['KGW','FFT','CNN'],[BLUE,ORANGE,GREEN]):
        ar=data['acquisition_gamma__'+detector]
        finite=np.isfinite(ar[:,6]) & np.isfinite(ar[:,7])
        c.plot(gamma,np.divide(ar[:,6],ar[:,7],out=np.full(len(ar),np.nan),where=finite),color=color,label=label)
    c.axhline(1.,color=GREY,ls=':',lw=.8)
    c.set(yscale='log',xlabel=r'Attacked share $\gamma_{\mathrm{rem}}$',ylabel='Signal / Truth budget')
    above(c)
    V=data['acquisition_V']
    fixed=data['acquisition_fixed__kgw__paraphrase']
    for i,label,color in [(0,'HT',GREY),(1,'Two-phase',BLUE),(2,'Truth',GREEN)]:
        d.plot(V,fixed[:,i+7],label=label,color=color,ls='--',alpha=.75)
        d.plot(V,fixed[:,i],color=color)
    floor=report['detectors']['kgw__paraphrase']['fixed_n_precision_floor'][1]
    d.axvline(floor,color=BLUE,ls=':',lw=.9)
    d.set(xscale='log',yscale='log',xlabel='Target variance $V$',ylabel='Minimum acquisition budget',ylim=(.5,350))
    above(d)
    export(fig,'fig_t2_2_info_acquisition_and_phase_transition')


def paired_errorbar(axis, x, moments, color, label, fmt='o-'):
    y = np.array([v['mean'] for v in moments])
    low, high = np.array([v['ci95'] for v in moments]).T
    axis.errorbar(x,y,yerr=[y-low,high-y],color=color,fmt=fmt,ms=3.4,capsize=2,label=label)


def hopf(data, result, theory):
    fig,(a,b,c,d) = layout(['First spectral crossing','Unbiased filter at long memory',
                            'Paired response by filter ratio','Late paired compliance RMS'])
    full, boundary = ('endogenous_w','w_equals_1')
    for gain,color in [(2,BLUE),(4,ORANGE),(8,GREEN)]:
        cells = [row for row in result['ledger'][full]['conditions'] if row['k']==gain and row['shrink']>0]
        a.plot([v['ratio'] for v in cells],[v['abscissa'] for v in cells],color=color,marker='o',ms=3,
               label=fr'$k_w={gain}$')
    a.axhline(0,color=GREY,lw=.65)
    a.axvline(1,color=GREY,lw=.7,ls=':')
    a.set(xlabel=r'Filter ratio $\tau_f/\tau_{\mathrm{crit}}$',ylabel='4D spectral abscissa')
    above(a)
    for name,label,color,style in ((full,'Endogenous',BLUE,'-'),(boundary,r'$w=1$',ORANGE,'--'),
                                   ('frozen_stress_witness','Stress calibration',GREY,':')):
        ts = theory[f'ledger_unbiased_tau__{name}']
        b.plot(ts,theory[f'ledger_unbiased_surface__{name}'][:,20],color=color,ls=style,label=label)
    b.axhline(0,color=GREY,lw=.65)
    b.set(xscale='log',xlabel=r'Filter time constant $\tau_f$',ylabel=r'Abscissa at $\lambda=0$, $k_w=4$')
    above(b)
    tt = data['ledger_time']
    for name,index,label,color,style in ((full,10,'4D, 0.25',BLUE,'--'),
                                        (full,14,'4D, 3',BLUE,'-'),
                                        (boundary,14,r'$w=1$, 3',ORANGE,'-')):
        c.plot(tt,data['ledger_response__'+name][index,:,0],color=color,ls=style,label=label)
    c.axhline(0,color=GREY,lw=.6)
    c.set(xlabel='Time',ylabel=r'Mean paired $\Delta x_w/2$')
    above(c,3)
    for name,prefix,color in ((full,'4D',BLUE),(boundary,r'$w=1$',ORANGE)):
        cells = [v for v in result['ledger'][name]['conditions'] if v['k']==4]
        for symbol,label,subset in [('o-',prefix,cells[:5]),('s--',prefix+' unbiased',cells[5:])]:
            paired_errorbar(d,[v['ratio'] for v in subset],[v['late_rms']['x'] for v in subset],
                            color,label,symbol)
    d.axvline(1,color=GREY,ls=':',lw=.8)
    d.set(xlabel=r'Filter ratio $\tau_f/\tau_{\mathrm{crit}}$',ylabel='RMS with 95% paired CI')
    above(d,2)
    export(fig,'fig_t2_3_filter_phase_shift_hopf')


def benchmark(result):
    fig,(a,b,c,d) = layout(['Control-estimate error','Filtering and welfare',
                            'Adaptive review effect','Matched review budgets'])
    cases = result['benchmark']
    keys = [key for key in cases if key.startswith('fixed_honesty__')]
    labels = ['KGW M','KGW S','FFT M','FFT S','CNN M','CNN S']
    loc = np.arange(len(keys))
    for regime,marker,shift in [('fixed','o',-.16),('evolving','s',.16)]:
        stats = [cases[key.replace('fixed_honesty',f'{regime}_honesty')]['steps']['0.00625'] for key in keys]
        for j,(name,label,color) in enumerate([('HT','HT',GREY),('EMA_fixed','EMA',BLUE),
                                                ('Adaptive_Kalman','Kalman',GREEN),
                                                ('Empirical_Bayes_Shrink','EB',PINK)]):
            offset = (j-1.5)*.075
            a.scatter([row[name]['mse_controller'] for row in stats],loc+shift+offset,
                      color=color,marker=marker,s=15,label=label if regime=='fixed' else None)
            if name=='HT':
                continue
            effects = [row[name]['paired_J_minus_HT'] for row in stats]
            means = np.array([entry['mean'] for entry in effects])
            lower,upper = np.array([entry['ci95'] for entry in effects]).T
            b.errorbar(means,loc+shift+offset,xerr=[means-lower,upper-means],color=color,
                       fmt=marker,ms=3,capsize=2,label=label if regime=='fixed' else None)
        effects = [row['Adaptive_Xi']['paired_J_minus_HT'] for row in stats]
        means = np.array([entry['mean'] for entry in effects])
        lower,upper = np.array([entry['ci95'] for entry in effects]).T
        c.errorbar(means,loc+shift,xerr=[means-lower,upper-means],color=ORANGE if regime=='fixed' else BLUE,
                   fmt=marker,ms=3.5,capsize=2,label=regime.capitalize())
        # Show the signed range over all nine mean gaps, one interval per scenario and regime.
        limits = np.array([[min(row[m]['paired_review_cost_minus_HT']['mean'] for m in result['methods']),
                            max(row[m]['paired_review_cost_minus_HT']['mean'] for m in result['methods'])]
                           for row in stats])*1000
        middle = limits.mean(axis=1)
        d.errorbar(middle,loc+shift,xerr=(limits[:,1]-limits[:,0])/2,
                   fmt='none',color=ORANGE if regime=='fixed' else BLUE,capsize=2,
                   label=regime.capitalize())
    for ax in (a,b,c,d):
        ax.set(yticks=loc,yticklabels=labels,ylim=(5.5,-.5))
    for ax in (b,c,d):
        ax.axvline(0,color=GREY,lw=.65)
    a.set_xlabel('Control MSE')
    b.set_xlabel(r'Paired $J-J_{\mathrm{HT}}$ (95% CI)')
    c.set_xlabel(r'Paired $J-J_{\mathrm{HT}}$ (95% CI)')
    d.set_xlabel(r'Mean review cost gap ($\times 10^{-3}$)')
    for ax,ncol in ((a,4),(b,3),(c,2),(d,2)):
        above(ax,ncol)
    export(fig,'fig_t2_4_empirical_closedloop_benchmark')


def main():
    FIG.mkdir(exist_ok=True)
    QA.mkdir(exist_ok=True)
    gpu=json.loads((OUT/'t2_gpu_closedloop_results.json').read_text(encoding='utf8'))
    with np.load(OUT/'t2_theory_arrays.npz') as theory, np.load(OUT/'t2_gpu_closedloop_arrays.npz') as results:
        fisher(theory)
        acquisition(results,gpu['empirical_acquisition'])
        hopf(results,gpu,theory)
        benchmark(gpu)


if __name__=='__main__':
    main()
