"""Publication figure from the Module 3 source data and replay results."""
from pathlib import Path
import json
import os
import sys

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs'
QA = ROOT/'reviews/figure_qa'
STEM = 'fig_t2_5_minimal_resource_and_unified_switch'
SKILL = Path(os.environ.get('NATURE_FIGURE_SCRIPTS',
                           'C:/Users/20938/.codex/skills/nature-figure/scripts'))
sys.path.insert(0,str(SKILL))
from audit_panel_alignment import matplotlib_layout_manifest, require_matplotlib_panel_alignment

BLUE, ORANGE, GREEN, PINK, GOLD = '#0072B2','#D55E00','#009E73','#CC79A7','#E69F00'
GREY, DARK = '#64717B','#26313A'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
                     'font.size':9,'axes.labelsize':10,'axes.titlesize':11,
                     'xtick.labelsize':8.5,'ytick.labelsize':8.5,'legend.fontsize':8.5,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
                     'pdf.fonttype':42,'svg.fonttype':'none','ps.fonttype':42,'axes.axisbelow':True})


def legend(axis, handles, columns, y=1.04):
    axis.legend(handles=handles,loc='lower left',bbox_to_anchor=(0,y,1,.05),
                ncols=columns,frameon=False,mode='expand',borderaxespad=0.,
                handlelength=1.35,handletextpad=.4,columnspacing=.6,labelspacing=.45)


def budgets(axis,data,report):
    price,_,_,_,free,e2,sat,ht = data.T
    colors = ['#BADDEA',ORANGE,PINK]
    fills = axis.stackplot(price,np.ones_like(free),e2/free,sat/free,colors=colors,alpha=.84,
                           labels=['Free lower bound','Incentive cost','Full-review cost'])
    line, = axis.plot(price,ht/free,color=DARK,linestyle='--',linewidth=1.4,label='HT+RG')
    axis.plot(price,(free+e2+sat)/free,color=BLUE,linewidth=1.3)
    for edge in report['signal_phase_thresholds']:
        axis.axvline(edge,color=GREY,lw=.75,ls=':')
    axis.set(xscale='log',xlim=(price.min(),price.max()),
             xlabel='Signal review price / reference',ylabel='Budget / free lower bound')
    axis.set_xticks([1,4,16,64,256,1024],['1','4','16','64','256','1024'])
    axis.set(yticks=[1.,1.1,1.2,1.3],ylim=(.96,1.35))
    legend(axis,[*fills,line],2)


def neyman(axis,data):
    beta,pf0,pf1,pg0,pg1,u_e,u_dp,*_ = data.T
    shapes = []
    for color,free,governed,label in ((BLUE,pf0,pg0,'R = 0'),(ORANGE,pf1,pg1,'R = 1')):
        h, = axis.plot(beta,governed,color=color,lw=1.9,label=label)
        shapes.append(h)
        axis.plot(beta,free,color=color,lw=1.15,ls='--',alpha=.85)
    axis.set(xlim=(0,1),ylim=(0,1.045),xlabel='False-positive probability β',
             ylabel='Review probability')
    axis.set_xticks([0,.25,.5,.75,1])
    axis.set_yticks([0,.25,.5,.75,1])
    right = axis.twinx()
    shadow = []
    for mu,style,label in ((u_e,':','Incentive price'),(u_dp,'-.','DP price')):
        artist, = right.plot(beta,mu,color=GREY,ls=style,lw=1.25,label=label)
        shadow.append(artist)
    right.spines['right'].set_visible(True)
    right.spines['right'].set_color(GREY)
    right.tick_params(axis='y',colors=GREY)
    right.set(ylabel='Shadow price',ylim=(0,max(1.,u_e.max(),u_dp.max())*1.25))
    styles = [Line2D([],[],color=DARK,ls=style,label=label)
              for style,label in (('-','Governed'),('--','Free'))]
    legend(axis,[*shapes,*styles,*shadow],3)
    return right


def switch(axis,data,report):
    shares = data['attack_share']
    colors = (BLUE,ORANGE,GREEN)
    names = ('KGW','FFT','CNN')
    styles = ('-','--',':')
    lines = []
    stop_levels = [.70,.77,.85]
    for i,(key,entry) in enumerate(report['detectors'].items()):
        values = data['frontiers__'+key]
        for j,style in enumerate(styles):
            y = values[:,9+j].copy()
            y[(y<=0)|(y>43)] = np.nan
            axis.plot(shares,y,color=colors[i],ls=style,lw=(2.05,1.1,1.55)[j],
                      alpha=(.78,1.,1.)[j])
            root_key = ('stat','gov','stab_welfare')[j]
            if j!=1:
                gamma = entry['at_cost_ratio_2'][root_key][0]['gamma']
                axis.plot(gamma,2,marker=('o' if j==0 else 'D'),ms=3.4,ls='none',color=colors[i])
        cutoff = min(entry['signal_cutoffs'][n] for n in ('DP','E2'))
        if 0<cutoff<1:
            axis.plot([cutoff,1],[stop_levels[i]]*2,color=colors[i],lw=3.3,solid_capstyle='butt')
        lines.append(Line2D([],[],color=colors[i],lw=1.6,label=names[i]))
    axis.axhline(2,color='#919BA2',lw=.7)
    axis.set(xlim=(0,1.008),yscale='log',ylim=(.60,43),xlabel='Attack share γ',
             ylabel='Truth / Signal cost at equality')
    axis.set_xticks([0,.25,.5,.75,1])
    axis.set_yticks([1,2,5,10,30],['1','2','5','10','30'])
    axis.text(.025,.025,'Signal infeasible',transform=axis.transAxes,
              color=DARK,fontsize=8.5)
    kinds = [Line2D([],[],color=DARK,ls=s,label=label)
             for s,label in zip(styles,('Precision','Governance','Stable welfare'))]
    legend(axis,[*lines,*kinds],3)


def welfare(axis,data,report):
    # Change in discounted welfare from each ledger term, with paired CI on the total.
    rows = data['welfare_contrasts'][:4]
    pos, neg = np.zeros(len(rows)),np.zeros(len(rows))
    colors = [BLUE,'#84BAD9',ORANGE,GOLD,'#A9B1B7',GREEN]
    labels = ['Harm','Comply cost','Fine mean','Fine var.','Audit base','Review']
    ys = np.arange(len(rows))
    handles = []
    for j,(color,label) in enumerate(zip(colors,labels)):
        value = rows[:,j]
        left = np.where(value<0,neg,pos)
        handles.append(axis.barh(ys,value,left=left,height=.51,color=color,label=label))
        pos += np.maximum(value,0)
        neg += np.minimum(value,0)
    totals = np.array([[row['welfare']['mean'],*row['welfare']['ci95']] for row in report['contrasts'][:4]])
    yerr = totals[:,0]-totals[:,1]
    axis.errorbar(totals[:,0],ys+.27,xerr=yerr,color=DARK,fmt='o',ms=3,capsize=2,lw=.85)
    axis.axvline(0,color=GREY,lw=.7)
    label_map = {'Prop2 Xi vs HT': 'Baseline adaptive vs HT'}
    axis.set(yticks=ys,yticklabels=[label_map.get(row['label'], row['label']) for row in report['contrasts'][:4]],
             xlabel='Welfare change (dots show paired total and 95% CI)',ylim=(3.72,-.59))
    axis.set_xlim(min(neg)*1.07,max(pos)*1.12)
    axis.grid(False)
    axis.grid(axis='x',alpha=.25,color='#7C8791',linewidth=.5)
    axis.tick_params(axis='y',length=0,pad=5)
    legend(axis,handles,3)


def main():
    QA.mkdir(parents=True,exist_ok=True)
    result = json.loads((OUT/'module3_resource_theory.json').read_text(encoding='utf-8'))
    fig,axs = plt.subplots(2,2,figsize=(8.6,6.45))
    fig.subplots_adjust(left=.155,right=.909,bottom=.082,top=.825,wspace=.53,hspace=.78)
    a,b,c,d = axs.ravel()
    titles = ('Signal budget decomposition','Truth review allocation',
              'Technology switching boundaries','Discounted welfare decomposition')
    for i,(ax,title) in enumerate(zip(axs.flat,titles)):
        label = chr(97+i)
        ax.set_gid(label)
        ax.text(0,1.27,f'({label})',transform=ax.transAxes,fontsize=11,fontweight='bold')
        ax.text(.15,1.27,title,transform=ax.transAxes,fontsize=11,fontweight='bold')
        ax.grid(axis='y',alpha=.25,color='#7C8791',linewidth=.5)
    with np.load(OUT/'module3_resource_theory.npz') as data:
        budgets(a,data['signal_phases'],result['allocations'])
        right = neyman(b,data['neyman_stress'])
        switch(c,data,result['frontiers'])
        welfare(d,data,result['welfare'])
    fig.canvas.draw()
    audit = require_matplotlib_panel_alignment(fig,exclude_axes=[right],strict=True)
    manifest = matplotlib_layout_manifest(fig,exclude_axes=[right])
    anchors = np.array([ax.texts[0].get_window_extent().p0-ax.bbox.p0 for ax in axs.flat])*72/fig.dpi
    deviations = np.ptp(anchors,axis=0)
    assert deviations.max()<=1.5, deviations
    for panel,ax in zip(manifest['panels'],axs.flat):
        artist = ax.texts[0]
        xy = artist.get_transform().transform(artist.get_position())*72/fig.dpi
        panel.update(panel_label=artist.get_text().strip('()'),panel_label_anchor_pt=xy.tolist())
    (QA/f'{STEM}.layout.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    audit['parenthesized_panel_label_anchor_range_pt'] = deviations.tolist()
    (QA/f'{STEM}.alignment.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    fig.savefig(OUT/'figures'/f'{STEM}.pdf',dpi=300,bbox_inches='tight',pad_inches=.1)
    fig.savefig(OUT/'figures'/f'{STEM}.png',dpi=200,bbox_inches='tight',pad_inches=.1)
    plt.close(fig)


if __name__=='__main__':
    main()
