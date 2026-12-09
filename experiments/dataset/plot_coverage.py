"""Three-panel dataset coverage figure matching the supplied reference layout."""
import argparse
import json
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize

STATES=['clean','CO','CHO','NH2','CO_NH2','CHO_NH2','CONH2','HCONH2']
LABELS=['Clean','CO','CHO',r'NH$_2$',r'CO + NH$_2$',r'CHO + NH$_2$',r'CONH$_2$',r'HCONH$_2$']
COLORS={'train':'#4779AB','val':'#26883A','test':'#ED6580'}

def name(s):
    formula,facet=s.rsplit('_',1)
    formula=formula.replace('_fcc','').replace('_hex',' (hex.)')
    for digit in '123':formula=formula.replace(digit,'$_'+digit+'$')
    return formula+' ('+facet+')'

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    root=Path(a.dataset);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    summary=json.loads((root/'summary.json').read_text());rows=json.loads((root/'frames.json').read_text());splits=json.loads((root/'splits.json').read_text())['assignments']
    order=['AlCo_111','AlNi3_110','AuGa2_111','Co3Ti_100','CoGa3_101','Cu3Ga_100','Cu_fcc_100','Cu_fcc_111','GaMo3_100','GaPd3_111','GaPt3_100','Ni3Zn_100','Rh_111','InNi_110','Mo3Pd_100','Ni3Sn_hex_110','Au_100','CuPd_110','Mn2Ti_101']
    assert set(order)==set(splits)
    counts=Counter((r['surface'],r['state']) for r in rows)
    matrix=np.array([[counts[s,t] for t in STATES] for s in order]);total=matrix.sum(axis=1)
    assert matrix.sum()==len(rows)==summary['frames']
    plt.rcParams.update({'font.family':'Arial','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig=plt.figure(figsize=(9.3,10.5))
    gs=fig.add_gridspec(2,2,width_ratios=[1,1.7],height_ratios=[1,2.8],left=.145,right=.97,top=.945,bottom=.09,hspace=.43,wspace=.38)
    ax=fig.add_subplot(gs[0,0]);fig.text(.075,.975,'a',weight='bold',fontsize=14)
    ax.set_title('Dataset partition',loc='left',pad=15)
    split_order=['train','val','test'];n=[sum(r['split']==s for r in rows) for s in split_order]
    ax.bar(range(3),n,color=[COLORS[s] for s in split_order],width=.62)
    ax.set_xticks(range(3),['Train','Val.','Test']);ax.set_ylabel('OPT frames');ax.set_ylim(0,max(n)*1.30)
    for i,s in enumerate(split_order):
        ns=len(summary['split_counts'][s]['surfaces'])
        ax.text(i,n[i]+max(n)*.025,f'{ns} surfaces\n{n[i]:,}\n({100*n[i]/len(rows):.1f}%)',ha='center',va='bottom',fontsize=8)
    ax.ticklabel_format(axis='y',style='plain');ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter('{x:,.0f}'))
    ax=fig.add_subplot(gs[0,1]);fig.text(.415,.975,'b',weight='bold',fontsize=14)
    ax.set_title('Coverage by structural state',loc='left',pad=15)
    bottom=np.zeros(8)
    for s in split_order:
        v=np.array([sum(r['state']==t and r['split']==s for r in rows) for t in STATES])
        ax.bar(range(8),v,bottom=bottom,color=COLORS[s],label={'train':'Training','val':'Validation','test':'Test'}[s],width=.72);bottom+=v
    ax.set_xticks(range(8),LABELS,rotation=38,ha='right');ax.set_ylabel('OPT frames');ax.set_ylim(0,max(bottom)*1.27)
    for i,x in enumerate(bottom):ax.text(i,x+max(bottom)*.025,f'{int(x):,}',ha='center',va='bottom',fontsize=8)
    ax.legend(frameon=False,ncol=3,loc='upper left',handlelength=1,columnspacing=1.1,fontsize=8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter('{x:,.0f}'))
    sub=gs[1,:].subgridspec(1,2,width_ratios=[4.4,1.1],wspace=.13)
    heat=fig.add_subplot(sub[0,0]);bar=fig.add_subplot(sub[0,1],sharey=heat)
    fig.text(.075,.655,'c',weight='bold',fontsize=14);fig.text(.145,.655,'Surface–state coverage',fontsize=10)
    cmap=LinearSegmentedColormap.from_list('coverage',['#F4F8FB','#B7D0E3','#5E96BD','#0C3D5B'])
    norm=Normalize(vmin=0,vmax=int(matrix.max()));im=heat.imshow(matrix,aspect='auto',cmap=cmap,norm=norm)
    heat.set_xticks(range(8),LABELS,rotation=38,ha='right');heat.set_yticks(range(len(order)),[name(s) for s in order])
    heat.tick_params(axis='both',length=0);heat.spines['left'].set_visible(False);heat.spines['bottom'].set_visible(False)
    heat.set_xticks(np.arange(-.5,8,1),minor=True);heat.set_yticks(np.arange(-.5,19,1),minor=True);heat.grid(which='minor',color='white',lw=.6);heat.tick_params(which='minor',length=0)
    for i in range(19):
        for j in range(8):heat.text(j,i,str(matrix[i,j]),ha='center',va='center',fontsize=7.5,color='white' if norm(matrix[i,j])>.54 else '#152A38')
    for edge in [12.5,15.5]:heat.axhline(edge,color='white',lw=2.2)
    # A true linear scale: no saturation at the old 200-frame ceiling.
    hp=heat.get_position()
    cax=fig.add_axes([hp.x1-hp.width*.40,hp.y1+.021,hp.width*.40,.009])
    cb=fig.colorbar(im,cax=cax,orientation='horizontal')
    cb.ax.xaxis.set_ticks_position('bottom');cb.ax.xaxis.set_label_position('top')
    cb.set_label('Frames per surface–state',fontsize=8,labelpad=5);cb.ax.tick_params(labelsize=7,length=2);cb.outline.set_visible(False)
    bar.barh(range(19),total,color=[COLORS[splits[s]] for s in order],height=.74)
    bar.tick_params(axis='y',left=False,labelleft=False);bar.spines['left'].set_visible(False);bar.set_xlabel('Total frames');bar.set_xlim(0,max(total)*1.3)
    bar.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3));bar.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter('{x:,.0f}'));bar.tick_params(axis='x',labelsize=7)
    for i,v in enumerate(total):bar.text(v+max(total)*.025,i,f'{v:,}',va='center',fontsize=7.5)
    fig.text(.145,.025,f'{len(order)} surfaces | 152 OPT systems | {summary["calculations"]} normal segments | {len(rows):,} frames',fontsize=9)
    for suffix in ['png','pdf','svg']:fig.savefig(out/('dataset_coverage_abc.'+suffix),dpi=300,facecolor='white',bbox_inches='tight')
    plt.close(fig)
    (out/'dataset_coverage_abc.json').write_text(json.dumps(dict(dataset=str(root),surface_order=order,states=STATES,matrix=matrix.tolist(),surface_totals=total.tolist(),split_frames=dict(zip(split_order,n)),total_frames=len(rows),color_scale='linear 0 to '+str(matrix.max())),indent=2),encoding='utf-8')

if __name__=='__main__':main()
