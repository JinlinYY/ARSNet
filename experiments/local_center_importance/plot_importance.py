"""Unified local-center importance -> hypothesis -> matched DFT figure."""
import datetime as dt
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from ase.geometry import find_mic
from ase.data import chemical_symbols
from analyze_importance import PROJECT,ROOT,read,write

BLUE='#0072B2';ORANGE='#D55E00';GREEN='#009E73';BLACK='#181818'
DISC=PROJECT/'results/mechanism_discovery_20261009'
FIG=ROOT/'figures'
STATE={'CO_NH2':'CO + NH$_2$','CHO_NH2':'CHO + NH$_2$'}

def label(s):
    return {'AlCo_111':'AlCo (111)','AuGa2_111':'AuGa$_2$ (111)','AlNi3_110':'AlNi$_3$ (110)'}[s]

def style():
    plt.rcParams.update({'font.family':'Arial','font.size':5.7,'axes.labelsize':5.8,'axes.titlesize':6.1,
        'xtick.labelsize':5.1,'ytick.labelsize':5.1,'legend.fontsize':5.2,
        'text.color':BLACK,'axes.labelcolor':BLACK,'xtick.color':BLACK,'ytick.color':BLACK,
        'font.weight':'normal','axes.titleweight':'normal','axes.linewidth':.6,
        'xtick.major.width':.6,'ytick.major.width':.6,'xtick.major.size':2,'ytick.major.size':2,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})

def heading(ax,letter,title):
    ax.set_title(title,loc='left',pad=5)
    ax.annotate(letter,xy=(0,1),xycoords='axes fraction',xytext=(-11,5),textcoords='offset points',fontsize=8,fontweight='bold',va='bottom')

def atom_names(r):
    names={};nr=nc=0;met=0
    for i,(z,role) in enumerate(zip(r['numbers'],r['roles'])):
        if role==0:
            names[i]='C' if z==6 else ('O' if z==8 else 'H$_C$')
        elif role==1:
            if z==7:names[i]='N'
            else:nr+=1;names[i]='H$_{N'+str(nr)+'}$'
        else:met+=1;names[i]=chemical_symbols[z]+str(met)
    return names

def node_map(ax,r):
    p=np.array(r['positions']);cell=np.array(r['cell']);z=np.array(r['numbers']);roles=np.array(r['roles'])
    c=int(np.flatnonzero((z==6)&(roles==0))[0]);n=int(np.flatnonzero((z==7)&(roles==1))[0])
    normal=np.cross(cell[0],cell[1]);normal/=np.linalg.norm(normal)
    ex=find_mic(p[c]-p[n],cell,r['pbc'])[0];ex-=normal*np.dot(ex,normal);ex/=np.linalg.norm(ex);ey=np.cross(normal,ex)
    v=find_mic(p-p[n],cell,r['pbc'])[0]
    for anchor,role in [(c,0),(n,1)]:
        ids=np.flatnonzero(roles==role);v[ids]=v[anchor]+find_mic(p[ids]-p[anchor],cell,r['pbc'])[0]
    xy=np.c_[v@ex,v@ey];score=np.abs(r['node_signed_eV']);score/=score.max();names=atom_names(r)
    local=np.array(r['local_indices']);edges=np.array(r['directed_edges_local_receiver_sender']);es=np.abs(r['edge']['signed_eV'])
    # Most influential directed messages, projected using their periodic images.
    unique={}
    for idx in np.argsort(-es):
        a,b=map(int,local[edges[idx]]);key=tuple(sorted((a,b)))
        if key not in unique:unique[key]=es[idx]
        if len(unique)>=6:break
    for (a,b),importance in unique.items():
        vv=find_mic(p[b]-p[a],cell,r['pbc'])[0];end=xy[a]+np.array([vv@ex,vv@ey])
        ax.plot([xy[a,0],end[0]],[xy[a,1],end[1]],color=BLUE,lw=.35+.8*importance/es.max(),alpha=.6,zorder=1)
    order=np.argsort(p@normal)
    for i in order:
        ax.scatter(*xy[i],s=13+16*score[i] if roles[i]>=2 else 25+16*score[i],c=[score[i]],cmap='YlOrBr',vmin=0,vmax=1,
            edgecolors=BLACK if roles[i]<2 else '#66747A',linewidths=.45 if roles[i]<2 else .25,zorder=2+int(roles[i]<2))
    offsets={'C':(-8,-10),'O':(3,7),'N':(-3,10)}
    for i in np.flatnonzero((roles<2)&(z!=1)):
        ax.annotate(names[i],xy[i],xytext=offsets[names[i]],textcoords='offset points',fontsize=5.4,zorder=5)
    for rank,i in enumerate(sorted(np.flatnonzero(roles==2),key=lambda j:-score[j])[:2]):
        ax.annotate(names[i],xy[i],xytext=(-13,-20) if rank==0 else (6,-15),textcoords='offset points',
            fontsize=5.0,zorder=5,arrowprops=dict(arrowstyle='-',lw=.35,color=BLACK))
    span=np.ptp(xy,axis=0).max()+1.8;center=(xy.max(0)+xy.min(0))/2
    ax.set_xlim(center[0]-span/2,center[0]+span/2);ax.set_ylim(center[1]-span/2,center[1]+span/2)
    ax.set_aspect('equal');ax.axis('off')
    return dict(node_normalized_importance=score.tolist(),atom_names=names)

def edge_map(ax,r):
    selected=np.array(r['local_indices']);names=atom_names(r);roles=np.array(r['roles'])
    order=sorted(range(len(selected)),key=lambda k:(roles[selected[k]],r['atom_ids'][selected[k]]))
    lookup={v:i for i,v in enumerate(order)};matrix=np.full((len(order),len(order)),np.nan)
    score=np.abs(r['edge']['signed_eV']);score/=score.max()
    for (i,j),x in zip(r['directed_edges_local_receiver_sender'],score):matrix[lookup[i],lookup[j]]=x
    cmap=plt.get_cmap('YlGnBu').copy();cmap.set_bad('#F0F2F3')
    ax.imshow(matrix,cmap=cmap,vmin=0,vmax=1,interpolation='nearest')
    labels=[names[int(selected[i])] for i in order]
    ax.set_xticks(range(len(labels)),labels,rotation=90);ax.set_yticks(range(len(labels)),labels)
    ax.tick_params(length=0,pad=1,labelsize=5.0)
    ordered_roles=roles[selected[order]]
    for i in range(1,len(order)):
        if ordered_roles[i]!=ordered_roles[i-1]:ax.axvline(i-.5,color='white',lw=.7);ax.axhline(i-.5,color='white',lw=.7)
    ax.set_xlabel('Sender',labelpad=1);ax.set_ylabel('Receiver',labelpad=1)
    for s in ax.spines.values():s.set_visible(False)
    return dict(normalized_absolute_edge_IG=[[None if np.isnan(x) else float(x) for x in row] for row in matrix],labels=labels)

def draw():
    style();FIG.mkdir(parents=True,exist_ok=True)
    raw=read(ROOT/'full/RESULTS.json');data=read(ROOT/'IMPORTANCE_ANALYSIS.json');decision=read(DISC/'DFT/SELECTION_DECISION.json')
    discovery=read(DISC/'DISCOVERY_ANALYSIS.json');validation=read(DISC/'DFT/DFT_ANALYSIS.json')
    reps=[next(r for r in raw['records'] if r['frame_id']==b['frame_id']) for b in decision['selected']]
    fig=plt.figure(figsize=(183/25.4,169/25.4))
    grid=fig.add_gridspec(3,4,left=.064,right=.987,top=.962,bottom=.16,wspace=.65,hspace=.42,height_ratios=[1.,1.12,.98])
    source=[]
    for i,r in enumerate(reps):
        ax=fig.add_subplot(grid[0,i]);heading(ax,chr(97+i),label(r['surface'])+' nodes');ns=node_map(ax,r)
        ax=fig.add_subplot(grid[1,i]);heading(ax,chr(101+i),label(r['surface'])+' edges');ee=edge_map(ax,r)
        source.append(dict(frame_id=r['frame_id'],surface=r['surface'],state=r['state'],nodes=ns,edges=ee))
    ax=fig.add_subplot(grid[0,3]);heading(ax,'d','Role enrichment')
    labs=['C fragment','N fragment','Near metal','Far metal']
    for i,col in enumerate([ORANGE,BLUE,GREEN,'#8D63A8']):
        rr=data['role_enrichment_metrics'][str(i)]
        ax.errorbar(rr['mean'],i,xerr=[[rr['mean']-rr['lo']],[rr['hi']-rr['mean']]],fmt='o',color=col,ms=3.8,lw=1,capsize=2)
    ax.axvline(0,color=BLACK,lw=.6,ls='--');ax.set_yticks(range(4),labs);ax.invert_yaxis();ax.set_xlabel('log$_2$ enrichment');ax.set_xlim(-5.5,4.5)
    ax=fig.add_subplot(grid[1,3]);heading(ax,'h','Center-removal effect')
    rows=[data['energy_metrics']['paired_error_increase_eV']]+[data['relation_metrics'][str(i)]['paired_error_increase_eV'] for i in range(4)]
    labs=['Energy','CO assoc.','CHO assoc.','CO C–N','CHO C–N']
    for i,rr in enumerate(rows):
        col=GREEN if rr['lo']>0 else ORANGE
        ax.errorbar(rr['mean'],i,xerr=[[rr['mean']-rr['lo']],[rr['hi']-rr['mean']]],fmt='o',color=col,ms=3.6,lw=1,capsize=2)
    ax.axvline(0,color=BLACK,lw=.6,ls='--');ax.set_yticks(range(5),labs);ax.invert_yaxis()
    ax.set_xlabel('MAE$_{off}$ − MAE$_{on}$ (eV)',labelpad=2);ax.set_xlim(-.06,.92)
    for col,kind in enumerate(['node','edge']):
        ax=fig.add_subplot(grid[2,col]);heading(ax,chr(105+col),kind.capitalize()+' masking')
        for order,color,ls in [('high',BLUE,'-'),('matched_random',BLACK,'--'),('low',GREEN,':')]:
            rr=sorted([r for r in data['fidelity_curve_metrics'] if r['kind']==kind and r['order']==order and r['fraction']<=.5],key=lambda r:r['fraction'])
            xx=np.array([r['fraction']*100 for r in rr]);yy=[r['mean'] for r in rr]
            ax.plot(xx,yy,color=color,ls=ls,lw=1.1)
            if order!='low':ax.fill_between(xx,[r['lo'] for r in rr],[r['hi'] for r in rr],color=color,alpha=.10,lw=0)
        ax.set_xlabel('Masked '+kind+'s (%)');ax.set_ylabel('Normalized |ΔE|',labelpad=2);ax.set_xticks([0,25,50]);ax.set_xlim(0,50);ax.set_ylim(bottom=0)
    ax=fig.add_subplot(grid[2,2]);heading(ax,'k','Orientation coupling')
    for state,color,marker in [('CO_NH2',BLUE,'o'),('CHO_NH2',ORANGE,'s')]:
        rr=[r for r in discovery['candidate_contrasts']['orientation'] if r['state']==state]
        ax.scatter([r['control']['G_eV']*1000 for r in rr],[r['target']['G_eV']*1000 for r in rr],s=12,c=color,marker=marker,alpha=.8,linewidths=0)
    vals=[r[k]['G_eV']*1000 for r in discovery['candidate_contrasts']['orientation'] for k in ['target','control']];lo=min(vals)-15;hi=max(vals)+15
    ax.plot([lo,hi],[lo,hi],color=BLACK,lw=.6);ax.axhline(0,color=BLACK,lw=.4);ax.axvline(0,color=BLACK,lw=.4)
    ax.set_xlim(lo,hi);ax.set_ylim(lo,hi);ax.set_aspect('equal',adjustable='box')
    ax.set_xlabel('G(−30°) (meV)',labelpad=1);ax.set_ylabel('G(+30°) (meV)',labelpad=1)
    ax=fig.add_subplot(grid[2,3]);complete=all(b['DFT'] for b in validation['bundles'])
    if complete:
        heading(ax,'l','Matched DFT check')
        for i,b in enumerate(validation['bundles']):
            ax.plot([i-.12,i+.12],[b['ML']['D_eV']*1000,b['DFT']['D_eV']*1000],color=BLACK,lw=.8)
            ax.plot(i-.12,b['ML']['D_eV']*1000,'o',color=BLUE,ms=3.6);ax.plot(i+.12,b['DFT']['D_eV']*1000,'s',color=ORANGE,ms=3.6)
        ax.axhline(0,color=BLACK,lw=.6);ax.set_xticks(range(3),['AlCo','AuGa$_2$','AlNi$_3$'],rotation=35,ha='right');ax.set_ylabel('Orientation D (meV)')
        ax.legend(handles=[Line2D([0],[0],marker='o',ls='',color=BLUE,label='ML'),Line2D([0],[0],marker='s',ls='',color=ORANGE,label='DFT')],frameon=False,loc='best',handlelength=1)
    else:
        heading(ax,'l','Selected orientation probes')
        for b,color in zip(validation['bundles'],[BLUE,ORANGE,GREEN]):
            yy=[(b['ML']['approach_cost_eV'][str(a)]-b['ML']['approach_cost_eV']['0'])*1000 for a in [-30,0,30]]
            ax.plot([-30,0,30],yy,'o-',color=color,lw=1,ms=2.6,label=b['surface'].split('_')[0])
        ax.axhline(0,color=BLACK,lw=.5);ax.set_xticks([-30,0,30]);ax.set_xlabel('NH$_2$ azimuth (°)');ax.set_ylabel('G (meV)',labelpad=1)
        ax.legend(frameon=False,loc='best',handlelength=1,fontsize=5.1)
    # Color bars and a single bottom legend; labels stay black and normal weight.
    c1=fig.add_axes([.09,.080,.32,.014]);cb=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,1),cmap='YlOrBr'),cax=c1,orientation='horizontal')
    cb.set_label('Normalized |node IG|',labelpad=0);cb.set_ticks([0,.5,1]);cb.ax.tick_params(labelsize=5.1,pad=1,length=1.5)
    c2=fig.add_axes([.59,.080,.32,.014]);cb=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,1),cmap='YlGnBu'),cax=c2,orientation='horizontal')
    cb.set_label('Normalized |edge IG|',labelpad=0);cb.set_ticks([0,.5,1]);cb.ax.tick_params(labelsize=5.1,pad=1,length=1.5)
    handles=[Line2D([0],[0],color=BLUE,lw=1,label='i,j: high importance'),Line2D([0],[0],color=BLACK,lw=1,ls='--',label='i,j: matched random'),
        Line2D([0],[0],color=GREEN,lw=1,ls=':',label='i,j: low importance'),Line2D([0],[0],color=BLUE,marker='o',ls='',label='k: CO route'),
        Line2D([0],[0],color=ORANGE,marker='s',ls='',label='k: CHO route')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.53,.001),ncol=3,frameon=False,columnspacing=1.4,handlelength=1.5)
    prefix=FIG/'LOCAL_CENTER_MECHANISM_COMPOSITE';paths={}
    for ext in ['pdf','svg','png']:
        dest=Path(str(prefix)+'.'+ext);tmp=Path(str(prefix)+'_update.'+ext);fig.savefig(tmp,dpi=600)
        try:os.replace(tmp,dest)
        except PermissionError:
            dest=Path(str(prefix)+'_'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.'+ext);tmp.replace(dest)
        paths[ext]=str(dest)
    plt.close(fig)
    write(ROOT/'FIGURE_SOURCE_DATA.json',dict(selected_graphs=source,importance_analysis=data,discovery=discovery,
        matched_DFT=validation,output_files=paths,figure_stage='IMPORTANCE_AND_DFT' if complete else 'IMPORTANCE_AND_ML_HYPOTHESES',
        display='Node/edge color scales independently normalized by maximum absolute IG in each structure; directed edges are receiver by sender.'))
    print('IMPORTANCE_FIGURE_COMPLETE',paths['pdf'],flush=True)

if __name__=='__main__':draw()
