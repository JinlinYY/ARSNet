# -*- coding: utf-8 -*-
"""Compact, source-linked ML-to-DFT figure; no synthetic scientific results."""
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch
import numpy as np
from ase.geometry import find_mic

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'rendered'; OUT.mkdir(exist_ok=True)
D=json.loads((ROOT/'mechanism_figure_source.json').read_text(encoding='utf-8'))
RAW=json.loads((ROOT/'matched_predictions.json').read_text(encoding='utf-8'))
raw={(r['surface'],r['case'],r['state']):r for r in RAW['rows']}
SURF=['AlNi3_110','CoGa3_101','Cu3Ga_100','CuPd_110','GaMo3_100',
      'InNi_110','Mo3Pd_100','Ni3Sn_hex_110','Ni3Zn_100']
TEXT={'AlNi3_110':r'AlNi$_3$(110)','CoGa3_101':r'CoGa$_3$(101)',
      'Cu3Ga_100':r'Cu$_3$Ga(100)','CuPd_110':'CuPd(110)','GaMo3_100':r'GaMo$_3$(100)',
      'InNi_110':'InNi(110)','Mo3Pd_100':r'Mo$_3$Pd(100)',
      'Ni3Sn_hex_110':r'Ni$_3$Sn(110)','Ni3Zn_100':r'Ni$_3$Zn(100)'}
BLUE='#0072B2'; ORANGE='#D55E00'; GREEN='#009E73'; INK='#111111'
ROUTE={'CO_NH2':BLUE,'CHO_NH2':ORANGE}
PALETTE={'Ni3Zn_100':BLUE,'CuPd_110':ORANGE}
plt.rcParams.update({'font.family':'Arial','font.size':6.5,'font.weight':'normal',
    'axes.labelweight':'normal','axes.titleweight':'normal','axes.titlesize':7,
    'axes.labelsize':6.2,'xtick.labelsize':5.8,'ytick.labelsize':5.8,
    'axes.linewidth':.55,'lines.linewidth':.85,'xtick.major.width':.5,
    'ytick.major.width':.5,'xtick.major.size':2.2,'ytick.major.size':2.2,
    'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
    'mathtext.default':'regular','text.color':INK,'axes.labelcolor':INK,
    'xtick.color':INK,'ytick.color':INK})

def panel(ax,letter,title):
    ax.text(-.16,1.065,letter,transform=ax.transAxes,fontsize=8,fontweight='bold',va='bottom')
    ax.set_title(title,loc='left',pad=9)

def clean(ax):
    ax.spines[['top','right']].set_visible(False);ax.tick_params(pad=2)

fig=plt.figure(figsize=(183/25.4,170/25.4),facecolor='white')
gs=fig.add_gridspec(3,4,left=.075,right=.985,bottom=.115,top=.94,
    wspace=.64,hspace=.55,height_ratios=[1.15,1.,1.03])
# a: denominators, exclusions and actual inference scale.
ax=fig.add_subplot(gs[0,0]);panel(ax,'a','Evidence scale');ax.axis('off')
levels=[('22,379','successful OPT frames'),('8,199','two coadsorbate states'),
        ('6,841','without source geometry flags'),('3,120','time-quantile samples'),
        ('1,335','eligible fixed-geometry tests')]
for i,(number,label) in enumerate(levels):
    y=.91-i*.143
    ax.add_patch(FancyBboxPatch((0,y-.10),1,.115,boxstyle='round,pad=.008,rounding_size=.012',
        transform=ax.transAxes,facecolor=['#F0F5F9','#E7F0F6','#DAE9F3','#C7DFED','#ACCEE3'][i],
        edgecolor='none'))
    ax.text(.045,y-.012,number,transform=ax.transAxes,fontsize=7,va='center')
    ax.text(.045,y-.060,label,transform=ax.transAxes,fontsize=5.6,va='center')
    if i<4:ax.annotate('',xy=(.5,y-.143),xytext=(.5,y-.105),xycoords='axes fraction',
        arrowprops=dict(arrowstyle='-|>',lw=.55,color=INK,mutation_scale=5))
ax.text(0,.075,'9 alloy surfaces · 25 segments\n5,914 unique forward evaluations',
        transform=ax.transAxes,fontsize=6.1,linespacing=1.35)
ax.text(0,-.055,'DFT: 2 alloys × 4 interventions\n× 2 states = 16 completed STATIC jobs',
        transform=ax.transAxes,fontsize=5.9,linespacing=1.35)

# b: every eligible surface/route, not a selection of favorable cases.
ax=fig.add_subplot(gs[0,1]);panel(ax,'b','C/N allocation preference')
lookup={(r['surface'],r['state']):r for r in D['surface_routes']}
mat=np.full((9,2),np.nan);labels=[]
for i,s in enumerate(SURF):
    first=next(r for r in D['surface_routes'] if r['surface']==s)
    labels.append(TEXT[s]+'\n'+first['A']+' | '+first['B'])
    for j,state in enumerate(['CO_NH2','CHO_NH2']):
        if (s,state) in lookup:mat[i,j]=lookup[s,state]['score_eV']
cmap=plt.get_cmap('PuOr_r').copy();cmap.set_bad('#F4F4F4')
im=ax.imshow(mat,cmap=cmap,vmin=-3.2,vmax=3.2,aspect='auto')
for i in range(9):
    for j in range(2):
        v=mat[i,j];ax.text(j,i,'—' if np.isnan(v) else '%+.2f'%v,
            ha='center',va='center',fontsize=6,color='white' if abs(v)>2.25 else INK)
ax.set(xticks=[0,1],xticklabels=['CO route','CHO route'],yticks=range(9),yticklabels=labels)
ax.tick_params(length=0,pad=3,axis='y',labelsize=5.4)
ax.tick_params(length=0,pad=3,axis='x')
for sp in ax.spines.values():sp.set_visible(False)
cax=ax.inset_axes([0,-.15,1,.035]);cb=fig.colorbar(im,cax=cax,orientation='horizontal',ticks=[-3,0,3]);cb.outline.set_linewidth(.4)
cb.ax.tick_params(labelsize=5.5,pad=1,length=1.5)
ax.text(.5,-.27,r'$S$ (eV); positive: $A_C/B_N$',transform=ax.transAxes,ha='center',fontsize=5.8)

# c: segment-aware control, one point per independent calculation segment.
ax=fig.add_subplot(gs[0,2]);panel(ax,'c','Local versus remote')
control=[r for r in D['segments'] if r['absolute_remote_score_median_eV'] is not None]
for r in control:
    ax.scatter(max(r['absolute_remote_score_median_eV'],1e-4),r['absolute_local_score_median_eV'],
        c=ROUTE[r['state']],marker='o' if r['state']=='CO_NH2' else '^',s=22,
        edgecolor='white',linewidth=.3,zorder=4)
ax.plot([1e-3,5],[1e-3,5],color=INK,lw=.6,ls=(0,(3,2)))
ax.set(xscale='log',yscale='log',xlim=(.001,5),ylim=(.07,5),
       xlabel=r'Median $|S_{remote}|$ (eV)',ylabel=r'Median $|S_{local}|$ (eV)')
ax.text(.04,.96,'24/25 segments: local > remote',transform=ax.transAxes,va='top',fontsize=5.9)
exception=next(r for r in control if r['absolute_local_score_median_eV']<r['absolute_remote_score_median_eV'])
ax.annotate('GaMo$_3$ / CHO',xy=(exception['absolute_remote_score_median_eV'],exception['absolute_local_score_median_eV']),
            xytext=(.045,.105),textcoords='data',fontsize=5.6,arrowprops=dict(arrowstyle='-',lw=.5))
clean(ax)

# d: count-corrected feature dependence, no fabricated atomic energy partition.
ax=fig.add_subplot(gs[0,3]);panel(ax,'d','Attribution localization')
groups=['C/O fragment','N fragment','C-site metal','N-site metal','Other near metal','Remote donor','Other remote metal']
short=['C/O fragment','N fragment','C-site metal','N-site metal','Other near M','Remote donor','Other remote M']
for i,g in enumerate(groups):
    values=[r['groups'][g]['enrichment'] for r in D['attributions'] if g in r['groups']]
    offsets=np.linspace(-.15,.15,len(values))
    ax.scatter(values,i+offsets,s=6,c=BLUE,alpha=.45,edgecolor='none',zorder=3)
    ax.plot(np.median(values),i,'|',ms=8,color=INK,mew=1.25,zorder=5)
ax.axvline(1,color=INK,lw=.6,ls=(0,(3,2)))
ax.set(xscale='log',xlim=(.02,70),ylim=(6.6,-.65),yticks=range(7),yticklabels=short,
       xlabel='Attribution / atom-count share')
ax.set_xticks([.1,1,10],labels=['0.1','1','10']);ax.minorticks_off()
clean(ax)

# e: feature intervention fidelity, all cases, random order within-case median.
ax=fig.add_subplot(gs[1,0]);panel(ax,'e','Attribution fidelity')
fractions=[0,.1,.25,.5,.75,1]
for group,label,color,ls in [('high','High IG',BLUE,'-'),('random','Random',INK,'--'),('low','Low IG',GREEN,'-')]:
    rr=[[r['normalized_response'] for r in D['fidelity'] if r['group']==group and r['fraction']==f] for f in fractions]
    median=[np.median(v) for v in rr];lo=[np.quantile(v,.25) for v in rr];hi=[np.quantile(v,.75) for v in rr]
    ax.fill_between(fractions,lo,hi,color=color,alpha=.09,lw=0)
    ax.plot(fractions,median,color=color,ls=ls,label=label)
ax.set(xlim=(0,1),ylim=(-.025,1.5),xlabel='Fraction of atom features masked',
       ylabel=r'$|S_{masked}-S|/|S-S_0|$')
ax.set_xticks([0,.25,.5,.75,1],labels=['0','0.25','0.5','0.75','1'])
ax.legend(frameon=False,fontsize=5.8,loc='upper right',handlelength=1.5)
ax.text(.03,.05,'High > random: 12/14 at 25%\nShading: case IQR, not CI',transform=ax.transAxes,fontsize=5.8,linespacing=1.3)
clean(ax)

# f: product-state dependence, including the one negative tradeoff and five flips.
ax=fig.add_subplot(gs[1,1]);panel(ax,'f','Stability trade-off')
for r in D['endpoint_pairs']:
    x=r['oriented_coads_advantage_eV'];y=r['oriented_bonded_advantage_eV']
    ax.scatter(x,y,s=27,c=ROUTE[r['state']],marker='o' if r['state']=='CO_NH2' else '^',
               edgecolor='white',linewidth=.35,zorder=4)
    if (r['surface'],r['state']) in [('Ni3Zn_100','CO_NH2'),('CuPd_110','CHO_NH2'),('CuPd_110','CO_NH2')]:
        label={'Ni3Zn_100':'Ni$_3$Zn / CO','CuPd_110':'CuPd / '+('CO' if r['state']=='CO_NH2' else 'CHO')}[r['surface']]
        target=(1.7,.91) if r['surface']=='Ni3Zn_100' else ((.13,1.36) if r['state']=='CO_NH2' else (.75,-.47))
        ax.annotate(label,(x,y),xytext=target,textcoords='data',fontsize=5.4,
            arrowprops=dict(arrowstyle='-',lw=.45,color=INK))
ax.plot([0,3.3],[0,3.3],color=INK,lw=.6,ls=(0,(3,2)));ax.axhline(0,color=INK,lw=.5)
ax.set(xlim=(0,3.4),ylim=(-1.25,3.35),xlabel='Coadsorbate advantage (eV)',
       ylabel='Same allocation in bonded state (eV)')
ax.text(.035,.965,'12/13 below equal-advantage line\n5/13 allocation reversals',transform=ax.transAxes,va='top',fontsize=5.8,linespacing=1.35)
clean(ax)

# g: actual representative DFT geometry, with chosen metal allocations, not a cartoon.
parent=fig.add_subplot(gs[1,2:4]);panel(parent,'g','Representative matched DFT interventions');parent.axis('off')
parent.texts[0].set_position((-.065,1.065))
ELEMENT={1:'#FFFFFF',6:'#30343B',7:'#4671C3',8:'#CD494A',28:'#AAB8CC',30:'#E6C463',29:'#DAB48E',46:'#96BFC5'}
def structure(ax,record,site_ids,title):
    pos=np.asarray(record['positions']);z=np.asarray(record['numbers']);ids=np.asarray(record['atom_ids'])
    def mic(v):return find_mic(v,np.asarray(record['cell']),record['pbc'])[0]
    c=int(np.where(ids==10000)[0][0]);q=mic(pos-pos[c]);metal=z>8
    top=pos[:,2]>pos[metal,2].max()-.75;q[:,2]+=pos[c,2]-pos[metal,2].max()
    heavy=np.where(np.isin(z,[6,7,8]))[0]
    for i in np.where(z==1)[0]:
        parentid=int(heavy[np.argmin(np.linalg.norm(mic(pos[heavy]-pos[i]),axis=1))])
        q[i]=q[parentid]+mic(pos[i]-pos[parentid])
    def project(v):return np.array([v[0],.72*v[1]+.58*v[2]])
    for i in np.where(metal&top)[0]:
        ax.add_patch(Circle(project(q[i]),.44,facecolor=ELEMENT[int(z[i])],edgecolor='#59616D',lw=.35,zorder=1))
    ads=np.where(~metal)[0]
    for i in ads:
        for j in ads:
            if i>=j:continue
            if np.linalg.norm(mic(pos[j]-pos[i]))<(1.23 if 1 in (z[i],z[j]) else 1.75):
                x,y=project(q[i]),project(q[i]+mic(pos[j]-pos[i]));ax.plot([x[0],y[0]],[x[1],y[1]],color=INK,lw=.9,zorder=3)
    for i in sorted(ads,key=lambda k:z[k],reverse=True):
        p=project(q[i]);ax.add_patch(Circle(p,.16 if z[i]==1 else .28,facecolor=ELEMENT[int(z[i])],edgecolor=INK,lw=.4,zorder=4))
        if z[i]!=1:ax.text(p[0]+(-.43 if z[i]==6 else .32),p[1]+.32,{6:'C',7:'N',8:'O'}[int(z[i])],fontsize=5.8,zorder=7,
            bbox=dict(facecolor='white',edgecolor='none',pad=.1))
    for label,identity in site_ids.items():
        i=int(np.where(ids==identity)[0][0]);p=project(q[i]);symbol={28:'Ni',30:'Zn',29:'Cu',46:'Pd'}[int(z[i])]
        ax.add_patch(Circle(p,.53,fill=False,edgecolor=INK,lw=.8,zorder=5))
        ax.annotate(label+': '+symbol,p,xytext=(0,-8),textcoords='offset points',ha='center',va='top',fontsize=5.8,zorder=7,
            bbox=dict(facecolor='white',edgecolor='none',pad=.15,alpha=.9))
    extent=max(np.linalg.norm(record['cell'][0]),np.linalg.norm(record['cell'][1]))/2+.5
    ax.set(xlim=(-extent,extent),ylim=(-extent*.82,extent*.98),aspect='equal');ax.axis('off');ax.set_title(title,fontsize=6.6,pad=2)
for i,(s,case,state,ids,title) in enumerate([
    ('Ni3Zn_100','N_exchange','CO_NH2',{'C21':21,'N69':69,'D15':15},r'Ni$_3$Zn(100): Ni$_C$/Zn$_N$'),
    ('CuPd_110','C_exchange','CHO_NH2',{'C3':3,'N7':7,'D38':38},r'CuPd(110): Pd$_C$/Cu$_N$')]):
    sub=parent.inset_axes([i*.51,.16,.49,.81]);structure(sub,raw[s,case,state],ids,title)
parent.text(.015,.04,'Same composition and coordinates; C/N identity allocation only',transform=parent.transAxes,fontsize=6)
parent.text(.015,-.025,'Original, C-site, N-site and far-site exchanges × two endpoint states',transform=parent.transAxes,fontsize=5.8)

# h: the newly hypothesized thermodynamic tradeoff tested by actual DFT.
ax=fig.add_subplot(gs[2,0]);panel(ax,'h','DFT: two state contrasts')
for r in D['DFT_tradeoffs']:
    color=PALETTE[r['surface']]
    yy=[r['DFT_coads_advantage_eV'],r['DFT_bonded_advantage_eV']]
    mm=[r['ML_coads_advantage_eV'],r['ML_bonded_advantage_eV']]
    ax.plot([0,1],yy,color=color,lw=1.2)
    ax.plot([0,1],mm,color=color,lw=.8,ls='--')
    for state,marker in enumerate(['o','s']):
        ax.scatter(state,yy[state],c=color,s=23,marker=marker,zorder=4)
        ax.scatter(state,mm[state],facecolor='white',edgecolor=color,s=22,marker=marker,lw=.8,zorder=5)
    ax.text(.04,yy[0]+(.12 if r['surface']=='Ni3Zn_100' else -.22),
        ('Ni$_3$Zn: ' if r['surface']=='Ni3Zn_100' else 'CuPd: ')+'loss %.3f eV'%r['DFT_tradeoff_eV'],fontsize=5.9,color=INK)
ax.set(xticks=[0,1],xticklabels=['Coadsorbed','Bonded'],xlim=(-.12,1.15),ylim=(-.12,1.92),
       ylabel='Preferred allocation advantage (eV)')
ax.axhline(0,color=INK,lw=.5);clean(ax)

# i: matched score parity, four state contrasts, no inflated n or regression p value.
parent=fig.add_subplot(gs[2,1]);panel(parent,'i','Matched allocation accuracy');parent.axis('off')
ax=parent.inset_axes([.02,.40,.97,.60]);ax.plot([-.75,1.85],[-.75,1.85],color=INK,lw=.6)
for r in D['DFT_allocations']:
    ax.scatter(r['DFT_score_eV'],r['ML_score_eV'],s=26,c=PALETTE[r['surface']],
        marker='o' if r['stage']=='coads' else 's',edgecolor='white',linewidth=.3,zorder=5)
    label=('Ni ' if r['surface']=='Ni3Zn_100' else 'Cu ')+('co' if r['stage']=='coads' else 'bd')
    ax.annotate(label,(r['DFT_score_eV'],r['ML_score_eV']),xytext=(5,6),
        textcoords='offset points',fontsize=5.5)
ax.set(xlim=(-.78,1.92),ylim=(-.78,1.92),aspect='equal',xlabel=r'DFT $S$ (eV)',ylabel=r'Frozen Eq $S$ (eV)');clean(ax)
parent.text(0,.14,'Allocation MAE: %.1f meV (n=4)'%(1000*D['metrics']['DFT_allocation_MAE_eV']),transform=parent.transAxes,fontsize=5.9)
parent.text(0,.07,'Endpoint-response MAE: 23.0 meV (n=6)',transform=parent.transAxes,fontsize=5.4)
parent.text(0,0,'Two alloys, shared original endpoints',transform=parent.transAxes,fontsize=5.6)

# j: decomposition explains stabilization versus destabilization, all local controls.
ax=fig.add_subplot(gs[2,2]);panel(ax,'j','Origin of endpoint shifts')
diff={(r['surface'],r['case']):r for r in D['DFT_previous']['endpoint_differences']}
labels=[]
for i,(s,case) in enumerate([('Ni3Zn_100','C_exchange'),('Ni3Zn_100','N_exchange'),('CuPd_110','C_exchange'),('CuPd_110','N_exchange')]):
    r=diff[s,case];color=PALETTE[s]
    for stage,dy,marker in [('coads',-.13,'o'),('bonded',.13,'s')]:
        x=r['DFT_'+stage+'_shift_eV'];xp=r['ML_'+stage+'_shift_eV']
        ax.plot([0,x],[i+dy,i+dy],color=color,lw=.6)
        ax.scatter(x,i+dy,c=color,marker=marker,s=19,zorder=4)
        ax.scatter(xp,i+dy+.055,facecolor='white',edgecolor=color,marker=marker,s=18,lw=.8,zorder=5)
    labels.append(('Ni ' if s=='Ni3Zn_100' else 'Cu ')+case[0])
ax.axvline(0,color=INK,lw=.5);ax.set(yticks=range(4),yticklabels=labels,ylim=(3.65,-.65),xlim=(-.3,2.8),
    xlabel=r'$E^{swap}-E^{original}$ (eV)')
ax.text(.02,.035,'Fixed-geometry responses, not barriers',transform=ax.transAxes,fontsize=5.6);clean(ax)

# k: essential validity boundary: the interventions are deliberately unrelaxed.
ax=fig.add_subplot(gs[2,3]);panel(ax,'k','Relaxation boundary')
for key,label,color,ls in [('original_DFT','Original DFT',INK,'-'),('ML_swapped','Allocated ML',BLUE,'-')]:
    values=np.sort(D['force_distributions'][key]);y=np.arange(1,len(values)+1)/len(values)
    ax.plot(values,y,color=color,ls=ls,label=label)
ax.axvline(.03,color=INK,lw=.6,ls=(0,(3,2)))
ax.text(.032,.77,'0.03',fontsize=5.5)
ax.set(xscale='log',xlim=(.02,12),ylim=(0,1.03),xlabel=r'Max. free-atom force (eV Å$^{-1}$)',ylabel='Cumulative fraction')
ax.set_xticks([.03,.1,1,10],labels=['0.03','0.1','1','10']);ax.minorticks_off()
ax.legend(frameon=False,loc='upper left',fontsize=5.7,handlelength=1.3)
ax.text(.03,.04,'ML median: 2.43 eV Å$^{-1}$\nUnrelaxed interventions',transform=ax.transAxes,fontsize=5.6,linespacing=1.35);clean(ax)

handles=[Line2D([],[],color=BLUE,label='CO route / Ni$_3$Zn'),
    Line2D([],[],color=ORANGE,label='CHO route / CuPd'),
    Line2D([],[],marker='o',color=INK,ls='none',ms=4,label='DFT (filled)'),
    Line2D([],[],marker='o',color=INK,mfc='white',ls='none',ms=4,label='Frozen Eq (open)'),
    Line2D([],[],marker='o',color=INK,ls='none',ms=4,label='Coadsorbate (h–j)'),
    Line2D([],[],marker='s',color=INK,ls='none',ms=4,label='Bonded endpoint (h–j)')]
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.53,.006),ncol=3,
    frameon=False,fontsize=6,handletextpad=.4,columnspacing=1.3,labelspacing=.65)
base=OUT/'ML_DFT_mechanism_composite'
for ext,opts in [('pdf',{}),('svg',{}),('png',{'dpi':600})]:fig.savefig(str(base)+'.'+ext,facecolor='white',**opts)
plt.close(fig)
meta=dict(size_mm=[183,170],panels=11,font='Arial',body_pt=6.5,min_pt=5.4,
    bold='panel letters only',new_training=False,new_DFT=False,
    source_sha256=hashlib.sha256((ROOT/'mechanism_figure_source.json').read_bytes()).hexdigest(),
    claims='fixed-geometry metal allocation and state-dependent endpoint stabilization; not equilibrium or barrier',files={})
for ext in ['pdf','svg','png']:
    p=Path(str(base)+'.'+ext);meta['files'][ext]=dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
(OUT/'FIGURE_METADATA.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
print(json.dumps(meta,indent=2))
