"""A reader-first evidence chain. Existing audited numbers only; no model calls."""
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parent/'plot-data'
ANALYSIS=ROOT
OUT=ROOT.parent/'rendered'
W,H=183.,157.
PLUM = '#956784'
PALE = '#EDF5F3'
METAL_A='#C6E2D7';METAL_B='#F3D8A2'
SURFACE={'Ni3Zn_100':r'Ni$_3$Zn(100)','CuPd_110':'CuPd(110)',
    'CoGa3_101':r'CoGa$_3$(101)','AlNi3_110':r'AlNi$_3$(110)',
    'AlCo_111':'AlCo(111)','AuGa2_111':r'AuGa$_2$(111)'}
ORDER=['Ni3Zn_100','CuPd_110','CoGa3_101','AlNi3_110']
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

INK = '#203843'
TEAL = '#167B77'
LIGHT = '#AFBFC4'
SURFACE_FILL = '#DFE8E9'
ELEMENTS = {'C': '#465863', 'N': '#6867A0', 'O': '#B65B52',
            'H': '#FAFAF6', 'A': METAL_A, 'B': METAL_B,
            'Ni': METAL_A, 'Al': METAL_B}


def atom(ax, x, y, symbol, radius=1.7, ghost=False):
    dark = symbol in ('C', 'N', 'O')
    face = 'white' if ghost else ELEMENTS[symbol]
    ax.add_patch(plt.Circle((x, y), radius, facecolor=face,
                 edgecolor=LIGHT if ghost else INK, lw=.55,
                 linestyle='--' if ghost else '-', zorder=5))
    ax.text(x, y, symbol, ha='center', va='center', fontsize=5,
            color='white' if dark and not ghost else INK, zorder=6)


def bond(ax, start, end, ghost=False):
    ax.plot(*zip(start, end), color=LIGHT if ghost else INK,
            lw=.85, ls='--' if ghost else '-', zorder=3)


def motion(ax, start, end, double=False, rad=0):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle='<->' if double else '-|>',
                 connectionstyle=f'arc3,rad={rad}', mutation_scale=5,
                 color=TEAL, lw=.85, shrinkA=0, shrinkB=0, zorder=4))


def note(ax, x, y, title, size=5.6, color=INK):
    ax.text(x, y, title, ha='center', va='center', fontsize=size, color=color)


def slab(ax, x, y, width):
    # Neutral substrate atoms provide context. Only labelled sites encode identity.
    for inset, dy, fill in [(1.8, -1.05, '#EDF2F2'), (0, 0, SURFACE_FILL)]:
        for xx in np.arange(x+inset, x+width+.1, 3.6):
            ax.add_patch(plt.Circle((xx, y+dy), 1.87, facecolor=fill,
                                    edgecolor='white', lw=.45, zorder=1))


def swap_schematic(ax):
    for start, title, fragment in [(1, 'C-site swap', 'C'), (22, 'N-site swap', 'N'),
                                    (43, 'Remote control', None)]:
        note(ax, start+9, 23, title)
        slab(ax, start+1, 10, 16)
        left = start + (8 if fragment is None else 4)
        right = start + 16
        x_ads = start+1 if fragment is None else left
        bond(ax, (x_ads, 10), (x_ads, 16))
        if fragment:
            atom(ax, x_ads, 17, fragment)
        else:
            ax.plot(x_ads, 17, 'o', color='white', mec=INK, ms=4, mew=.55, zorder=4)
        for x, metal in [(left, 'A'), (right, 'B')]:
            atom(ax, x, 10, metal, 2.15)
        motion(ax, (left+1, 13), (right-1, 13), True, -.45)
    note(ax, 32, 3, 'Exchange metal identities at fixed composition and coordinates')


def allocation_schematic(ax):
    for x, bonded in [(16, False), (49, True)]:
        note(ax, x, 23, r'HCONH$_2$*' if bonded else r'CHO* + NH$_2$*')
        slab(ax, x-10.8, 9, 21.6)
        for sign, element in [(-1, 'C'), (1, 'N')]:
            mx = x+7*sign
            xx = x+(3.7 if bonded else 7)*sign
            bond(ax, (xx, 16), (mx, 9))
            atom(ax, xx, 16, element)
            atom(ax, mx, 9, 'Ni' if (sign < 0) != bonded else 'Al', 2.2)
        if bonded:
            bond(ax, (x-3.7, 16), (x+3.7, 16))
    note(ax, 32, 3, r'AlNi$_3$(110) · CHO route · preferred site assignment reverses')


def contact_schematic(ax):
    note(ax, 15, 23, 'Side view · N lift')
    note(ax, 48, 23, 'Top view · lateral controls')
    slab(ax, 2, 8, 23)
    c, n, raised = (6, 14), (19, 11.5), (19, 16.5)
    for dest, ghost in [(n, False), (raised, True)]:
        bond(ax, c, dest, ghost)
        atom(ax, *dest, 'N', ghost=ghost)
    atom(ax, *c, 'C')
    motion(ax, (23, 12), (23, 17))
    note(ax, 26, 19.5, '+0.30 Å', 5.1, TEAL)
    c = np.array([38, 13])
    for angle in [-23, 0, 23]:
        t = np.deg2rad(angle)
        pos = c+15*np.array([np.cos(t), np.sin(t)])
        bond(ax, c, pos, bool(angle))
        atom(ax, *pos, 'N', ghost=bool(angle))
        if angle:
            note(ax, pos[0]+3.7, pos[1], '+' if angle>0 else '−', 6)
    atom(ax, *c, 'C')
    note(ax, 32, 2, r'Fixed C–N length · rigid NH$_2$ fragment')


def orientation_schematic(ax):
    note(ax, 18, 23, r'NH$_2$ rotation about N')
    note(ax, 49, 23, 'C–N approach')
    n = np.array([14, 13])
    for rotation in [-30, 30, 0]:
        for theta in [-52, 52]:
            t = np.deg2rad(theta+rotation)
            pos = n+8*np.array([np.cos(t), np.sin(t)])
            bond(ax, n, pos, bool(rotation))
            atom(ax, *pos, 'H', 1.25, bool(rotation))
    atom(ax, *n, 'N')
    motion(ax, (11, 7.5), (11, 18.5), True, -.5)
    note(ax, 5.5, 13, '±30°', 5.2, TEAL)
    for start, end in [((36, 15), (41, 13)), ((54, 13), (58, 16)),
                       ((54, 13), (58, 10))]:
        bond(ax, start, end)
    for x, y, name in [(36, 15, 'O'), (41, 13, 'C'), (54, 13, 'N'),
                       (58, 16, 'H'), (58, 10, 'H')]:
        atom(ax, x, y, name, 1.25 if name=='H' else 1.7)
    motion(ax, (53, 7.5), (45, 7.5))
    note(ax, 49, 5.4, '0.30 Å', 5, TEAL)
    note(ax, 32, 1.3, '3 orientations × 2 distances = 6 geometries per DFT test')


def label(fig,x,y,value,size=7,**kw):return fig.text(x/W,y/H,value,fontsize=size,color='black',**kw)
def new_axis(fig,x,y,w,h):return fig.add_axes([x/W,y/H,w/W,h/H])
def style(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(length=2,width=.5,pad=1.6)
    ax.set_axisbelow(True)
    ax.grid(False)
def panel_title(fig,letter,x,y,title):
    label(fig,x,y,letter,8,fontweight='bold',ha='left',va='bottom')
    label(fig,x+3.8,y,title,5.5,ha='left',va='bottom')
def swarm(ax, rows, key):
    """Pack diamonds vertically at their measured x values on either scale."""
    out = []
    limits = ax.get_xlim()
    scale = np.log10 if ax.get_xscale() == 'log' else np.asarray
    marker_size = 3.15 if key == 'effect_eV' else 3.8
    spacing = np.diff(scale(limits)).item() * .050 * marker_size / 3.8
    ax.set_yticks([0, 1], ['CHO', 'CO'])
    ax.set_ylim(-.65, 1.75)
    for state, baseline in [('CO_NH2', 1), ('CHO_NH2', 0)]:
        route = sorted((r for r in rows if r['state'] == state), key=lambda r: r[key])
        ax.hlines(baseline, route[0][key], route[-1][key], color='#B7D9D3', lw=.7)
        last_x = {}
        for r in route:
            x = scale(r[key])
            lane = 0
            while x - last_x.get(lane, -np.inf) < spacing:
                lane = -lane if lane > 0 else 1-lane
            last_x[lane] = x
            y = baseline + lane*.17 * marker_size / 3.8
            ax.plot(r[key], y, 'D', ms=marker_size, mfc=TEAL, mec='white', mew=.4, zorder=3)
            out.append((r, y))
    return out


def pairs(ax, rows, key_ml, key_dft, labels, limits, ticks, unitlabel, df_labels=False):
    # Separate the two series by a small vertical offset even when values agree.
    offset = .11 if len(rows) > 4 else .075
    for i, r in enumerate(rows):
        y = len(rows)-1-i
        dft = r[key_dft]
        ax.barh(y-offset, dft, height=2*offset, color=PLUM, zorder=2)
        ax.plot(dft, y-offset, '|', ms=2.7, color=PLUM, mew=.7, zorder=3)
        ax.plot(r[key_ml], y+offset, 'D', ms=3.6, mfc=TEAL, mec='white', mew=.4, zorder=4)
        if df_labels:
            value = 0. if abs(dft) < .0005 else dft
            label_x = min(dft, r[key_ml]) if value < 0 else max(dft, r[key_ml])
            ax.annotate(f'{value:.3f}', (label_x, y-offset),
                        xytext=(-3 if value < 0 else 3, 0), textcoords='offset points',
                        ha='right' if value < 0 else 'left', va='center', fontsize=5.5)
    ax.axvline(0, color='#75818A', lw=.55, zorder=1)
    ax.set_yticks(range(len(rows)), labels[::-1])
    ax.set_ylim(-.55, len(rows)-.4)
    ax.set_xlim(*limits)
    ax.set_xticks(ticks)
    ax.set_xlabel(unitlabel, labelpad=2)
    style(ax)


def build():
    sources=[ANALYSIS/'DFT_ANALYSIS.json',ROOT/'SUMMARY_SOURCE_DATA.json',ANALYSIS/'HYPOTHESIS_REGISTRY.json',
             ROOT/'CONTACT_PROTOCOL.json',ROOT/'FROZEN_ML_PREDICTIONS.json']
    hashes={p.name:sha(p) for p in sources}
    a=read(sources[0]);prior=read(sources[1]);reg=read(sources[2])
    assert reg['counts']['representative_fixed_geometry_DFT_supported_families']==3
    assert reg['counts']['partially_supported_families']==1
    assert len(a['audits'])==19 and all(r['status']=='CONVERGED_AUDITED' for r in a['audits'])
    segments=[]
    for r in prior['allocation']['segments']:
        v=r['absolute_remote_score_median_eV']
        if v is not None:
            assert v>0
            segments.append(dict(r,ratio=r['absolute_local_score_median_eV']/v))
    assert len(segments)==25 and sum(r['ratio']>1 for r in segments)==24
    endpoints=[dict(r,loss=r['coads_stabilization_tradeoff_eV']) for r in prior['allocation']['endpoint_pairs']]
    assert len(endpoints)==13 and sum(r['loss']>0 for r in endpoints)==12
    contacts=prior['contact']['primary']['surface_routes'];assert len(contacts)==26
    assert sum(r['median_eV']>.05 for r in contacts)==24
    orientation=[]
    for r in prior['orientation_geometry']:
        ee={(v['approach_A'],v['angle_deg']):v['energy_eV'] for v in r['rows']}
        effect=(ee[.3,30]-ee[0,30])-(ee[.3,-30]-ee[0,-30])
        orientation.append(dict(surface=r['surface'],state=r['state'],frame_id=r['frame_id'],effect_eV=effect))
    assert len(orientation)==31
    plt.rcParams.update({'font.family':'Arial','font.size':6.5,'font.weight':'normal',
        'axes.labelsize':6.2,'axes.linewidth':.5,'axes.titleweight':'normal','xtick.labelsize':5.8,
        'ytick.labelsize':5.8,'text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black',
        'savefig.facecolor':'white','svg.fonttype':'none','pdf.fonttype':42,'mathtext.fontset':'custom',
        'mathtext.rm':'Arial','mathtext.it':'Arial:italic','mathtext.bf':'Arial:bold'})
    fig=plt.figure(figsize=(W/25.4,H/25.4))
    schematics=[swap_schematic,allocation_schematic,contact_schematic,orientation_schematic]
    titles=[['Metal identity at C and N sites','Local swaps dominate (24/25)','C-site dominance, one N exception'],
            ['State-dependent metal allocation','Preference loss in 12/13 pairs','Preference loss on all four surfaces'],
            ['Selective N-contact weakening','24/26 groups exceed 0.05 eV','Both tests exceed 0.05 eV'],
            [r'NH$_2$ orientation and C–N approach','Surface-dependent effects','Negative, positive and near-zero']]
    mid=[];right=[]
    for row in range(4):
        x = 3 + (row % 2)*92
        base = 90 - (row // 2)*78
        letters = 'abcdefghijkl'[row*3:row*3+3]
        panel_title(fig, letters[0], x, base+61, titles[row][0])
        ls = new_axis(fig, x, base+27, 85, 33)
        ls.set(xlim=(0,64), ylim=(0,26), aspect='equal')
        ls.axis('off')
        schematics[row](ls)
        panel_title(fig, letters[1], x, base+23.5, titles[row][1])
        panel_title(fig, letters[2], x+42, base+23.5, titles[row][2])
        mm = new_axis(fig, x+10, base, 27, 21)
        style(mm)
        mid.append(mm)
        right.append(new_axis(fig, x+59, base, 26, 21))
    # Pack nearby values vertically in log space while keeping each exact ratio.
    ax=mid[0]
    ax.set_xscale('log')
    ax.set_xlim(.55,1400)
    ax.set_ylim(-.62,1.75)
    ax.set_xticks([1,10,100,1000],['1','10','100','1,000'])
    ax.minorticks_off()
    ax.axvline(1,color='#586970',ls='--',lw=.65)
    positions=swarm(ax,segments,'ratio')
    r,y=next((r,y) for r,y in positions if r['ratio']<1)
    ax.annotate(r'GaMo$_3$(100)',(r['ratio'],y),xytext=(5,-12),
                textcoords='offset points',fontsize=5.2,
                arrowprops=dict(arrowstyle='-',lw=.45,color=INK))
    ax.set_xlabel('Local / remote response',labelpad=2)
    ax.text(.99,.99,'1,335 frames\n9 surfaces',transform=ax.transAxes,
            ha='right',va='top',fontsize=5.4)
    # c: direct end-point contrast; label every perturbation, including remote tests.
    rs=[];labs=[]
    for surface in ORDER:
        for case,short in [('C_exchange','C'),('N_exchange','N'),('far_exchange','Far')]:
            r=next((v for v in a['all_responses'] if v['surface']==surface and v['case']==case),None)
            if r:rs.append(r);labs.append(short)
    ax=right[0]
    pairs(ax,rs,'ML_response_eV','DFT_response_eV',labs,(-2.7,1.08),[-2,-1,0,1],
          'Energy shift (eV)')
    for i,r in enumerate(rs):
        y=len(rs)-1-i
        if i and r['surface']!=rs[i-1]['surface']:
            ax.axhline(y+.5,color='#DCE4E4',lw=.45,zorder=0)
        if r['surface']=='CoGa3_101' and r['case']=='N_exchange':
            ax.text(-.28,y,'Opposite signs',ha='right',va='center',
                    fontsize=4.9,color=INK)
    for surface in ORDER:
        positions = [len(rs)-1-i for i,r in enumerate(rs) if r['surface']==surface]
        if not positions:
            continue
        low, high = min(positions)-.32, max(positions)+.32
        coords = ax.get_yaxis_transform()
        ax.plot([-.27,-.32,-.32,-.27],[low,low,high,high],
                transform=coords,clip_on=False,color=LIGHT,lw=.65)
        ax.text(-.35,(low+high)/2,SURFACE[surface],transform=coords,
                ha='right',va='center',fontsize=5.2)
        # e: plot the physical loss directly; retain the single negative pair.
    ax=mid[1];ax.axvline(0,color='black',ls='--',lw=.6);ax.set_xlim(-.25,4.05);pp=swarm(ax,endpoints,'loss');ax.set_xticks([0,1,2,3,4])
    ax.set_xlabel('Preference loss (eV)',labelpad=2)
    r,y=next((r,y) for r,y in pp if r['loss']<0)
    ax.annotate('CuPd, CO: -0.016 eV',(r['loss'],y),xytext=(.6,1.62),fontsize=5.5,
        arrowprops=dict(arrowstyle='-',lw=.4),ha='left')
    ax.text(.98,.03,'13 endpoint pairs',transform=ax.transAxes,ha='right',fontsize=5.4)
    # f: DFT reproduces preference losses; the physical reversal is made explicit in d.
    tr=[next(r for r in a['all_tradeoffs'] if r['surface']==s) for s in ORDER]
    pairs(right[1],tr,'ML_tradeoff_eV','DFT_tradeoff_eV',[SURFACE[s] for s in ORDER],(-.08,3.16),[0,1,2],
          'Preference loss (eV)',True)

    # h: all 26 valid surface-route summaries, no NA-as-zero or correlated frames.
    ax=mid[2];ax.axvspan(.05,.51,color=PALE,zorder=0);ax.axvline(.05,color='black',ls='--',lw=.6)
    ax.set_xlim(-.055,.51);pp=swarm(ax,contacts,'median_eV');ax.set_xticks([0,.2,.4]);ax.set_xlabel('N-contact penalty (eV)',labelpad=2)
    for state,tx,ty in [('CHO_NH2',.095,-.54),('CO_NH2',.11,1.66)]:
        r,y=next((r,y) for r,y in pp if r['surface']=='AlCo_111' and r['state']==state)
        ax.annotate('AlCo: '+f"{r['median_eV']:+.4f}",(r['median_eV'],y),xytext=(tx,ty),fontsize=5.4,
            arrowprops=dict(arrowstyle='-',lw=.4),ha='left')
    # i: the two locked tests, with the true 0.05 eV threshold labelled.
    cc=[dict(r,ML=r['ML']['penalty_eV'],DFT=r['DFT']['penalty_eV']) for r in a['contact_bundles']]
    pairs(right[2],cc,'ML','DFT',[SURFACE[r['surface']]+'\n'+('CO route' if r['state']=='CO_NH2' else 'CHO route') for r in cc],
        (0,.49),[0,.2,.4],'N-contact penalty (eV)',True)
    right[2].axvline(.05,color='black',ls='--',lw=.6)
    right[2].text(.055,.53,'0.05 eV\ncriterion',fontsize=5.3,va='center')
    # k: all 31 endpoints; positive / negative have an explicit energy interpretation.
    ax=mid[3];ax.axvspan(-.03,.03,color=PALE,zorder=0);ax.axvline(0,color='black',lw=.5)
    ax.set_xlim(-.25,.25);pp=swarm(ax,orientation,'effect_eV');ax.set_xticks([-.2,0,.2]);ax.set_xlabel(r'Approach cost (eV)',labelpad=2)
    selected=[(r['surface'],r['state']) for r in a['orientation_bundles']]
    for r,y in pp:
        if (r['surface'],r['state']) not in selected:continue
        ax.plot(r['effect_eV'],y,'D',ms=4.2,mfc=TEAL,mec='black',mew=.65,zorder=4)
        tx,ty={'AlCo_111':(-.22,-.55),'AuGa2_111':(.055,-.55),'AlNi3_110':(.04,1.64)}[r['surface']]
        ax.annotate(SURFACE[r['surface']],(r['effect_eV'],y),xytext=(tx,ty),fontsize=5.3,
            arrowprops=dict(arrowstyle='-',lw=.4),ha='left')
    # l: sign-contrasting DFT tests; the null band is descriptive, not a confidence interval.
    oo=[dict(r,ML=r['ML']['D_eV'],DFT=r['DFT']['D_eV']) for r in a['orientation_bundles']]
    pairs(right[3],oo,'ML','DFT',[SURFACE[r['surface']] for r in oo],(-.43,.25),[-.2,0,.1],
        r'Approach cost (eV)',True)
    right[3].axvspan(-.03,.03,color=PALE,zorder=0)
    handles=[Line2D([],[],color=TEAL,marker='D',lw=0,ms=3.8,label='ML'),
             Line2D([],[],color=PLUM,lw=2.8,label='Matched DFT')]
    right[3].set_ylim(-1.2, 2.6)
    right[3].legend(handles=handles, loc='lower left', ncol=1,
                    frameon=False,
                    fontsize=5.3, handlelength=1.15, handletextpad=.4,
                    labelspacing=.3, borderpad=.3, borderaxespad=.35)
    fig.canvas.draw()
    for artist in fig.findobj(match=matplotlib.text.Text):
        artist.set_fontsize(11.04 if artist.get_text() in list("abcdefghijkl") else 7.5)
    OUT.mkdir(exist_ok=True);fig.canvas.draw();renderer=fig.canvas.get_renderer()
    texts=[t for t in fig.findobj(match=lambda x:isinstance(x,matplotlib.text.Text)) if t.get_visible() and t.get_text()]
    overflow=[]
    for t in texts:
        b=t.get_window_extent(renderer)
        if b.x0<0 or b.y0<0 or b.x1>fig.bbox.width or b.y1>fig.bbox.height:overflow.append(t.get_text())
    assert not overflow,overflow
    assert all(t.get_fontweight() not in ['bold',700] or t.get_text() in list('abcdefghijkl') for t in texts)
    for ext in ['png','svg','pdf']:fig.savefig(OUT/('MECHANISTIC_EVIDENCE.'+ext),dpi=600)
    plt.close(fig)
    assert hashes=={p.name:sha(p) for p in sources},'Source data changed during plotting'
    paneldata=dict(b=segments,c=rs,e=endpoints,f=tr,h=contacts,i=cc,k=orientation,l=oo)
    save(OUT/'PANEL_SOURCE_DATA.json',dict(source_sha256=hashes,panels=paneldata,
        graphical_notes=dict(schematics='Flat protocol schematics, not optimized geometries. Panel d illustrates the observed preferred assignments of the AlNi3 CHO example.',
        jitter='Deterministic display offsets only; each value shown without fitting.',
        ratios='Per successful calculation segment: median |local allocation energy difference| divided by median |remote allocation energy difference|.',
        force_threshold='No force threshold, source filtering, model result or DFT result changed.',
        uncertainty='No error bars: individual matched contrasts, no independent replicates; pale orientation band is descriptive +/-0.03 eV.',
        interpretation='3 families supported in selected fixed-geometry tests; H1 partial with opposite-sign CoGa3 N response. No barrier or activity claims.')))
    save(OUT/'LAYOUT_QA.json',dict(width_mm=W,height_mm=H,text_sizes_pt=[7.5],panel_labels_pt=11.04,
        all_text_black=False,only_panel_labels_bold=True,source_numbers_unchanged=True,canvas_overflow=[],
        source_hashes_unchanged=True,panel_colors=dict(ML=TEAL,DFT=PLUM),
        Nature_guides=['https://research-figure-guide.nature.com/figures/building-and-exporting-figure-panels/',
            'https://research-figure-guide.nature.com/figures/preparing-figures-our-specifications/']))
    guide='See the figure README for panel descriptions and source data.'
    (OUT/'READING_GUIDE_ZH.txt').write_text(guide,encoding='utf-8')
    caption='''Model interventions reveal testable endpoint-stability hypotheses.
(a-c) Metal-identity perturbations compare local C-site, N-site and remote exchanges at fixed composition and coordinates. (b) Each point represents a successful calculation-segment median ratio of local to remote allocation-energy response; 24 of 25 segments exceed unity (1,335 frames, nine surfaces). These segments are clustered observations, not independent catalyst replicates. (c) Matched ML and DFT endpoint double differences for four representatives, including remote controls only where computed. The CoGa3 N-site response has opposite ML/DFT signs, qualifying this hypothesis as partially supported.
(d-f) State dependence of local metal allocation. (d) AlNi3 CHO-route example of the lower-energy assignments from fixed-geometry DFT: Ni at C/Al at N in the coadsorbed state, reversing in the bonded state. This is an allocation comparison, not a simulated migration path. (e) Loss of the original coadsorption-preferred allocation advantage in 13 endpoint pairs; 12 are positive, retaining the CuPd CO exception. (f) ML/DFT preference-loss contrasts for four representatives; labels are DFT values.
(g-i) Selective N-contact weakening relative to matched lateral-motion controls. (g) The NH2 fragment is rigidly rotated while retaining C-N distance and fixed C/O/substrate coordinates. (h) Hierarchical median penalties from 498 eligible frames across 17 surfaces; 24 of 26 surface-route groups exceed the predeclared 0.05 eV threshold. (i) Both prospectively selected DFT penalties pass this criterion.
(j-l) Surface-dependent coupling between NH2 azimuth and C-N approach. (j) Three azimuths and two C-N distances define each six-point bundle. (k) All 31 final endpoint contrasts, with the three DFT-selected representatives outlined. Negative values indicate lower approach cost at +30 degrees; positive values indicate lower cost at -30 degrees. (l) Matched negative, positive and near-zero DFT responses. Pale shading denotes a descriptive +/-0.03 eV band, not numerical uncertainty.
Teal diamonds show ML predictions. Plum bars extend from zero to the matched DFT single-point result. Point displacement in population panels is for display only; no fitted trends or replicate error bars are shown. Schematics are not relaxed structures. H1/H2 share energy calculations. Results support three hypothesis families in selected fixed-geometry tests and partially support one; they do not establish reaction barriers or catalytic activity. Single-endpoint energy errors can reach 2.05 eV despite cancellation in endpoint differences.
'''
    (OUT/'FIGURE_CAPTION_EN.txt').write_text(caption,encoding='utf-8')
    print(json.dumps(dict(output=str(OUT),panels=12,ML_segments=25,endpoint_pairs=13,contact_groups=26,orientation_endpoints=31,
        sources_unchanged=True),ensure_ascii=False))

if __name__=='__main__':build()
