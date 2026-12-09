"""Compact 3 catalysts x 7 states, high-contrast real-geometry oblique view."""
from pathlib import Path
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm,LinearSegmentedColormap
from matplotlib.patches import Circle,Ellipse
from ase import Atoms
from ase.data import covalent_radii,chemical_symbols
from ase.geometry import find_mic

PROJECT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(PROJECT/'src'))
def display_copy(atoms,metal_elements):
    a=atoms.copy()
    ads=~np.isin(a.numbers,list(metal_elements))
    # Unwrap the adsorbate cluster around a real adsorbate atom using PBC.
    # Only whole-cell translations and rigid frame rotations are applied.
    if ads.any():
        idx=np.flatnonzero(ads); anchor=a.positions[idx[0]].copy()
        a.positions[idx]=anchor+find_mic(a.positions[idx]-anchor,a.cell,a.pbc)[0]
        scaled=a.get_scaled_positions(wrap=False)
        shift=np.zeros(3); shift[:2]=.5-scaled[idx,:2].mean(axis=0)
        scaled+=shift; scaled[~ads,:2]%=1.
        a.set_scaled_positions(scaled)
    normal=np.cross(a.cell[0],a.cell[1]); normal/=np.linalg.norm(normal)
    if normal@a.cell[2]<0: normal=-normal
    x=a.cell[0]/np.linalg.norm(a.cell[0]); y=np.cross(normal,x)
    basis=np.column_stack([x,y,normal])
    a.positions=a.positions@basis
    a.set_cell(a.cell.array@basis,scale_atoms=False)
    return a
ROOT=PROJECT/'results/local_center_importance_20261009/three_surface_overlay'
SURFACES=['CuPd_110','Ni3Zn_100','GaPt3_100']
SURFACE_LABELS=['CuPd (110)','Ni$_3$Zn (100)','GaPt$_3$ (100)']
STATES=['CHO','NH2','CO','CO_NH2','CHO_NH2','CONH2','HCONH2']
TITLES=['CHO','NH$_2$','CO','CO + NH$_2$','CHO + NH$_2$','CONH$_2$','HCONH$_2$']
NODE_CMAP=LinearSegmentedColormap.from_list('gray_hot',[(0,'#E4EAF0'),(.16,'#E4EAF0'),(.35,'#FFD04A'),(.60,'#F36E26'),(.82,'#D51F45'),(1,'#79002D')])
EDGE_CMAP=LinearSegmentedColormap.from_list('message_blue',['#9ED7E9','#147BC1','#07255E'])
GAMMA=.22;AZIMUTH=-55.;ELEVATION=32.

def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def basis():
    a,e=np.deg2rad([AZIMUTH,ELEVATION]);camera=np.array([np.cos(e)*np.cos(a),np.cos(e)*np.sin(a),np.sin(e)])
    right=np.array([-np.sin(a),np.cos(a),0]);return np.array([right,np.cross(camera,right),camera]).T

def radius(z):return min(1.08,.75*float(covalent_radii[z])) if z not in [1,6,7,8] else {1:.26,6:.51,7:.54,8:.51}[z]

def prepare(r):
    a=Atoms(numbers=r['numbers'],positions=r['positions'],cell=r['cell'],pbc=r['pbc'])
    metals=sorted(set(a.numbers[np.array(r['roles'])>=2]));d=display_copy(a,metals)
    assert np.allclose(a.get_all_distances(mic=True),d.get_all_distances(mic=True),atol=1e-6)
    pairs={};selected=np.array(r['local_indices'])
    for (i,j),v in zip(r['directed_edges_local_receiver_sender'],r['edge']['signed_eV']):
        key=tuple(sorted((int(selected[i]),int(selected[j]))));pairs[key]=pairs.get(key,0.)+abs(v)
    top=sorted(pairs.items(),key=lambda t:-t[1])[:3]
    return a,d,pairs,top

def sphere(ax,xy,r,rgba,layer):
    color=np.array(rgba[:3]);ax.add_patch(Circle(xy,r,facecolor=color*.88,edgecolor='#48535C',lw=.33,zorder=layer))
    for k in range(1,8):
        t=k/8;rr=r*(1-.075*k);center=xy+np.array([-.06*r,.08*r])*t
        lit=np.clip(color*(.88+.13*t)+.013*t,0,1)
        ax.add_patch(Circle(center,rr,facecolor=lit,edgecolor='none',zorder=layer+k*.001))
    ax.add_patch(Ellipse(xy+[-.27*r,.31*r],.25*r,.14*r,angle=35,facecolor='white',alpha=.15,edgecolor='none',zorder=layer+.009))

def draw(ax,r,prep,nn,en,lim):
    a,d,pairs,top=prep;proj=basis();p=d.positions@proj;node=np.abs(r['node_signed_eV']);roles=np.array(r['roles'])
    events=[];ads=np.flatnonzero(roles<2)
    for k,i in enumerate(ads):
        for j in ads[k+1:]:
            v=find_mic(d.positions[j]-d.positions[i],d.cell,d.pbc)[0]
            if np.linalg.norm(v)<1.18*(covalent_radii[a.numbers[i]]+covalent_radii[a.numbers[j]]):
                q=np.array([d.positions[i],d.positions[i]+v])@proj
                events.append((q[:,2].mean(),'line',dict(q=q,width=.4,color='#69737B')))
    display=[]
    for (i,j),value in top:
        vector=find_mic(d.positions[j]-d.positions[i],d.cell,d.pbc)[0];segments=[]
        for start,end in [(d.positions[i],d.positions[i]+vector),(d.positions[j]-vector,d.positions[j])]:
            q=np.array([start,end])@proj
            if any(np.allclose(q,old,atol=1e-6) for old in segments):continue
            segments.append(q);v=q[1]-q[0];dist=np.linalg.norm(v)
            if dist<1e-8:continue
            left=min(.35*dist,radius(a.numbers[i])*.83);right=min(.35*dist,radius(a.numbers[j])*.83)
            q=np.array([q[0]+v/dist*left,q[1]-v/dist*right]);score=float(en(value))
            events.append((q[:,2].mean()+.05,'line',dict(q=q,width=.45+1.75*score,color=EDGE_CMAP(score))))
        display.append(dict(pair=[i,j],pair_absolute_IG_eV=value))
    events.extend((p[i,2],'atom',dict(i=i)) for i in range(len(a)))
    for rank,(_,kind,args) in enumerate(sorted(events,key=lambda t:t[0])):
        layer=rank*.02
        if kind=='atom':
            i=args['i'];sphere(ax,p[i,:2],radius(int(a.numbers[i])),NODE_CMAP(nn(node[i])),layer)
        else:
            q=args['q'];ax.plot(q[:,0],q[:,1],color=args['color'],lw=args['width'],zorder=layer,solid_capstyle='round')
    # Only the useful C/N/O labels remain; omit metal row numbers and callouts.
    heavy=sorted(np.flatnonzero((roles<2)&(a.numbers!=1)),key=lambda i:p[i,0])
    cx=float(p[heavy,0].mean());top_y=float(p[heavy,1].max())
    for k,i in enumerate(heavy):
        target=(cx+(k-(len(heavy)-1)/2)*1.45,top_y+1.0+.30*(k%2))
        ax.annotate(chemical_symbols[a.numbers[i]],p[i,:2],xytext=target,textcoords='data',ha='center',va='center',fontsize=5.7,
            zorder=100,color='#181818',arrowprops=dict(arrowstyle='-',lw=.35,color='#181818'),
            bbox=dict(facecolor='white',edgecolor='none',pad=.12,alpha=.8))
    ax.set_xlim(*lim[0]);ax.set_ylim(*lim[1]);ax.set_aspect('equal');ax.axis('off')
    return display

def main():
    raw=json.loads((ROOT/'ATTRIBUTIONS_21.json').read_text(encoding='utf-8'));records=raw['records'];lookup={(r['surface'],r['state']):r for r in records}
    prepared={key:prepare(r) for key,r in lookup.items()}
    nmax=max(max(np.abs(r['node_signed_eV'])) for r in records);emax=max(max(p[2].values()) for p in prepared.values())
    nn=PowerNorm(GAMMA,0,nmax);en=PowerNorm(.32,0,emax)
    plt.rcParams.update({'font.family':'Arial','font.size':7,'font.weight':'normal','axes.titleweight':'normal',
        'pdf.fonttype':42,'svg.fonttype':'none','text.color':'#181818','mathtext.default':'regular'})
    fig=plt.figure(figsize=(183/25.4,104/25.4));grid=fig.add_gridspec(3,7,left=.065,right=.993,top=.915,bottom=.17,wspace=.015,hspace=.005)
    rendered=[]
    for row,surface in enumerate(SURFACES):
        points=np.concatenate([prepared[surface,state][1].positions@basis() for state in STATES])
        lo=points.min(0)-1.25;hi=points.max(0)+1.50;lim=[(lo[0],hi[0]),(lo[1],hi[1])]
        for col,state in enumerate(STATES):
            ax=fig.add_subplot(grid[row,col]);selected=draw(ax,lookup[surface,state],prepared[surface,state],nn,en,lim)
            if row==0:ax.set_title(TITLES[col],fontsize=7.2,pad=9)
            if col==0:
                ax.text(-.33,.5,SURFACE_LABELS[row],transform=ax.transAxes,rotation=90,ha='center',va='center',fontsize=7.5)
                ax.text(-.33,1.02,chr(97+row),transform=ax.transAxes,ha='center',va='bottom',fontsize=9,fontweight='bold')
            rendered.append(dict(surface=surface,state=state,shown_message_pairs=selected,view_limits=lim))
    # Only the two essential scales remain; all narrative notes stay in guide.
    ca=fig.add_axes([.145,.085,.30,.018]);cb=fig.colorbar(plt.cm.ScalarMappable(norm=nn,cmap=NODE_CMAP),cax=ca,orientation='horizontal')
    ticks=[0,.001,.01,.1,nmax];cb.set_ticks(ticks,labels=['0','0.001','0.01','0.1',f'{nmax:.3g}']);cb.ax.tick_params(labelsize=5.9,pad=1,length=2)
    cb.set_label('Node importance |IG| (eV)',fontsize=7,labelpad=2)
    ca=fig.add_axes([.63,.085,.30,.018]);cb=fig.colorbar(plt.cm.ScalarMappable(norm=en,cmap=EDGE_CMAP),cax=ca,orientation='horizontal')
    ticks=[0,.001,.01,emax];cb.set_ticks(ticks,labels=['0','0.001','0.01',f'{emax:.3g}']);cb.ax.tick_params(labelsize=5.9,pad=1,length=2)
    cb.set_label('Edge importance |IG| sum (eV)',fontsize=7,labelpad=2)
    paths={}
    for ext in ['pdf','svg','png']:
        path=ROOT/('THREE_SURFACES_SEVEN_STATES_3D.'+ext);fig.savefig(path,dpi=600,facecolor='white');paths[ext]=str(path)
    plt.close(fig)
    write(ROOT/'FIGURE_SOURCE_DATA.json',dict(output_files=paths,records=records,rendered=rendered,provenance=raw['provenance'],
        selection=raw['selection_rule'],camera=dict(azimuth_deg=AZIMUTH,elevation_deg=ELEVATION),
        node_color_scale=dict(type='PowerNorm',gamma=GAMMA,min_eV=0,max_eV=nmax),edge_color_scale=dict(type='PowerNorm',gamma=.32,min_eV=0,max_eV=emax),
        same_color_scale_for_21=True,geometry_scale='Common within each surface row; separate fitting across surfaces',
        geometry_preserved=True,displayed_pairs='Strongest three undirected sums of absolute directed edge IG, per structure',
        display_only='Palette, normalization, layout, sphere rendering; attribution values not altered'))
    guide='See the figure README for panel descriptions and source data.'
    (ROOT/'FIGURE_GUIDE.md').write_text(guide,encoding='utf-8')
    print('THREE_SURFACE_FIGURE_COMPLETE',json.dumps(paths),flush=True)

if __name__=='__main__':main()
