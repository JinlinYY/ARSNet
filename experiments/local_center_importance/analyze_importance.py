"""Family-clustered importance and ablation summaries; retain counterexamples."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

PROJECT=Path(__file__).resolve().parents[2]
ROOT=PROJECT/'results/local_center_importance_20261009'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def ci(rows,key,seed=211):
    by=defaultdict(list)
    for r in rows:by[r['family']].append(float(r[key]))
    vals=np.array([np.mean(v) for k,v in sorted(by.items())]);assert len(vals)
    rng=np.random.default_rng(seed);draw=vals[rng.integers(0,len(vals),(5000,len(vals)))].mean(1)
    return dict(mean=float(vals.mean()),lo=float(np.quantile(draw,.025)),hi=float(np.quantile(draw,.975)),
        families=len(vals),records=len(rows))

def main():
    raw=read(ROOT/'full/RESULTS.json');plan=read(PROJECT/'results/cross_validation_20261004/FOLD_PLAN.json')
    family={s:f for f,ss in plan['families'].items() for s in ss}
    enrichment=[];curves=[];auc=[];edge_roles=[];quality=[]
    for r in raw['records']:
        s=r['surface'];fam=family[s];node=np.abs(r['node_signed_eV']);edge=np.abs(r['edge']['signed_eV']);roles=np.array(r['roles'])
        local=np.array(r['local_indices']);pairs=np.array(r['directed_edges_local_receiver_sender'])
        for role in range(4):
            mask=roles==role
            if not mask.any():continue
            share=float(node[mask].sum()/node.sum());countshare=float(mask.mean())
            enrichment.append(dict(surface=s,state=r['state'],frame_id=r['frame_id'],family=fam,role=role,
                share=share,atom_share=countshare,enrichment=share/countshare,
                log2_enrichment=float(np.log2(max(share/countshare,1e-15)))))
        by=defaultdict(list)
        for x in r['fidelity']:by[x['kind'],x['order'],x['fraction']].append(x['absolute_response_eV'])
        for (kind,order,fraction),vv in by.items():
            norm=float(node.sum() if kind=='node' else edge.sum());assert norm>1e-12
            curves.append(dict(surface=s,state=r['state'],family=fam,kind=kind,order=order,fraction=fraction,
                absolute_response_eV=float(np.mean(vv)),normalized_response=float(np.mean(vv))/norm))
        for kind in ['node','edge']:
            qq={(x['order'],x['fraction']):x for x in curves if x['surface']==s and x['state']==r['state'] and x['kind']==kind}
            xx=np.array([0,.05,.1,.25,.5]);contrast={}
            for order in ['high','low','random','matched_random']:
                vv=[qq[order,float(f)]['normalized_response'] for f in xx]
                contrast[order+'_AUC']=float(np.trapz(vv,xx)/.5)
            contrast['paired_high_minus_matched_AUC']=contrast['high_AUC']-contrast['matched_random_AUC']
            auc.append(dict(surface=s,state=r['state'],family=fam,kind=kind,**contrast))
        role_abs=np.zeros((3,3));role_count=np.zeros((3,3),int)
        for (i,j),value in zip(pairs,edge):
            a,b=roles[local[i]],roles[local[j]];role_abs[a,b]+=value;role_count[a,b]+=1
        for a in range(3):
            for b in range(3):
                if role_count[a,b]:edge_roles.append(dict(surface=s,state=r['state'],family=fam,receiver_role=a,sender_role=b,
                    importance_share=float(role_abs[a,b]/edge.sum()),edge_share=float(role_count[a,b]/len(edge)),
                    enrichment=float((role_abs[a,b]/edge.sum())/(role_count[a,b]/len(edge)))))
        quality.append(dict(surface=s,state=r['state'],node_IG_pass=r['node_completeness_pass'],edge_IG_pass=r['edge']['completeness_pass'],
            replay_error_eV=r['replay_error_eV'],node_completeness_error_eV=r['node_completeness_error_eV'],edge_completeness_error_eV=r['edge']['completeness_error_eV']))
    evaluation=[dict(r,family=family[r['surface']],paired_error_increase_eV=r['MAE_off_eV']-r['MAE_on_eV']) for r in raw['evaluation']]
    metrics={name:ci(evaluation,name) for name in ['MAE_on_eV','MAE_off_eV','paired_error_increase_eV']}
    bystate={st:{name:ci([r for r in evaluation if r['state']==st],name) for name in metrics} for st in sorted({r['state'] for r in evaluation})}
    relations=[]
    for r in raw['relations']:
        on=abs(r['module_on_eV']-r['DFT_eV']);off=abs(r['module_off_eV']-r['DFT_eV'])
        relations.append(dict(r,family=family[r['surface']],MAE_on_eV=on,MAE_off_eV=off,paired_error_increase_eV=off-on))
    results=dict(energy_metrics=metrics,energy_by_state=bystate,endpoint_energy_evaluation=evaluation,
        role_enrichment=enrichment,role_enrichment_metrics={str(i):ci([r for r in enrichment if r['role']==i],'log2_enrichment') for i in range(4)},
        fidelity_curves=curves,fidelity_AUC=auc,fidelity_metrics={kind:ci([r for r in auc if r['kind']==kind],'paired_high_minus_matched_AUC') for kind in ['node','edge']},
        fidelity_curve_metrics=[dict(kind=kind,order=order,fraction=fraction,**ci([r for r in curves if r['kind']==kind and r['order']==order and r['fraction']==fraction],'normalized_response'))
            for kind in ['node','edge'] for order in ['high','low','random','matched_random'] for fraction in [0,.05,.1,.25,.5,.75,1]],
        edge_role_enrichment=edge_roles,relations=relations,relation_metrics={str(i):{name:ci([r for r in relations if r['relation_index']==i],name) for name in metrics} for i in range(4)},
        quality=quality,counts=dict(importance_structures=len(raw['records']),surfaces=len({r['surface'] for r in raw['records']}),
            families=len({family[r['surface']] for r in raw['records']}),energy_endpoints=len(evaluation),relations=len(relations),
            scalar_features_nodes=sum(len(r['roles']) for r in raw['records']),directed_edges=sum(len(r['edge']['signed_eV']) for r in raw['records']),
            node_completeness_pass=sum(r['node_IG_pass'] for r in quality),edge_completeness_pass=sum(r['edge_IG_pass'] for r in quality)),
        claim='Inference dependence of already-trained checkpoints; not isolated retraining benefit or physical bond energy')
    write(ROOT/'IMPORTANCE_ANALYSIS.json',results)
    print(json.dumps({k:results[k] for k in ['counts','energy_metrics','role_enrichment_metrics','fidelity_metrics']},indent=2))

if __name__=='__main__':main()
