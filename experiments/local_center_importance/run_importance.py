"""Frozen OOF local-center importance, matched masking and inference ablation."""
import argparse
from collections import defaultdict
import gc
import json
import os
from pathlib import Path
import sys
import time
os.environ.setdefault('CV_CPU_THREADS','2')
PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'experiments'))
sys.path.insert(0, str(PROJECT / 'src'))
import numpy as np
import torch
from scipy.stats import spearmanr
from eq_explainability.core import load_fold,integrate,read,write,sha,digest,RELATIONS
from eq_explainability.run import baselines,state_digest
from gated_replay import GatedReplay

OUT=PROJECT/'results/local_center_importance_20261009'
DISC=PROJECT/'results/mechanism_discovery_20261009'
FRACTIONS=[0,.05,.1,.25,.5,.75,1.]
RANDOM_REPEATS=20

def edge_integrate(replay,item,steps=24):
    graph=replay.graph(item);n=len(graph['pairs']);base=torch.zeros(n,device='cuda');end=torch.ones_like(base)
    with torch.no_grad():lo=float(replay.predict(item,edge_gates=base)['energy']);hi=float(replay.predict(item,edge_gates=end)['energy'])
    for count in [steps,steps*2,steps*4]:
        xx,ww=np.polynomial.legendre.leggauss(count);total=torch.zeros_like(base)
        for a,w in zip((xx+1)/2,ww/2):
            gate=torch.full_like(base,float(a),requires_grad=True)
            energy=replay.predict(item,edge_gates=gate)['energy']
            gradient=torch.autograd.grad(energy,gate)[0];total+=float(w)*gradient.detach()
        err=abs(float(total.sum())-(hi-lo));threshold=.0002+.005*abs(hi-lo)
        if err<=threshold:break
    return dict(signed_eV=total.cpu().tolist(),completeness_error_eV=err,completeness_pass=err<=threshold,
        integration_steps=count,full_eV=hi,no_offdiagonal_messages_eV=lo)

def mask_experiments(replay,item,baseline,node_scores,edge_scores,seed):
    roles=item['sample']['roles'].cpu().numpy();original=item['embedding'][:,0,:]
    graph=replay.graph(item);pairs=graph['pairs'].cpu().numpy();ii=graph['selected'].cpu().numpy()
    distances=item['sample']['distances'].cpu().numpy();rng=np.random.default_rng(seed)
    with torch.no_grad():endpoint=float(replay.predict(item)['energy'])
    results=[]
    for kind,scores in [('node',node_scores),('edge',edge_scores)]:
        n=len(scores);high=np.argsort(-np.abs(scores),kind='stable');low=high[::-1].copy()
        # Node role counts are matched. For edges, receiver, source role and
        # 1-A distance bins are matched, preserving the erased in-degree.
        keys=roles.tolist() if kind=='node' else [(int(ii[i]),int(roles[ii[j]]),int(distances[ii[i],ii[j]])) for i,j in pairs]
        groups=defaultdict(list)
        for i,k in enumerate(keys):groups[str(k)].append(i)
        for fraction in FRACTIONS:
            k=int(round(n*fraction));chosen=high[:k]
            orders=[('high',0,chosen),('low',0,low[:k])]
            for rep in range(RANDOM_REPEATS):
                orders.append(('random',rep,rng.choice(n,k,replace=False)))
                matched=[]
                for key,pool in groups.items():
                    count=sum(str(keys[i])==key for i in chosen)
                    if count:matched.extend(rng.choice(pool,count,replace=False))
                assert len(matched)==k
                orders.append(('matched_random',rep,np.array(matched,dtype=int)))
            for order,rep,take in orders:
                with torch.no_grad():
                    if kind=='node':
                        keep=torch.ones(n,device='cuda',dtype=torch.bool);keep[torch.as_tensor(take,device='cuda',dtype=torch.long)]=False
                        h=torch.where(keep[:,None],original,baseline);energy=float(replay.predict(item,h=h)['energy'])
                    else:
                        gate=torch.ones(n,device='cuda');gate[torch.as_tensor(take,device='cuda',dtype=torch.long)]=0
                        energy=float(replay.predict(item,edge_gates=gate)['energy'])
                results.append(dict(kind=kind,order=order,repeat=rep,fraction=fraction,masked_count=k,
                    energy_eV=energy,absolute_response_eV=abs(energy-endpoint),signed_response_eV=energy-endpoint))
    return results

def run(smoke=False):
    OUT.mkdir(parents=True,exist_ok=True);manifest=read(DISC/'MANIFEST.json')
    eligible={r['frame_id']:r for r in manifest if r['authoritative_endpoint']}
    protocol=dict(training=False,target='independent structure energy in native referenced units; same-reference errors equal total-energy errors',
        nodes='Layer integrated gradients of scalar embeddings; training-only role-mean baseline; l>0 fixed',
        edges='Integrated gradients of post-softmax off-diagonal message gates in the trained local MHA; self messages retained',
        masks='No atoms removed. Node scalar features replaced by training reference; edge messages gated without re-normalization.',
        random_node_match='role counts',random_edge_match='receiver identity, sender role, floor(distance/A)',
        random_repeats=RANDOM_REPEATS,fractions=FRACTIONS,smoke=smoke,
        independent_units='18 composition families, 19 surfaces; endpoint states nested within families',
        representatives='Three geometry-discovery DFT representatives fixed before this importance analysis',
        inference_ablation='same trained improved weights, disable center residual only; not a separately retrained module ablation',
        causal_scope='Dependence of frozen model outputs, not proof of physical atomic or bond energy contributions',
        code_hashes={n:sha(Path(__file__).with_name(n)) for n in ['gated_replay.py','run_importance.py']},
        source_manifest_sha256=sha(DISC/'MANIFEST.json'))
    target=OUT/('smoke' if smoke else 'full');target.mkdir(parents=True,exist_ok=True)
    if (target/'PROTOCOL.json').exists() and read(target/'PROTOCOL.json')!=protocol:
        assert not (target/'COMPLETE.json').exists() and not list(target.glob('fold_*.json'))
        old=read(target/'PROTOCOL.json');write(target/('PROTOCOL_PREVIOUS_'+digest(old)[:12]+'.json'),old)
    write(target/'PROTOCOL.json',protocol);started=time.time()
    for fold in ([1] if smoke else range(1,7)):
        path=target/f'fold_{fold:02d}.json'
        if path.exists():continue
        ds,model,proof=load_fold(fold);replay=GatedReplay(model);before=state_digest(model)
        training=[];surfaces=sorted(s for s,v in ds.splits.items() if v=='train')
        surfaces=surfaces[::max(1,len(surfaces)//4)][:4]
        for surface in surfaces:
            for state in ['clean','CO','CHO','NH2','CO_NH2','CHO_NH2','CONH2','HCONH2']:
                r=ds.endpoint_rows[surface,state]
                if not r['endpoint_geometry_flags']:training.append(replay.capture(model.dataset_sample(ds,r['frame_id']),r['frame_id']))
        records=[];evaluation=[];refs=[]
        test_rows=sorted([r for r in ds.endpoint_rows.values() if ds.splits[r['surface']]=='test' and not r['endpoint_geometry_flags']],key=lambda r:(r['surface'],r['state']))
        if smoke:test_rows=[r for r in test_rows if r['frame_id'] in eligible][:1]
        for r in test_rows:
            fid=r['frame_id'];assert ds.splits[r['surface']]=='test'
            item=replay.capture(model.dataset_sample(ds,fid),fid)
            with torch.no_grad():
                full=float(replay.predict(item)['energy']);off=float(replay.predict(item,use_center=False)['energy'])
            truth=ds.refs['records'][fid]['referenced_energy_eV']
            evaluation.append(dict(surface=r['surface'],state=r['state'],frame_id=fid,fold=fold,DFT_eV=truth,
                module_on_eV=full,module_off_eV=off,MAE_on_eV=abs(full-truth),MAE_off_eV=abs(off-truth)))
            if fid not in eligible:continue
            base=baselines(training,item['sample']);ig=integrate(replay,{'state':item},{'state':1},{'state':base},steps=24)
            node=np.asarray(ig['attribution']['state']).sum(1);edge=edge_integrate(replay,item)
            graph=replay.graph(item);s=item['sample'];a=s['atoms']
            curves=mask_experiments(replay,item,base,node,np.array(edge['signed_eV']),fold*101+len(records))
            record=dict(frame_id=fid,surface=r['surface'],state=r['state'],fold=fold,numbers=a.numbers.tolist(),
                positions=a.positions.tolist(),cell=a.cell.array.tolist(),pbc=a.pbc.tolist(),roles=s['roles'].cpu().tolist(),
                atom_ids=s['atom_ids'].cpu().tolist(),local_indices=graph['selected'].cpu().tolist(),
                directed_edges_local_receiver_sender=graph['pairs'].cpu().tolist(),node_signed_eV=node.tolist(),
                node_completeness_error_eV=ig['completeness_error_eV'],node_completeness_pass=ig['completeness_pass'],
                node_integration_steps=ig['integration_steps'],node_baseline_eV=ig['baseline_value_eV'],edge=edge,
                full_energy_eV=full,replay_error_eV=item['replay_difference_eV'],fidelity=curves)
            records.append(record)
            write(target/f'partial_{fold:02d}.json',dict(records=records,evaluation=evaluation))
            write(target/'PROGRESS.json',dict(fold=fold,finished_records=len(records),elapsed_seconds=time.time()-started))
            print('IMPORTANCE',fold,r['surface'],r['state'],'nodes',len(node),'edges',len(edge['signed_eV']),flush=True)
        for row in ds.refs['relations']:
            if not row['valid'] or ds.splits[row['surface']]!='test':continue
            coeff=RELATIONS[row['relation_index']][1]
            pp={x['state']:x for x in evaluation if x['surface']==row['surface']}
            if all(s in pp for s in coeff):
                refs.append(dict(surface=row['surface'],relation_index=row['relation_index'],name=RELATIONS[row['relation_index']][0],
                    DFT_eV=row['delta_eV'],**{k:sum(c*pp[s][k] for s,c in coeff.items()) for k in ['module_on_eV','module_off_eV']}))
        assert state_digest(model)==before and sha(proof['checkpoint'])==proof['checkpoint_sha256']
        proof.update(parameters_unchanged=True,training=False,baseline_training_surfaces=surfaces)
        write(path,dict(records=records,evaluation=evaluation,relations=refs,provenance=proof))
        del model,ds,training,replay;gc.collect();torch.cuda.empty_cache()
    folds=[read(target/f'fold_{i:02d}.json') for i in ([1] if smoke else range(1,7))]
    result=dict(protocol=protocol,records=[r for f in folds for r in f['records']],
        evaluation=[r for f in folds for r in f['evaluation']],relations=[r for f in folds for r in f['relations']],
        provenance=[f['provenance'] for f in folds],elapsed_seconds=time.time()-started)
    write(target/'RESULTS.json',result);write(target/'COMPLETE.json',dict(status='COMPLETE',structures=len(result['records']),
        new_training=False,node_completeness_all=all(r['node_completeness_pass'] for r in result['records']),
        edge_completeness_all=all(r['edge']['completeness_pass'] for r in result['records'])))
    print('IMPORTANCE_COMPLETE',len(result['records']),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');a=p.parse_args();run(a.smoke)
