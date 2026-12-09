"""Five-family interpretation audit on immutable out-of-fold checkpoints."""
import argparse
import gc
import json
import os
from pathlib import Path
import time
import traceback

from .core import *
from ase.data import covalent_radii
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr


def state_digest(model):
    import hashlib
    h=hashlib.sha256()
    for k,v in model.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def baselines(items,sample,variant=0):
    means=[]
    for role in range(4):
        blocks=[i['embedding'][:,0,:][i['sample']['roles']==role].mean(0)
                for i in items if (i['sample']['roles']==role).any()]
        if not blocks:raise ValueError(('Missing training role reference',role))
        if variant==1:blocks=blocks[::2] or blocks
        means.append(torch.stack(blocks).mean(0))
    return torch.stack(means)[sample['roles']]


def raw_predict(model,sample,key):
    with torch.no_grad(),fixed_rng(key):p=model(sample)
    return float(p['energy']),p['forces'].detach().cpu().numpy()


def fidelity(replay,items,coeffs,bases,attrs,seed=211):
    states=list(coeffs); sizes=[len(items[s]['embedding']) for s in states]
    flat=np.concatenate([np.abs(attrs[s].sum(1)) for s in states]);n=len(flat)
    original={s:items[s]['embedding'][:,0,:] for s in states}
    endpoint=float(replay.target(items,coeffs));rng=np.random.default_rng(seed)
    orders={'high':np.argsort(-flat),'low':np.argsort(flat)}
    orders.update({'random_%02d'%i:rng.permutation(n) for i in range(10)})
    rows=[]
    with torch.no_grad():
        for name,order in orders.items():
            for fraction in [0,.1,.25,.5,.75,1]:
                take=np.zeros(n,dtype=bool);take[order[:int(round(n*fraction))]]=True
                hs={};offset=0
                for s,sz in zip(states,sizes):
                    mask=torch.as_tensor(take[offset:offset+sz],device='cuda')[:,None]
                    hs[s]=torch.where(mask,bases[s],original[s]);offset+=sz
                value=float(replay.target(items,coeffs,hs))
                rows.append(dict(order=name,fraction=fraction,energy_eV=value,
                                 absolute_response_eV=abs(value-endpoint)))
    return rows


def relation_perturbations(model,replay,items,index,seed):
    coeff=RELATIONS[index][1];ss={s:items[s]['sample'] for s in coeff}
    with torch.no_grad():
        pp={s:replay.predict(items[s]) for s in coeff};base=model.relation(ss,pp,index)
        output=[dict(perturbation='original',auxiliary_eV=float(base['auxiliary']),
                     reported_eV=float(base['reported']))]
        # Identity intervention is within the SAME element, never swaps C and N.
        rng=np.random.default_rng(seed)
        for rep in range(10):
            altered={s:dict(x) for s,x in ss.items()}
            for s in altered:
                ids=altered[s]['atom_ids'].clone();z=altered[s]['atoms'].numbers
                for species in np.unique(z):
                    ii=np.flatnonzero((z==species)&(ids.cpu().numpy()>=0)&(ids.cpu().numpy()<10000))
                    if len(ii)>1:ids[ii]=ids[torch.as_tensor(rng.permutation(ii),device='cuda')]
                altered[s]['atom_ids']=ids
            q=model.relation(altered,pp,index)
            output.append(dict(perturbation='mapped_metal_shuffle',repeat=rep,
                auxiliary_eV=float(q['auxiliary']),reported_eV=float(q['reported'])))
        original=model.local_changes.use_changes;model.local_changes.use_changes=False
        try:q=model.relation(ss,pp,index)
        finally:model.local_changes.use_changes=original
        output.append(dict(perturbation='no_aligned_changes',auxiliary_eV=float(q['auxiliary']),reported_eV=float(q['reported'])))
        module=model.relations;weight=module.endpoint_role.weight.detach().clone()
        coefficient=module.signed_coefficient.weight.detach().clone()
        for rep in range(10):
            try:
                module.endpoint_role.weight.copy_(weight[torch.as_tensor(rng.permutation(5),device='cuda')])
                q=model.relation(ss,pp,index)
            finally:module.endpoint_role.weight.copy_(weight)
            output.append(dict(perturbation='endpoint_role_shuffle',repeat=rep,
                auxiliary_eV=float(q['auxiliary']),reported_eV=float(q['reported'])))
        try:
            module.signed_coefficient.weight.zero_();q=model.relation(ss,pp,index)
        finally:module.signed_coefficient.weight.copy_(coefficient)
        output.append(dict(perturbation='no_coefficient_embedding',auxiliary_eV=float(q['auxiliary']),reported_eV=float(q['reported'])))
    assert max(abs(x['reported_eV']-output[0]['reported_eV']) for x in output)<1e-6
    return output,base['attention'].cpu().tolist()


def geometric_scans(model,item,seed):
    sample=item['sample'];atoms=sample['atoms'];ads=atoms.get_tags()==2;z=atoms.numbers
    carbon=np.flatnonzero(ads&(z==6));nitrogen=np.flatnonzero(ads&(z==7))
    if not len(carbon) or not len(nitrogen):return []
    c,n=carbon[0],nitrogen[0];vector=atoms.get_distance(c,n,mic=True,vector=True)
    direction=vector/np.linalg.norm(vector);d0=float(np.linalg.norm(vector))
    dist=atoms.get_all_distances(mic=True)
    nitrogen_group=ads&((z==7)|((z==1)&(dist[:,n]<dist[:,c])))
    normal=np.cross(atoms.cell[0],atoms.cell[1]);normal/=np.linalg.norm(normal)
    nearby=(sample['roles'].cpu().numpy()==2)&(atoms.get_tags()==1)
    origin=atoms.positions[nearby].mean(0) if nearby.any() else None
    energy,_=raw_predict(model,sample,seed);rows=[]
    configurations=[]
    for shift in np.linspace(-.30,.70,17):
        a=atoms.copy();a.positions[nitrogen_group]+=direction*shift
        configurations.append(('CN_distance',d0+shift,a))
    heights=float((atoms.positions[ads]@normal).mean()-(atoms.positions[~ads]@normal).max())
    for shift in np.linspace(-.35,.65,17):
        a=atoms.copy();a.positions[ads]+=normal*shift
        configurations.append(('adsorption_height',heights+shift,a))
    if origin is not None:
        for strain in np.linspace(-.04,.04,9):
            a=atoms.copy();a.positions[nearby]=origin+(a.positions[nearby]-origin)*(1+strain)
            configurations.append(('local_mobile_metal_strain',float(strain),a))
    for variable,value,a in configurations:
        dd=a.get_all_distances(mic=True);np.fill_diagonal(dd,np.inf)
        radii=covalent_radii[z];ratios=dd/(radii[:,None]+radii[None,:])
        if ratios.min()<.65:
            rows.append(dict(variable=variable,x=float(value),available=False,
                             reason='Severe close contact',response_eV=None));continue
        e,f=raw_predict(model,update_atoms(model,sample,a),seed)
        rows.append(dict(variable=variable,x=float(value),available=True,response_eV=e-energy,
                         energy_eV=e,CN_distance_A=float(a.get_distance(c,n,mic=True)),
                         max_predicted_force_eV_A=float(np.linalg.norm(f,axis=1).max()),
                         DFT_label_available=False,state_preserved_assumed=False))
    return rows


def stability(model,replay,item,train_items,attr,seed):
    s=item['sample'];base=item['energy'];F=item['forces'].cpu().numpy();rng=np.random.default_rng(seed)
    rows=[];rankrows=[]
    for repeat in range(3):
        Q=Rotation.random(random_state=rng).as_matrix();a=s['atoms'].copy()
        a.set_cell(a.cell.array@Q.T,scale_atoms=False);a.positions[:]=a.positions@Q.T
        new=update_atoms(model,s,a);e,f=raw_predict(model,new,item['key'])
        cap=replay.capture(new,item['key']);b=baselines(train_items,new)
        ig=integrate(replay,{s['state']:cap},{s['state']:1},{s['state']:b},steps=24)
        corr=spearmanr(np.abs(attr.sum(1)),np.abs(ig['attribution'][s['state']].sum(1))).statistic
        rows.append(dict(transform='rotation',repeat=repeat,energy_difference_eV=abs(e-base),
            force_covariance_MAE_eV_A=float(np.abs(f-F@Q.T).mean()),attribution_spearman=float(corr)))
        order=rng.permutation(len(a));new=permute_sample(model,s,order)
        e,f=raw_predict(model,new,item['key']);cap=replay.capture(new,item['key']);b=baselines(train_items,new)
        ig=integrate(replay,{s['state']:cap},{s['state']:1},{s['state']:b},steps=24)
        inverse=np.argsort(order);corr=spearmanr(np.abs(attr.sum(1)),np.abs(ig['attribution'][s['state']][inverse].sum(1))).statistic
        rows.append(dict(transform='atom_order',repeat=repeat,energy_difference_eV=abs(e-base),
            force_covariance_MAE_eV_A=float(np.abs(f[inverse]-F).mean()),attribution_spearman=float(corr)))
    return rows


def run_fold(fold,out,smoke=False):
    ds,model,provenance=load_fold(fold);replay=Replay(model);before=state_digest(model)
    dst=out/f'fold_{fold:02d}';dst.mkdir(parents=True,exist_ok=True)
    signature=digest(dict(provenance=provenance,script=sha(__file__),core=sha(Path(__file__).with_name('core.py')),smoke=smoke))
    if (dst/'COMPLETE.json').exists():
        assert read(dst/'COMPLETE.json')['signature']==signature;print('SKIP',fold,flush=True);return
    write(dst/'provenance.json',dict(provenance,signature=signature,smoke=smoke,
        baseline='equal-weight per-training-structure mean scalar embedding by role',
        attribution='Layer IG at pre-adapter l=0; l>0 held fixed; not atomic physical energies'))
    started=time.time();test=sorted(s for s,p in ds.splits.items() if p=='test')
    if smoke:test=test[:1]
    train_surfaces=sorted(s for s,p in ds.splits.items() if p=='train')
    train_surfaces=train_surfaces[:2] if smoke else train_surfaces[::max(1,len(train_surfaces)//4)][:4]
    training=[]
    for surface in train_surfaces:
        for state in STATES:
            fid=ds.endpoint_rows[surface,state]['frame_id'];r=ds.by_id[fid]
            if r['endpoint_geometry_flags']:continue
            training.append(replay.capture(model.dataset_sample(ds,fid),fid))
    outputs=[];flat_atoms=[];fidelity_rows=[];change_rows=[];relations=[];relation_attrs=[];interventions=[];scans=[];symmetry=[];observations=[]
    for surface in test:
        endpoint={s:ds.endpoint_rows[surface,s] for s in STATES};items={}
        for state,row in endpoint.items():
            fid=row['frame_id'];items[state]=replay.capture(model.dataset_sample(ds,fid),fid)
        bases={s:baselines(training,i['sample']) for s,i in items.items()}
        attr_by_state={};valid_states=[s for s in STATES if not endpoint[s]['endpoint_geometry_flags']]
        if smoke:valid_states=[s for s in ['clean','CHO','NH2','CHO_NH2','HCONH2'] if s in valid_states]
        for state in valid_states:
            item=items[state];ig=integrate(replay,{state:item},{state:1},{state:bases[state]},steps=16 if smoke else 32)
            attr_by_state[state]=ig['attribution'][state]
            roles=item['sample']['roles'].cpu().numpy();numbers=item['sample']['atoms'].numbers
            # Alternate training-only reference, NOT a test-label-selected baseline.
            alternate=baselines(training,item['sample'],variant=1)
            ig2=integrate(replay,{state:item},{state:1},{state:alternate},steps=16 if smoke else 32)
            rho=spearmanr(np.abs(ig['attribution'][state].sum(1)),np.abs(ig2['attribution'][state].sum(1))).statistic
            record=dict(surface=surface,state=state,frame_id=endpoint[state]['frame_id'],
                energy_native_eV=item['energy'],DFT_native_eV=ds.refs['records'][endpoint[state]['frame_id']]['referenced_energy_eV'],
                roles=roles.tolist(),numbers=numbers.tolist(),positions=item['sample']['atoms'].positions.tolist(),
                cell=item['sample']['atoms'].cell.array.tolist(),tags=item['sample']['atoms'].get_tags().tolist(),
                attribution_signed_eV=ig['attribution'][state].sum(1).tolist(),
                attribution_absolute_eV=np.abs(ig['attribution'][state]).sum(1).tolist(),
                completeness_error_eV=ig['completeness_error_eV'],completeness_pass=ig['completeness_pass'],
                baseline_spearman=float(rho),integration_steps=ig['integration_steps'],
                replay_difference_eV=item['replay_difference_eV'])
            outputs.append(record)
        if 'clean' in attr_by_state:
            for state in valid_states:
                if state=='clean':continue
                coeff={state:1,'clean':-1};attrs={state:attr_by_state[state], 'clean':-attr_by_state['clean']}
                for endpoint_state,att in attrs.items():
                    sample=items[endpoint_state]['sample'];rr=sample['roles'].cpu().numpy()
                    for i in range(len(att)):
                        flat_atoms.append(dict(surface=surface,state=state,endpoint_state=endpoint_state,
                            atom_index=i,role=int(rr[i]),element=sample['atoms'][i].symbol,
                            signed_contribution_eV=float(att[i].sum()),absolute_contribution_eV=float(np.abs(att[i]).sum())))
                curves=fidelity(replay,items,coeff,bases,attrs)
                fidelity_rows.extend(dict(surface=surface,state=state,**r) for r in curves)
        with torch.no_grad():
            nodes={s:replay.predict(i)['node'] for s,i in items.items()}
        for index,(left,right) in enumerate(CHANGE_PAIRS):
            if left not in valid_states or right not in valid_states:continue
            ss,tt=items[left]['sample'],items[right]['sample']
            a={int(k):i for i,k in enumerate(ss['atom_ids'].tolist()) if k>=0}
            b={int(k):i for i,k in enumerate(tt['atom_ids'].tolist()) if k>=0}
            for k in sorted(a.keys()&b.keys()):
                i,j=a[k],b[k]
                h0=nodes[left]['atoms'][i];h1=nodes[right]['atoms'][j]
                g0=ss['geometry'][i];g1=tt['geometry'][j]
                change_rows.append(dict(surface=surface,pair=index,left=left,right=right,
                    atom_id=k,source_atom=i,target_atom=j,element=ss['atoms'][i].symbol,
                    source_role=int(ss['roles'][i]),target_role=int(tt['roles'][j]),
                    feature_change_norm=float((h1-h0).norm()),geometry_change_norm=float((g1-g0).norm()),
                    local_any=bool(ss['roles'][i]<3 or tt['roles'][j]<3)))
        for index,(name,coeff) in enumerate(RELATIONS):
            rr=next(r for r in ds.refs['relations'] if r['surface']==surface and r['relation_index']==index)
            if not rr['valid']:continue
            with torch.no_grad():
                ss={s:items[s]['sample'] for s in coeff};pp={s:replay.predict(items[s]) for s in coeff}
                p=model.relation(ss,pp,index)
            target=rr['delta_eV'];recs,attention=relation_perturbations(model,replay,items,index,fold*101+index)
            relations.append(dict(surface=surface,name=name,index=index,DFT_delta_eV=target,
                reported_eV=float(p['reported']),auxiliary_eV=float(p['auxiliary']),
                endpoint_states=list(coeff),attention=attention))
            if not smoke:
                for target_type,aux_index in [('reported',None),('auxiliary',index)]:
                    attribution=integrate(replay,items,coeff,bases,aux_index=aux_index)
                    for endpoint_state,att in attribution['attribution'].items():
                        roles=items[endpoint_state]['sample']['roles'].cpu().numpy()
                        relation_attrs.append(dict(surface=surface,name=name,target_type=target_type,
                            endpoint_state=endpoint_state,roles=roles.tolist(),
                            signed_eV=att.sum(1).tolist(),absolute_eV=np.abs(att).sum(1).tolist(),
                            completeness_error_eV=attribution['completeness_error_eV'],
                            completeness_pass=attribution['completeness_pass'],
                            integration_steps=attribution['integration_steps']))
            interventions.extend(dict(surface=surface,name=name,index=index,DFT_delta_eV=target,**r) for r in recs)
        for state in ['CO_NH2','CHO_NH2','CONH2','HCONH2']:
            if state not in valid_states:continue
            scans.extend(dict(surface=surface,state=state,**r) for r in geometric_scans(model,items[state],endpoint[state]['frame_id']))
            candidate=[r for r in ds.rows if r['surface']==surface and r['state']==state and not r['geometry_flags']]
            indices=np.linspace(0,len(candidate)-1,min(12,len(candidate)),dtype=int)
            for idx in indices:
                row=candidate[idx];fid=row['frame_id'];s=model.dataset_sample(ds,fid);a=s['atoms'];ads=a.get_tags()==2
                c=np.flatnonzero(ads&(a.numbers==6))[0];n=np.flatnonzero(ads&(a.numbers==7))[0]
                e,_=raw_predict(model,s,fid)
                observations.append(dict(surface=surface,state=state,frame_id=fid,CN_distance_A=float(a.get_distance(c,n,mic=True)),
                    predicted_native_eV=e,target_native_eV=ds.refs['records'][fid]['referenced_energy_eV'],
                    existing_OPT_observation=True,controlled_DFT_scan=False))
        representative=next((s for s in ['HCONH2','CONH2','CHO_NH2','CO_NH2'] if s in attr_by_state),None)
        if representative:
            symmetry.extend(dict(surface=surface,state=representative,**r) for r in stability(model,replay,items[representative],training,
                attr_by_state[representative],fold*101))
        write(dst/'progress.json',dict(pid=os.getpid(),surfaces_done=len({r['surface'] for r in outputs}),
              surfaces_total=len(test),stage='out_of_fold_experiments',seconds=time.time()-started))
        print('SURFACE',fold,surface,'records',len(outputs),'seconds',time.time()-started,flush=True)
    assert state_digest(model)==before and sha(provenance['checkpoint'])==provenance['checkpoint_sha256']
    result=dict(fold=fold,provenance=provenance,atoms=flat_atoms,structures=outputs,fidelity=fidelity_rows,
        aligned_changes=change_rows,relations=relations,relation_attributions=relation_attrs,relation_interventions=interventions,
        geometry_scans=scans,DFT_OPT_observations=observations,symmetry=symmetry,
        parameters_unchanged_verified=True,elapsed_seconds=time.time()-started,smoke=smoke)
    write(dst/'results.json',result)
    write(dst/'COMPLETE.json',dict(signature=signature,success=True,smoke=smoke,
        structures=len(outputs),surfaces=len(test),parameters_unchanged_verified=True,
        completeness_pass_count=sum(r['completeness_pass'] for r in outputs),
        completeness_total=len(outputs),elapsed_seconds=time.time()-started))
    del model,ds;gc.collect();torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--folds',nargs='+',type=int,default=list(range(1,7)));p.add_argument('--smoke',action='store_true')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    for fold in args.folds:
        try:run_fold(fold,args.output,args.smoke)
        except Exception:
            write(args.output/f'fold_{fold:02d}'/'FAILED.json',dict(error=traceback.format_exc(),pid=os.getpid()));raise
    write(args.output/'COMPLETE.json',dict(success=True,folds=args.folds,smoke=args.smoke,
        families_completed=[1,2,3,5],family4='inference interventions complete; retraining separate',
        controlled_DFT_scan_available=False))


if __name__=='__main__':main()
