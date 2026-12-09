"""Exact downstream replay and layer IG, not coordinate or force attribution."""
import os
from pathlib import Path
import sys
import types

PROJECT=Path(__file__).resolve().parents[2]
CAMPAIGN=Path(os.environ.get('CV_CAMPAIGN', PROJECT / 'results/cross_validation'))
os.environ['CV_CAMPAIGN']=str(CAMPAIGN)
os.environ.setdefault('CV_CPU_THREADS','2')
sys.path.insert(0, str(PROJECT / 'experiments'))
sys.path.insert(0, str(PROJECT / 'src'))
import numpy as np
import torch
from cv_training.common import read,write,sha,digest,MODELS
from cv_training.dataset import FoldDataset
from cv_training.experiment import seed_all
from reaction_state_learning.online_model import OnlineReactionModel
from reaction_state_learning import RELATIONS,CHANGE_PAIRS,RELATION_PAIRS,STATES

ROLE_NAMES=['C fragment','N fragment','near metal','far metal']


def source_job(fold,mode='improved'):
    if mode == 'improved':
        p = PROJECT / 'models' / 'frozen_S14' / f'fold_{fold:02d}' / 'best.pt'
    else:
        p = CAMPAIGN / f'fold_{fold:02d}' / 'equiformer_plain_seed101' / 'best.pt'
    if not p.is_file():
        raise FileNotFoundError(p)
    return p


def load_fold(fold,mode='improved'):
    seed_all(101);ds=FoldDataset(fold);p=source_job(fold,mode)
    saved=torch.load(p,map_location='cpu',weights_only=False)
    assert saved['config']['split_hash']==ds.fold_info['split_hash']
    assert saved['config']['dataset_hash'] in (ds.summary['dataset_hash'], 'd0c5cf2b7c370dec8ffaeb5e3a7a03e30bc99ecdd04b8175362e9fbf361ec1c2')
    if mode=='improved':m=OnlineReactionModel(MODELS['equiformer'],'cuda',seed=101)
    else:
        from reaction_state_learning.finetune_baseline import PlainEquiformer
        m=PlainEquiformer(MODELS['equiformer'],'cuda',seed=101)
    m.load_state_dict(saved['model'],strict=True);m.eval();m.requires_grad_(False)
    assert m.provenance['checkpoint_sha256']==saved['config']['foundation_sha256']
    return ds,m,dict(fold=fold,mode=mode,checkpoint=str(p),checkpoint_sha256=sha(p),
                    source_signature=saved['signature'],best_epoch=saved['epoch'],
                    dataset_hash=ds.summary['dataset_hash'],split_hash=ds.fold_info['split_hash'])


def fixed_rng(key):
    """The same SO3 jitter seed is used for original and counterfactual forwards."""
    from contextlib import contextmanager
    @contextmanager
    def context():
        with torch.random.fork_rng(devices=[0]):
            s=int(digest(key)[:8],16)%(2**31);torch.manual_seed(s);torch.cuda.manual_seed(s)
            yield
    return context()


class Replay:
    def __init__(self,model):self.model=model

    @torch.no_grad()
    def capture(self,sample,key):
        captured=[]
        def hook(module,args,out):captured.append(out.detach().clone())
        handle=self.model.backbone.norm.register_forward_hook(hook)
        try:
            with fixed_rng(key):prediction=self.model(sample)
        finally:handle.remove()
        item=dict(sample=sample,embedding=captured[0],key=key,
                  energy=float(prediction['energy']),forces=prediction['forces'].detach())
        replay=self.predict(item)
        difference=abs(float(replay['energy'])-item['energy'])
        assert difference<2e-5,('Energy replay mismatch',key,difference)
        item['replay_difference_eV']=difference
        return item

    def predict(self,item,h=None,use_center=True):
        from fairchem.core.models.equiformer_v2.so3 import SO3_Embedding
        m=self.model;embedding=item['embedding'];sample=item['sample']
        h=embedding[:,0,:] if h is None else h
        node=m.local_changes.structure(h,sample)
        if use_center:
            delta=m.center_residual(node['atoms'])*(sample['roles']<3)[:,None]
            scalar=h+delta
        else:scalar=h
        tensor=torch.cat([scalar[:,None,:],embedding[:,1:,:]],dim=1)
        x=SO3_Embedding(len(tensor),m.backbone.lmax_list,tensor.shape[-1],tensor.device,tensor.dtype)
        x.embedding=tensor
        raw=m.backbone.energy_block(x).embedding.narrow(1,0,1).sum()/m.backbone.avg_num_nodes
        if m.backbone.use_energy_lin_ref and m.backbone.load_energy_lin_ref:
            raw=raw+m.backbone.energy_lin_ref[torch.as_tensor(sample['atoms'].numbers,device=h.device)].sum()
        return dict(energy=raw*m.energy_scale+m.energy_mean,node=node)

    def target(self,items,coeffs,hs=None,aux_index=None):
        ps={s:self.predict(items[s],None if hs is None else hs[s]) for s in coeffs}
        if aux_index is None:return sum(c*ps[s]['energy'] for s,c in coeffs.items())
        ss={s:items[s]['sample'] for s in coeffs}
        return self.model.relation(ss,ps,aux_index)['auxiliary'].reshape(())


def integrate(replay,items,coeffs,baselines,aux_index=None,steps=32):
    original={s:items[s]['embedding'][:,0,:].detach() for s in coeffs}
    delta={s:original[s]-baselines[s] for s in coeffs}
    with torch.no_grad():
        end=float(replay.target(items,coeffs,original,aux_index));start=float(replay.target(items,coeffs,baselines,aux_index))
    for n in [steps,steps*2,steps*4]:
        xx,ww=np.polynomial.legendre.leggauss(n)
        total={s:torch.zeros_like(h) for s,h in original.items()}
        for a,w in zip((xx+1)/2,ww/2):
            hs={s:(baselines[s]+float(a)*delta[s]).detach().requires_grad_(True) for s in coeffs}
            value=replay.target(items,coeffs,hs,aux_index)
            grads=torch.autograd.grad(value,list(hs.values()),allow_unused=False)
            for s,g in zip(hs,grads):total[s]+=float(w)*g.detach()
        attrs={s:total[s]*delta[s] for s in coeffs}
        error=abs(sum(float(x.sum()) for x in attrs.values())-(end-start))
        threshold=.001+.005*abs(end-start)
        if error<=threshold:break
    return dict(attribution={s:x.cpu().numpy() for s,x in attrs.items()},
        endpoint_value_eV=end,baseline_value_eV=start,completeness_error_eV=error,
        integration_steps=n,completeness_pass=error<=threshold)


def permute_sample(model,sample,order):
    atoms=sample['atoms'][order]
    return model.sample(atoms,sample['roles'].cpu().numpy()[order],sample['atom_ids'].cpu().numpy()[order],
        sample['surface'],sample['state'],sample['mapping_valid'])


def base_roles(sample):
    roles=sample['roles'].cpu().numpy().copy();roles[roles==2]=3
    return roles


def update_atoms(model,sample,atoms):
    return model.sample(atoms,base_roles(sample),sample['atom_ids'].cpu().numpy(),
        sample['surface'],sample['state'],sample['mapping_valid'])


def disable_local(self,h,sample):
    """Relation-only branch uses raw role pooling; no local attention or changes."""
    roles=sample['roles'];mask=torch.stack([(roles==i).any() for i in range(3)])
    pooled=[self.pools[i](h[roles==i]) for i in range(3)]
    return dict(token=self.fusion(torch.cat(pooled+[mask.to(h.dtype)])),atoms=h,role_mask=mask)


def configure_variant(model,variant):
    if variant=='relation_only':
        model.local_changes.structure=types.MethodType(disable_local,model.local_changes)
        model.local_changes.use_changes=False
        for p in model.center_residual.parameters():p.requires_grad_(False)
        for module in [model.local_changes.local_attention,model.local_changes.local_norm,
            model.local_changes.role_embedding,model.local_changes.change_mlp,
            model.local_changes.change_pool,model.local_changes.pair_type]:module.requires_grad_(False)
        original=model.forward
        def f(sample,use_center=True):return original(sample,use_center=False)
        model.forward=f
    elif variant=='center_only':
        model.relations.requires_grad_(False)
        for module in [model.local_changes.change_mlp,model.local_changes.change_pool,
                       model.local_changes.pair_type,model.local_changes.pools,
                       model.local_changes.fusion]:module.requires_grad_(False)
    else:raise ValueError(variant)
    return model
