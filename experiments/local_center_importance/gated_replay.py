"""Conditional feature/node and post-softmax message/edge attribution.

The all-one edge gates reproduce the trained local MHA. Edge zero removes
off-diagonal messages without renormalization; diagonal messages are retained.
"""
import math
import torch
from torch.nn import functional as F
from eq_explainability.core import Replay

class GatedReplay(Replay):
    def graph(self,item):
        s=item['sample'];ii=torch.where(s['roles']<3)[0]
        dist=s['distances'][ii][:,ii]
        allowed=dist<=self.model.local_changes.cutoff
        pair=allowed&~torch.eye(len(ii),device=ii.device,dtype=torch.bool)
        return dict(selected=ii,allowed=allowed,pairs=torch.nonzero(pair,as_tuple=False))

    def attention(self,h,sample,edge_gates=None):
        module=self.model.local_changes;roles=sample['roles'];ii=torch.where(roles<3)[0]
        if not len(ii):return h,None
        q=h[ii]+module.role_embedding(roles[ii]);mha=module.local_attention
        qkv=F.linear(q,mha.in_proj_weight,mha.in_proj_bias)
        qq,kk,vv=qkv.chunk(3,dim=-1);nh=mha.num_heads;dh=q.shape[-1]//nh
        qq=qq.reshape(-1,nh,dh).transpose(0,1)
        kk=kk.reshape(-1,nh,dh).transpose(0,1)
        vv=vv.reshape(-1,nh,dh).transpose(0,1)
        allowed=sample['distances'][ii][:,ii]<=module.cutoff
        weights=torch.softmax((qq@kk.transpose(-1,-2))/math.sqrt(dh),dim=-1) if allowed.all() else \
            torch.softmax(((qq@kk.transpose(-1,-2))/math.sqrt(dh)).masked_fill(~allowed[None],float('-inf')),dim=-1)
        if edge_gates is not None:
            pairs=torch.nonzero(allowed&~torch.eye(len(ii),device=h.device,dtype=torch.bool),as_tuple=False)
            assert edge_gates.shape==(len(pairs),)
            gate=torch.ones_like(allowed,dtype=h.dtype).index_put((pairs[:,0],pairs[:,1]),edge_gates)
            weights=weights*gate[None]
        update=(weights@vv).transpose(0,1).reshape(len(ii),-1)
        update=F.linear(update,mha.out_proj.weight,mha.out_proj.bias)
        values=module.local_norm(q+update)
        return h.index_copy(0,ii,values),weights

    def predict(self,item,h=None,use_center=True,edge_gates=None):
        from fairchem.core.models.equiformer_v2.so3 import SO3_Embedding
        m=self.model;embedding=item['embedding'];sample=item['sample']
        h=embedding[:,0,:] if h is None else h
        enhanced,weights=self.attention(h,sample,edge_gates)
        scalar=h+m.center_residual(enhanced)*(sample['roles']<3)[:,None] if use_center else h
        tensor=torch.cat([scalar[:,None,:],embedding[:,1:,:]],dim=1)
        x=SO3_Embedding(len(tensor),m.backbone.lmax_list,tensor.shape[-1],tensor.device,tensor.dtype);x.embedding=tensor
        raw=m.backbone.energy_block(x).embedding.narrow(1,0,1).sum()/m.backbone.avg_num_nodes
        if m.backbone.use_energy_lin_ref and m.backbone.load_energy_lin_ref:
            raw=raw+m.backbone.energy_lin_ref[torch.as_tensor(sample['atoms'].numbers,device=h.device)].sum()
        return dict(energy=raw*m.energy_scale+m.energy_mean,enhanced=enhanced,attention=weights)

    def target(self,items,coeffs,hs=None,aux_index=None):
        assert aux_index is None,'This analysis attributes the reported energy, not the auxiliary relation head'
        return sum(c*self.predict(items[s],None if hs is None else hs[s])['energy'] for s,c in coeffs.items())

    def capture(self,sample,key):
        # Base class verifies exact energy-head replay against the full model.
        return super().capture(sample,key)
