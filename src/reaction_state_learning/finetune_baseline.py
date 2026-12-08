"""Unmodified EquiformerV2 E/F fine-tuning control; no new trainable modules."""
import importlib.metadata
import inspect
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .finetune_final import FinalDataset
from .io import read_json, write_json, sha256
from . import RELATIONS

class PlainEquiformer(nn.Module):
    def __init__(self,checkpoint,device='cuda',train_blocks=2,seed=101):
        super().__init__()
        from fairchem.core import OCPCalculator
        from fairchem.core.preprocessing import AtomsToGraphs
        trainer=OCPCalculator(checkpoint_path=str(checkpoint),cpu=device=='cpu',seed=seed).trainer
        self.backbone=trainer.model;self.device_name=device
        assert self.backbone.lmax_list==[4] and self.backbone.regress_forces
        for name,norm in trainer.normalizers.items():
            if name in ('energy','forces'):
                state=norm.state_dict()
                self.register_buffer(name+'_mean',torch.as_tensor(state['mean']).clone())
                self.register_buffer(name+'_scale',torch.as_tensor(state['rmsd']).clone())
        self.a2g=AtomsToGraphs(r_energy=False,r_forces=False,r_edges=False,r_distances=False,r_fixed=True,r_pbc=True)
        assert 1<=train_blocks<=len(self.backbone.blocks)
        self.backbone.requires_grad_(False)
        for block in self.backbone.blocks[-train_blocks:]:block.requires_grad_(True)
        for module in (self.backbone.norm,self.backbone.energy_block,self.backbone.force_block):module.requires_grad_(True)
        self.to(device)
        self.provenance=dict(checkpoint_sha256=sha256(checkpoint),upstream='https://github.com/atomicarchitects/equiformer_v2',fairchem=importlib.metadata.version('fairchem-core'),torch=torch.__version__,source_sha256=sha256(inspect.getfile(type(self.backbone))),train_blocks=train_blocks,force_mode='original_direct_equivariant_head_not_energy_gradient',trainable_parameters=sum(p.numel() for p in self.parameters() if p.requires_grad),baseline_code_sha256=sha256(__file__),new_modules=False,training_relation_supervision=False)

    def dataset_sample(self,dataset,frame_id):
        r=dataset.by_id[frame_id]
        return dict(atoms=dataset.atoms(frame_id),surface=r['surface'],state=r['state'])

    def forward(self,sample,use_center=True):
        from fairchem.core.common.data_parallel import data_list_collater
        self.backbone.eval()
        batch=data_list_collater([self.a2g.convert(sample['atoms'])],otf_graph=True).to(self.device_name)
        p=self.backbone(batch)
        return dict(energy=p['energy'].reshape(())*self.energy_scale+self.energy_mean,forces=p['forces']*self.forces_scale+self.forces_mean)

def main():
    from . import finetune
    args=finetune.parser().parse_args()
    if args.relation_weight!=0:
        raise ValueError('Plain E/F baseline requires --relation-weight 0')
    original_load=finetune.load_references; original_evaluate=finetune.evaluate
    relation_labels=read_json(args.references)['relations']
    def load_no_training_relations(dataset,path):
        refs=original_load(dataset,path)  # Full immutable file/hash verified first.
        return {**refs,'relations':[]}  # Explicit runtime selection, no label-file edits.
    @torch.no_grad()
    def evaluate(model,dataset,refs,ids):
        result=original_evaluate(model,dataset,refs,ids)
        splits={dataset.by_id[f]['split'] for f in ids};errors=[]
        for row in relation_labels:
            if not row['valid'] or row['split'] not in splits:continue
            coeff=RELATIONS[row['relation_index']][1]
            predicted=sum(coeff[s]*float(model(model.dataset_sample(dataset,f))['energy']) for s,f in row['endpoint_ids'].items())
            errors.append(abs(predicted-row['delta_eV']))
        result.update(relation_count=len(errors),reported_relation_MAE_eV=float(np.mean(errors)) if errors else None,auxiliary_relation_MAE_eV=None)
        return result
    finetune.StateDataset=FinalDataset
    finetune.OnlineReactionModel=PlainEquiformer
    finetune.load_references=load_no_training_relations
    finetune.evaluate=evaluate
    finetune.train(args)
    status=Path(args.output)/'TRAINING_STATUS.json';r=read_json(status)
    r['note']='Plain EquiformerV2 E/F baseline; no added modules or relation training; full validation split; test not used. Same single-frame update budget, not identical FLOPs.'
    write_json(status,r)

if __name__=='__main__':main()
