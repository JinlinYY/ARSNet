"""Real differentiable upstream EquiformerV2 energy/force fine-tuning.

The reaction-center adapter changes only l=0 channels, preserving SO(3)
transformation laws. Original energy AND direct-vector force heads are retained.
Forces are not claimed to equal the gradient of the energy head.
"""
import importlib.metadata
import inspect
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .model import AlignedLocalChanges, RoleAwareRelations
from .features import geometric_features
from .io import sha256
from . import CHANGE_PAIRS, RELATIONS


class OnlineReactionModel(nn.Module):
    def __init__(self, checkpoint, device='cuda', train_blocks=2, seed=101):
        super().__init__()
        from fairchem.core import OCPCalculator
        from fairchem.core.preprocessing import AtomsToGraphs
        calc = OCPCalculator(checkpoint_path=str(checkpoint), cpu=device == 'cpu', seed=seed)
        trainer = calc.trainer
        self.backbone = trainer.model
        self.device_name = device
        if self.backbone.lmax_list != [4] or not self.backbone.regress_forces:
            raise ValueError('Expected verified 31M OC20 S2EF EquiformerV2 architecture')
        self.local_changes = AlignedLocalChanges(128)
        self.center_residual = nn.Linear(128, 128)
        nn.init.zeros_(self.center_residual.weight)
        nn.init.zeros_(self.center_residual.bias)
        self.relations = RoleAwareRelations(128)
        for name, norm in trainer.normalizers.items():
            if name in ('energy', 'forces'):
                state = norm.state_dict()
                self.register_buffer(name + '_mean', torch.as_tensor(state['mean']).clone())
                self.register_buffer(name + '_scale', torch.as_tensor(state['rmsd']).clone())
        self.a2g = AtomsToGraphs(r_energy=False, r_forces=False, r_edges=False,
                                r_distances=False, r_fixed=True, r_pbc=True)
        if not 1 <= train_blocks <= len(self.backbone.blocks):
            raise ValueError('train_blocks must be between 1 and 8')
        self.backbone.requires_grad_(False)
        for block in self.backbone.blocks[-train_blocks:]: block.requires_grad_(True)
        for module in (self.backbone.norm, self.backbone.energy_block, self.backbone.force_block):
            module.requires_grad_(True)
        self.to(device)
        self.provenance = dict(checkpoint_sha256=sha256(checkpoint),
            upstream='https://github.com/atomicarchitects/equiformer_v2',
            fairchem=importlib.metadata.version('fairchem-core'), torch=torch.__version__,
            source_sha256=sha256(inspect.getfile(type(self.backbone))), train_blocks=train_blocks,
            force_mode='original_direct_equivariant_head_not_energy_gradient',
            trainable_parameters=sum(p.numel() for p in self.parameters() if p.requires_grad))

    def sample(self, atoms, roles, atom_ids=None, surface='inference', state='unknown', mapping_valid=False):
        roles, distances, geometry = geometric_features(atoms, np.asarray(roles))
        def t(x, dtype): return torch.as_tensor(x, dtype=dtype, device=self.device_name)
        return dict(atoms=atoms, roles=t(roles, torch.long), distances=t(distances, torch.float32),
            geometry=t(geometry, torch.float32), surface=surface, state=state,
            mapping_valid=mapping_valid,
            atom_ids=t(atom_ids if atom_ids is not None else np.full(len(atoms), -1), torch.long))

    def dataset_sample(self, dataset, frame_id):
        r, x = dataset.by_id[frame_id], dataset.arrays(frame_id)
        return self.sample(dataset.atoms(frame_id), x['roles'], x['atom_ids'],
                           r['surface'], r['state'], r['mapping_valid'])

    def forward(self, sample, use_center=True):
        from fairchem.core.common.data_parallel import data_list_collater
        # Keep stochastic pretrained dropout off; eval does NOT disable gradients.
        self.backbone.eval()
        captured = []
        def adapt(module, args, embedding):
            if embedding.shape[1:] != (25, 128):
                raise ValueError('Unexpected SO(3) embedding')
            node = self.local_changes.structure(embedding[:, 0, :], sample)
            captured.append(node)
            if not use_center: return embedding
            delta = self.center_residual(node['atoms'])
            delta = delta * (sample['roles'] < 3).to(delta.dtype)[:, None]
            # Out-of-place replacement: do not invalidate saved autograd tensors.
            return torch.cat(((embedding[:, 0, :] + delta)[:, None, :], embedding[:, 1:, :]), dim=1)
        handle = self.backbone.norm.register_forward_hook(adapt)
        batch = data_list_collater([self.a2g.convert(sample['atoms'])], otf_graph=True).to(self.device_name)
        try:
            prediction = self.backbone(batch)
        finally:
            handle.remove()
        result = dict(energy=prediction['energy'].reshape(()) * self.energy_scale + self.energy_mean,
                      node=captured[0])
        if 'forces' in prediction:
            result['forces'] = prediction['forces'] * self.forces_scale + self.forces_mean
        return result

    def relation(self, samples, predictions, index):
        if len({s['surface'] for s in samples.values()}) != 1:
            raise ValueError('Cross-surface relation forbidden')
        coefficients = RELATIONS[index][1]
        if not all(s in samples for s in coefficients):
            raise ValueError('Missing relation endpoint')
        nodes = {s: p['node'] for s, p in predictions.items()}
        changes = {}
        example = next(iter(predictions.values()))['energy']
        for i, (a, b) in enumerate(CHANGE_PAIRS):
            changes[i] = self.local_changes.change(samples[a], samples[b], nodes[a], nodes[b], i) \
                if a in nodes and b in nodes else (example.new_zeros(128), False)
        auxiliary, attention = self.relations(nodes, changes, index)
        reported = sum(c * predictions[s]['energy'] for s, c in coefficients.items())
        return dict(reported=reported, auxiliary=auxiliary, attention=attention)

    def batch_energy(self, samples):
        """Encode a batch of independent structures with the original adapter."""
        from fairchem.core.common.data_parallel import data_list_collater

        self.backbone.eval()
        sizes = [len(sample['atoms']) for sample in samples]

        def adapt(module, args, embeddings):
            updated = []
            for sample, embedding in zip(samples, embeddings.split(sizes)):
                node = self.local_changes.structure(embedding[:, 0, :], sample)
                delta = self.center_residual(node['atoms']) * (sample['roles'] < 3)[:, None]
                updated.append(torch.cat(((embedding[:, 0, :] + delta)[:, None, :], embedding[:, 1:, :]), dim=1))
            return torch.cat(updated)

        batch = data_list_collater([self.a2g.convert(sample['atoms']) for sample in samples],
                                   otf_graph=True).to(self.device_name)
        handle = self.backbone.norm.register_forward_hook(adapt)
        try:
            energy = self.backbone(batch)['energy'].reshape(-1)
        finally:
            handle.remove()
        return energy * self.energy_scale + self.energy_mean
