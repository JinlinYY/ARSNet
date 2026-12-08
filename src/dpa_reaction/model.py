"""Keep official DPA descriptor/fitting head and energy-gradient forces.

The center residual acts on invariant node descriptors, before the original
fitting network. No label, slab reference energy, or other state enters a
single-structure prediction. Geometry is used only to select local attention
neighbors; cross-state geometry differences go to the auxiliary relation head.
"""
import copy
import inspect
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from .common import CHECKPOINT, sha
from reaction_state_learning.model import AlignedLocalChanges, RoleAwareRelations
from reaction_state_learning.features import geometric_features
from reaction_state_learning import CHANGE_PAIRS, RELATIONS


class DPAReactionModel(nn.Module):
    def __init__(self, checkpoint=CHECKPOINT, branch="OC20M", improved=False,
                 device="cuda", train_blocks=2):
        super().__init__()
        from deepmd.pt.model.model import get_model
        from ase.data import atomic_numbers
        import deepmd
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
        self.model_params = copy.deepcopy(state["_extra_state"]["model_params"]["model_dict"][branch])
        self.backbone = get_model(self.model_params)
        prefix = f"model.{branch}."
        weights = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        # Exact official architecture/weights: no quiet missing or extra keys.
        self.backbone.load_state_dict(weights, strict=True)
        self.improved, self.branch, self.device_name = improved, branch, device
        self.type_indices = {atomic_numbers[s]: i for i, s in enumerate(self.backbone.get_type_map())}
        self.register_buffer("energy_bias_delta", torch.zeros(119, dtype=torch.float64))
        self.backbone.requires_grad_(False)
        layers = self.backbone.atomic_model.descriptor.repflows.layers
        if not 1 <= train_blocks <= len(layers):
            raise ValueError("Invalid number of trainable DPA layers")
        for layer in layers[-train_blocks:]:
            layer.requires_grad_(True)
        self.backbone.atomic_model.fitting_net.requires_grad_(True)
        if improved:
            self.local_changes = AlignedLocalChanges(128)
            self.center_residual = nn.Linear(128, 128)
            nn.init.zeros_(self.center_residual.weight)
            nn.init.zeros_(self.center_residual.bias)
            self.relations = RoleAwareRelations(128)
        self.to(device)
        self.provenance = dict(checkpoint_sha256=sha(checkpoint), branch=branch,
            upstream="https://github.com/deepmodeling/deepmd-kit/tree/v3.2.0b0",
            deepmd_version=deepmd.__version__, torch_version=torch.__version__,
            official_model_source_sha256=sha(inspect.getfile(type(self.backbone))),
            improved=improved, train_blocks=train_blocks,
            trainable_parameters=sum(p.numel() for p in self.parameters() if p.requires_grad),
            force_mode="negative_gradient_of_single_structure_energy",
            charge_spin="official default [0,1]; no inferred magnetic multiplicity",
            label_convention="raw VASP OPT TOTEN eV and raw Cartesian forces eV/Angstrom")

    @lru_cache(maxsize=256)
    def sample(self, ds, frame_id):
        row, arrays = ds.by_id[frame_id], ds.arrays(frame_id)
        atoms = ds.atoms(frame_id)
        if not np.all(atoms.pbc):
            raise ValueError("Native DPA box interface requires full-periodic source cell")
        roles, distances, geometry = geometric_features(atoms, arrays["roles"])
        def t(value, dtype):
            return torch.as_tensor(value, dtype=dtype, device=self.device_name)
        return dict(coord=t(atoms.positions[None], torch.float64),
            atype=t([[self.type_indices[int(z)] for z in atoms.numbers]], torch.long),
            box=t(atoms.cell.array[None], torch.float64),
            numbers=t(atoms.numbers, torch.long), roles=t(roles, torch.long),
            distances=t(distances, torch.float32), geometry=t(geometry, torch.float32),
            atom_ids=t(arrays["atom_ids"], torch.long), mapping_valid=row["mapping_valid"],
            surface=row["surface"], state=row["state"], frame_id=frame_id,
            target_energy=t(row["energy_eV"], torch.float64),
            target_forces=t(arrays["forces"], torch.float32),
            force_mask=t(~arrays["fixed"], torch.bool))

    def forward(self, sample, use_center=True):
        captured = []
        def adapt(module, inputs, output):
            descriptor = output[0]
            if descriptor.shape != (1, len(sample["numbers"]), 128):
                raise ValueError("Unexpected official DPA descriptor shape")
            # DeePMD returns descriptors in coordinate precision (float64)
            # although its learned parameters are float32. Preserve the
            # original descriptor precision at the fitting-network boundary.
            node = self.local_changes.structure(descriptor[0].float(), sample)
            captured.append(node)
            if use_center:
                delta = self.center_residual(node["atoms"])
                delta = delta * (sample["roles"] < 3).to(delta.dtype)[:, None]
                descriptor = descriptor + delta[None].to(descriptor.dtype)
            return (descriptor,) + output[1:]
        handle = self.backbone.atomic_model.descriptor.register_forward_hook(adapt) if self.improved else None
        # Forces in DeePMD require autograd even during evaluation. In eval mode
        # the upstream model skips the second-derivative training graph.
        try:
            with torch.enable_grad():
                prediction = self.backbone(sample["coord"], sample["atype"], sample["box"])
        finally:
            if handle is not None:
                handle.remove()
        energy = prediction["energy"].reshape(()) + self.energy_bias_delta[sample["numbers"]].sum()
        return dict(energy=energy, forces=prediction["force"][0],
                    node=captured[0] if captured else None)

    def relation(self, samples, predictions, index):
        if not self.improved:
            raise ValueError("Plain control has no auxiliary relation head")
        if len({s["surface"] for s in samples.values()}) != 1:
            raise ValueError("Cross-surface relation forbidden")
        nodes = {s: p["node"] for s, p in predictions.items()}
        example = next(iter(predictions.values()))["energy"]
        changes = {}
        for i, (left, right) in enumerate(CHANGE_PAIRS):
            changes[i] = self.local_changes.change(samples[left], samples[right], nodes[left], nodes[right], i) \
                if left in nodes and right in nodes else (example.new_zeros(128).float(), False)
        auxiliary, attention = self.relations(nodes, changes, index)
        return dict(reported=sum(c * predictions[s]["energy"] for s, c in RELATIONS[index][1].items()),
                    auxiliary=auxiliary, attention=attention)
