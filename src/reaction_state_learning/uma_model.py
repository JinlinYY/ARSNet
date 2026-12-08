"""Differentiable official UMA + existing local-change/relation modules.

No ASE-calculator/detached embedding path is used for training. The pretrained
scalar head is retained, and forces are -dE/dR INCLUDING the center adapter.
The adapter only changes l=0 channels. This is single-system, single-device
training; compiled/merged experts and graph-parallel execution are not used.
"""
import importlib.metadata
import inspect
from pathlib import Path
import torch
from torch import nn
from torch.nn.attention import sdpa_kernel, SDPBackend
from .backends import resolve_uma_task
from .io import sha256
from .model import AlignedLocalChanges, RoleAwareRelations
from .online_model import OnlineReactionModel


def load_official_uma(checkpoint):
    version = importlib.metadata.version('fairchem-core')
    if int(version.split('.')[0]) != 2:
        raise RuntimeError('UMA requires fairchem-core 2.x in a separate environment; '
                           'do not upgrade the existing EquiformerV2 environment')
    from fairchem.core.units.mlip_unit.utils import load_inference_model
    if Path(checkpoint).is_file():
        path = str(Path(checkpoint).resolve())
    else:
        from fairchem.core.calculate.pretrained_mlip import pretrained_checkpoint_path_from_name
        try:
            path = pretrained_checkpoint_path_from_name(checkpoint)
        except Exception as exc:
            raise RuntimeError('Cannot obtain official UMA checkpoint. Accept the model '
                               'conditions and log in to Hugging Face, or supply a local '
                               'trusted --checkpoint. No access-gate workaround is used.') from exc
    # EMA matches the upstream pretrained inference default. No experts are merged.
    model, saved = load_inference_model(path, use_ema=True,
        overrides={'backbone': {'otf_graph': True, 'activation_checkpointing': False}})
    # Wigner CUDA graphs are inference acceleration, not the differentiable path.
    if hasattr(model.module.backbone, 'use_cuda_graph_wigner'):
        model.module.backbone.use_cuda_graph_wigner = False
    return model.module, saved, path, version


def disable_derivative_outputs(model):
    """Evaluate the retained energy head once; differentiate physical E ourselves.

    Upstream heads otherwise consume the autograd graph during inference. Support
    both fairchem 2.4 flags and the newer shared GradRegressConfig.
    """
    bb = model.backbone
    direct = getattr(getattr(bb, 'regress_config', bb), 'direct_forces', False)
    if direct:
        raise ValueError('Expected an energy-conserving UMA checkpoint, not a direct-force model')
    for module in model.modules():
        for attr in ('regress_forces', 'regress_stress'):
            if hasattr(module, attr):
                setattr(module, attr, False)
        cfg = getattr(module, 'regress_config', None)
        if cfg is not None:
            cfg.forces = cfg.stress = cfg.hessian = False


class UMAReactionModel(OnlineReactionModel):
    energy_convention = 'raw_DFT_total_energy_eV'

    def __init__(self, checkpoint='uma-s-1p1', device='cuda', train_blocks=2,
                 seed=101, task='oc20-mads'):
        nn.Module.__init__(self)
        from hydra.utils import instantiate
        torch.manual_seed(seed)
        self.device_name, self.requested_task = device, task
        self.task_name = resolve_uma_task(task)
        self.backbone, saved, path, version = load_official_uma(str(checkpoint))
        tasks = [instantiate(t) for t in saved.tasks_config]
        matching = [t for t in tasks if t.property == 'energy' and self.task_name in t.datasets]
        if len(matching) != 1:
            raise ValueError('Checkpoint must contain exactly one energy task for ' + self.task_name)
        energy_task = matching[0]
        self.energy_task_key = energy_task.name
        self.energy_normalizer = energy_task.normalizer
        self.element_references = energy_task.element_references
        self.register_buffer('energy_scale', self.energy_normalizer.rmsd.detach().clone())
        force_tasks = [t for t in tasks if t.property == 'forces' and self.task_name in t.datasets]
        force_scale = force_tasks[0].normalizer.rmsd if force_tasks else self.energy_scale
        self.register_buffer('forces_scale', torch.as_tensor(force_scale).detach().clone())
        for scale in (self.energy_scale, self.forces_scale):
            if scale.numel() != 1 or not torch.isfinite(scale).all() or scale.item() <= 0:
                raise ValueError('Invalid pretrained loss normalization scale')
        bb = self.backbone.backbone
        channels = int(bb.sphere_channels)
        self.feature_channels = channels
        self.center_project = nn.Identity() if channels == 128 else nn.Linear(channels, 128)
        self.local_changes = AlignedLocalChanges(128)
        self.center_residual = nn.Linear(128, channels)
        nn.init.zeros_(self.center_residual.weight)
        nn.init.zeros_(self.center_residual.bias)
        self.relations = RoleAwareRelations(128)
        disable_derivative_outputs(self.backbone)
        if not 1 <= train_blocks <= len(bb.blocks):
            raise ValueError('train_blocks outside UMA block range')
        self.backbone.requires_grad_(False)
        for block in bb.blocks[-train_blocks:]:
            block.requires_grad_(True)
        bb.norm.requires_grad_(True)
        self.backbone.output_heads.requires_grad_(True)
        self.to(device)
        self.provenance = dict(backbone_type='uma', checkpoint_sha256=sha256(path),
            upstream='https://github.com/facebookresearch/fairchem', fairchem=version,
            torch=torch.__version__, train_blocks=train_blocks, feature_channels=channels,
            requested_task=task, task_name=self.task_name, energy_task_key=self.energy_task_key,
            task_mapping='OC20-mAds is included in catalytic pretraining; official runtime task is oc20',
            pretrained_weights='EMA', energy_convention=self.energy_convention,
            force_mode='negative_gradient_of_total_energy_including_center_adapter',
            source_sha256=sha256(inspect.getfile(type(bb))),
            adapter_source_sha256={n: sha256(Path(__file__).with_name(n)) for n in
                                   ('uma_model.py', 'backends.py', 'finetune_backbone.py')},
            trainable_parameters=sum(p.numel() for p in self.parameters() if p.requires_grad))

    def forward(self, sample, use_center=True):
        from fairchem.core.datasets.atomic_data import AtomicData, atomicdata_list_to_batch
        # Force validation also needs autograd, even inside the trainer's no_grad.
        track_parameters = torch.is_grad_enabled()
        if torch.is_inference_mode_enabled():
            raise RuntimeError('UMA forces require no_grad, not torch.inference_mode')
        self.backbone.eval()
        atoms = sample['atoms'].copy()
        atoms.calc = None
        # Explicit chemical roles supply adsorbate tags; preserve slab 0/1 tags.
        ads = sample['roles'].detach().cpu().numpy() < 2
        tags = atoms.get_tags()
        if not torch.isin(torch.as_tensor(tags[~ads]), torch.tensor([0, 1])).all():
            raise ValueError('Nonadsorbate tags must be 0 (fixed) or 1 (surface)')
        tags[ads] = 2
        atoms.set_tags(tags)
        if atoms.info.get('charge', 0) != 0 or atoms.info.get('spin', 0) != 0:
            raise ValueError('OC20 task supports charge=0 and spin=0 placeholders only')
        # Never pass DFT labels into the input graph, including Atoms.info fields.
        atoms.info = {'charge': 0, 'spin': 0}
        captured = []

        def adapt(module, args, embedding):
            if embedding.ndim != 3 or embedding.shape[-1] != self.feature_channels:
                raise ValueError('Unexpected UMA spherical embedding')
            node = self.local_changes.structure(self.center_project(embedding[:, 0, :]), sample)
            captured.append(node)
            if not use_center:
                return embedding
            delta = self.center_residual(node['atoms']) * (sample['roles'] < 3)[:, None]
            return torch.cat(((embedding[:, 0, :] + delta)[:, None], embedding[:, 1:]), dim=1)

        # Math SDPA is required for force-loss double backward through attention.
        with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
            data = AtomicData.from_ase(atoms, task_name=self.task_name,
                r_energy=False, r_forces=False, r_stress=False)
            batch = atomicdata_list_to_batch([data]).to(self.device_name)
            batch.pos.requires_grad_(True)
            handle = self.backbone.backbone.norm.register_forward_hook(adapt)
            try:
                output = self.backbone(batch)
            finally:
                handle.remove()
            normalized = output[self.energy_task_key]
            if isinstance(normalized, dict):
                normalized = normalized['energy']
            energy = self.energy_normalizer.denorm(normalized)
            if self.element_references is not None:
                energy = self.element_references.undo_refs(batch, energy)
            energy = energy.reshape(())
            forces = -torch.autograd.grad(energy, batch.pos,
                create_graph=track_parameters, retain_graph=track_parameters)[0]
        node = captured[0]
        if not track_parameters:
            energy, forces = energy.detach(), forces.detach()
            node = {k: v.detach() for k, v in node.items()}
        return dict(energy=energy, forces=forces, node=node)
