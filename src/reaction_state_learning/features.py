"""Geometry and cached upstream features; labels remain outside model inputs."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from ase.data import covalent_radii
from .dataset import StateDataset
from .io import read_json, digest


def geometric_features(atoms, roles, cutoff=3.0):
    distances = atoms.get_all_distances(mic=True)
    roles = roles.copy()
    metal = roles == 3
    ads = roles < 2
    if ads.any():
        roles[metal & (distances[:, ads].min(axis=1) <= cutoff)] = 2
    else:
        normal = np.cross(atoms.cell[0], atoms.cell[1])
        normal /= np.linalg.norm(normal)
        height = atoms.positions @ normal
        roles[metal & (height >= height.max()-2.0)] = 2
    # Distance minima, coordination and availability, all rotation/translation invariant.
    dd = distances.copy()
    np.fill_diagonal(dd, np.inf)
    radii = covalent_radii[atoms.numbers]
    coordination = 1 / (1 + np.exp(np.clip(8*(dd - 1.2*(radii[:, None]+radii[None])), -60, 60)))
    categories = [atoms.numbers == z for z in (1, 6, 7, 8)] + [roles >= 2]
    minima, counts, masks = [], [], []
    for category in categories:
        if category.any():
            minimum = dd[:, category].min(axis=1)
            present = np.isfinite(minimum)
            minima.append(np.where(present, np.minimum(minimum, 12)/5, 0))
            counts.append(coordination[:, category].sum(axis=1)/6)
            masks.append(present.astype(float))
        else:
            minima.append(np.zeros(len(atoms)))
            counts.append(np.zeros(len(atoms)))
            masks.append(np.zeros(len(atoms)))
    return roles, distances, np.stack(minima+counts+masks, axis=1)


class FeatureStore:
    def __init__(self, dataset, cache, device='cpu'):
        self.dataset = StateDataset(dataset)
        self.cache, self.device = Path(cache), device
        self.index = read_json(self.cache / 'index.json')
        if self.index['dataset_hash'] != self.dataset.summary['dataset_hash']:
            raise ValueError('Cache/dataset hash mismatch')

    @lru_cache(maxsize=128)
    def sample(self, record_id):
        if record_id not in self.index['records']:
            raise ValueError('Missing real Equiformer features for ' + record_id)
        row = self.dataset.by_id[record_id]
        arrays = self.dataset.arrays(record_id)
        atoms = self.dataset.atoms(record_id)
        cached = torch.load(self.cache / self.index['records'][record_id], map_location='cpu', weights_only=False)
        if cached['encoder_signature'] != self.index['encoder_signature']:
            raise ValueError('Cache encoder mismatch')
        expected = digest(dict(Z=atoms.numbers.tolist(),R=atoms.positions.tolist(),cell=atoms.cell.array.tolist(),
            pbc=atoms.pbc.tolist(),tags=atoms.get_tags().tolist(),constraints=[c.todict() for c in atoms.constraints],
            encoder=self.index['encoder_signature']))
        if cached['cache_key'] != expected or cached['features'].shape != (len(atoms),self.index['hidden_dim']):
            raise ValueError('Feature cache structure/order mismatch')
        roles, distances, geometry = geometric_features(atoms, arrays['roles'])
        def tensor(x, dtype):
            return torch.as_tensor(x, dtype=dtype, device=self.device)
        return dict(features=cached['features'].to(self.device), numbers=tensor(atoms.numbers, torch.long),
                    atom_ids=tensor(arrays['atom_ids'], torch.long), roles=tensor(roles, torch.long),
                    distances=tensor(distances, torch.float32), geometry=tensor(geometry, torch.float32),
                    surface=row['surface'], state=row['state'], mapping_valid=row['mapping_valid'])

    def bundle(self, surface):
        return {e['state']: self.sample(e['frame_id']) for e in self.dataset.endpoints
                if e['surface'] == surface and e['valid']}

    def relation_targets(self, surface):
        rows = sorted([r for r in self.dataset.relations if r['surface'] == surface], key=lambda r:r['relation_index'])
        targets = torch.tensor([r['delta_eV'] if r['valid'] else float('nan') for r in rows], device=self.device)
        mask = torch.tensor([r['valid'] for r in rows], dtype=torch.bool, device=self.device)
        return targets, mask
