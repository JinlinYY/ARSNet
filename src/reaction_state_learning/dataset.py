"""Manifest-backed ASE structures and explicitly surface-grouped endpoint bundles."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms, FixCartesian
from .io import read_json, sha256


class StateDataset:
    def __init__(self, root):
        self.root = Path(root)
        self.summary = read_json(self.root / 'summary.json')
        audit = read_json(self.root / 'AUDIT.json')
        if not audit['passed'] or audit['dataset_hash'] != self.summary['dataset_hash']:
            raise ValueError('Dataset must pass extraction audit before modeling')
        for name, expected in audit.get('artifact_hashes',{}).items():
            if sha256(self.root/name) != expected:
                raise ValueError('Audited dataset artifact changed: '+name)
        self.audit_hash = audit.get('audit_hash')
        self.array_hashes = audit.get('array_hashes',{})
        self._verified_arrays = set()
        self.rows = read_json(self.root / 'frames.json')
        self.by_id = {r['frame_id']: r for r in self.rows}
        self.endpoints = read_json(self.root / 'endpoints.json')
        self.relations = read_json(self.root / 'relations.json')
        self.splits = read_json(self.root / 'splits.json')['assignments']

    @lru_cache(maxsize=4)
    def _shard(self, name):
        if name not in self._verified_arrays and name in self.array_hashes:
            if sha256(self.root/name) != self.array_hashes[name]:
                raise ValueError('Audited array changed: '+name)
            self._verified_arrays.add(name)
        with np.load(self.root / name) as source:
            return {k: source[k] for k in source.files}

    def arrays(self, record_id):
        r = self.by_id[record_id]
        a = self._shard(r['array_file'])
        return {k: v[r['array_index']].copy() for k,v in a.items()}

    def atoms(self, record_id):
        x = self.arrays(record_id)
        a = Atoms(numbers=x['numbers'], positions=x['positions'], cell=x['cell'], pbc=x['pbc'])
        a.set_tags(x['tags'])
        constraints = [FixAtoms(indices=np.where(x['fixed'].all(axis=1))[0])]
        for i in np.where(x['fixed'].any(axis=1) & ~x['fixed'].all(axis=1))[0]:
            constraints.append(FixCartesian(int(i), mask=x['fixed'][i]))
        a.set_constraint(constraints)
        return a

    def endpoint_ids(self, surface=None, valid_only=True):
        return [e['frame_id'] for e in self.endpoints if e['frame_id'] and
                (surface is None or e['surface'] == surface) and (e['valid'] or not valid_only)]

    def selection(self, mode='endpoints', limit=None):
        if mode == 'endpoints':
            ids = self.endpoint_ids(valid_only=False)
        elif mode == 'train-frames':
            # Round-robin systems, then evenly cover each trajectory; no energy selection.
            grouped = {}
            for r in self.rows:
                if r['split'] == 'train' and r['scf_valid'] and not r['duplicate_of']:
                    grouped.setdefault((r['surface'], r['state']), []).append(r['frame_id'])
            ids, depth = [], max(map(len, grouped.values()), default=0)
            for j in range(depth):
                for key in sorted(grouped):
                    g = grouped[key]
                    if j < len(g):
                        # Alternating trajectory beginning/end avoids only earliest frames.
                        index = j//2 if j % 2 == 0 else len(g)-1-j//2
                        ids.append(g[index])
        elif mode == 'all':
            ids = [r['frame_id'] for r in self.rows if r['scf_valid'] and not r['duplicate_of']]
        else:
            raise ValueError(mode)
        return ids if limit is None else ids[:limit]
