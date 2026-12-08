"""Audited OPT dataset bridge to the differentiable EquiformerV2 trainer.

Excluded failed segments and historical checkpoints are never used. Raw TOTEN/forces stay unchanged;
training targets subtract fixed clean-OPT and CHON reservoir constants.
"""
from functools import lru_cache
from pathlib import Path
import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms, FixCartesian
from . import RELATIONS
from .io import read_json, write_json, sha256, digest

MU = {1: -3.477, 6: -7.282, 7: -8.083, 8: -7.204}


class FinalDataset:
    def __init__(self, root):
        self.root = Path(root)
        checks = read_json(self.root / 'CHECKSUMS.json')
        for name, expected in checks.items():
            if sha256(self.root / name) != expected:
                raise ValueError('Final dataset checksum mismatch: ' + name)
        self.summary = read_json(self.root / 'summary.json')
        if not self.summary['final_converged_segment_only']:
            assert self.summary['segment_policy']=='normal complete OPT segments excluding fatal errors and hard stops'
            assert 'authoritative_endpoints.json' in checks
        self.summary.update(dataset_hash=digest(checks),
                            split_hash=checks['splits.json'])
        self.audit_hash = digest(dict(checks=checks, bridge=sha256(__file__)))
        self.rows = read_json(self.root / 'frames.json')
        self.by_id = {r['frame_id']: r for r in self.rows}
        self.splits = read_json(self.root / 'splits.json')['assignments']
        self.endpoint_rows = {}
        if (self.root/'authoritative_endpoints.json').exists():
            for e in read_json(self.root/'authoritative_endpoints.json')['endpoints']:
                r=self.by_id[e['frame_id']]
                assert r['trajectory_geometrically_converged'] and r['electronic_converged']
                assert (r['surface'],r['state'])==(e['surface'],e['state'])
                self.endpoint_rows[r['surface'],r['state']]=r
            assert len(self.endpoint_rows)==152
        else:
            for r in self.rows:
                key = (r['surface'], r['state'])
                if key not in self.endpoint_rows or r['ionic_frame'] > self.endpoint_rows[key]['ionic_frame']:
                    self.endpoint_rows[key] = r
        self.endpoints = [dict(frame_id=r['frame_id'], split=r['split'],
                               surface=r['surface'], state=r['state'], valid=True)
                          for r in self.endpoint_rows.values()]
        # Validation monitors ALL validation frames, not only favorable endpoints.
        self.endpoints = [e for e in self.endpoints if e['split'] != 'val'] + [
            dict(frame_id=r['frame_id'], split='val', surface=r['surface'],
                 state=r['state'], valid=True) for r in self.rows if r['split']=='val']
        self.clean_numbers = {}
        for (surface, state), r in self.endpoint_rows.items():
            if state == 'clean':
                self.clean_numbers[surface] = self.arrays_basic(r['frame_id'])['numbers']
        for r in self.rows:
            x = self.arrays_basic(r['frame_id'])
            metal = x['tags'] != 2
            # Identical mother-slab indexing is the generation protocol, checked
            # here by ordered species and cell; H identities remain masked.
            r['mapping_valid'] = np.array_equal(x['numbers'][metal], self.clean_numbers[r['surface']])
            if not r['mapping_valid']:
                raise ValueError('Slab indexing mismatch: ' + r['frame_id'])
        self.relations = []

    @lru_cache(maxsize=4)
    def _shard(self, name):
        with np.load(self.root / name, allow_pickle=False) as f:
            return {k: f[k] for k in f.files}

    def arrays_basic(self, frame_id):
        r = self.by_id[frame_id]
        shard = self._shard(r['array_file'])
        return {k: (v.copy() if k in ('tags','fixed','force_loss_mask') else v[r['array_index']].copy())
                for k, v in shard.items()}

    def arrays(self, frame_id):
        x = self.arrays_basic(frame_id)
        z, tags = x['numbers'], x['tags']
        ads = tags == 2
        roles = np.full(len(z), 3, dtype=np.int64)
        roles[ads & np.isin(z, [6,8])] = 0
        roles[ads & (z == 7)] = 1
        ids = np.full(len(z), -1, dtype=np.int64)
        ids[~ads] = np.arange((~ads).sum())
        for element, identity in ((6,10000),(8,10001),(7,10002)):
            idx = np.flatnonzero(ads & (z==element))
            if len(idx)>1:
                raise ValueError('Ambiguous adsorbate heavy atom mapping')
            ids[idx] = identity
        atoms = Atoms(numbers=z, positions=x['positions'], cell=x['cell'], pbc=x['pbc'])
        heavy = np.flatnonzero(ads & (z != 1))
        distances = atoms.get_all_distances(mic=True)
        for i in np.flatnonzero(ads & (z==1)):
            roles[i] = roles[heavy[np.argmin(distances[i,heavy])]]
        x.update(roles=roles, atom_ids=ids)
        return x

    def atoms(self, frame_id):
        x = self.arrays_basic(frame_id)
        a = Atoms(numbers=x['numbers'], positions=x['positions'], cell=x['cell'], pbc=x['pbc'])
        a.set_tags(x['tags'])
        constraints = [FixAtoms(indices=np.flatnonzero(x['fixed'].all(-1)))]
        for i in np.flatnonzero(x['fixed'].any(-1) & ~x['fixed'].all(-1)):
            constraints.append(FixCartesian(int(i), mask=x['fixed'][i]))
        a.set_constraint(constraints)
        return a

    def selection(self, mode):
        assert mode == 'train-frames'
        return [r['frame_id'] for r in self.rows if r['split']=='train']

    def references(self):
        records = {}
        for r in self.rows:
            x = self.arrays_basic(r['frame_id'])
            ads_z = x['numbers'][x['tags']==2]
            clean = self.endpoint_rows[r['surface'], 'clean']
            reservoir = sum(MU[int(z)] for z in ads_z)
            records[r['frame_id']] = dict(energy_valid=True, force_valid=True,
                referenced_energy_eV=r['energy_eV']-clean['energy_eV']-reservoir,
                clean_OPT_frame_id=clean['frame_id'], reference_constant_eV=clean['energy_eV']+reservoir)
        relations = []
        for surface, split in self.splits.items():
            for index, (name, coeffs) in enumerate(RELATIONS):
                rows = {s: self.endpoint_rows[surface,s] for s in coeffs}
                valid = all(not r['endpoint_geometry_flags'] for r in rows.values())
                counts = np.zeros(119)
                for state, coef in coeffs.items():
                    x = self.arrays_basic(rows[state]['frame_id'])
                    counts += coef*np.bincount(x['numbers'], minlength=119)
                    clean_cell = self.arrays_basic(self.endpoint_rows[surface,'clean']['frame_id'])['cell']
                    if not np.allclose(x['cell'], clean_cell, atol=1e-6):
                        raise ValueError('Cross-state cell mismatch')
                if counts.any():
                    raise ValueError('Nonconserved relation stoichiometry')
                relations.append(dict(surface=surface, split=split, valid=valid,
                    relation_index=index, name=name,
                    endpoint_ids={s:r['frame_id'] for s,r in rows.items()},
                    delta_eV=sum(c*rows[s]['energy_eV'] for s,c in coeffs.items())))
        ref = dict(dataset_hash=self.summary['dataset_hash'], split_hash=self.summary['split_hash'],
                   audit_hash=self.audit_hash, records=records, relations=relations,
                   energy_convention='TOTEN - final clean OPT TOTEN - CHON reservoir constants',
                   limitations='Not exact OC20 reproduction: TOTEN convention and local clean OPT references; no gas DFT validation. H mapping masked; slab indexing inherited from mother-copy protocol.')
        ref['reference_hash'] = digest(ref)
        return ref


if __name__ == '__main__':
    from . import finetune
    import torch
    args = finetune.parser().parse_args()
    ds = FinalDataset(args.dataset)
    ref_path = Path(args.references)
    if not ref_path.exists():
        write_json(ref_path, ds.references())
    finetune.StateDataset = FinalDataset
    original_evaluate = finetune.evaluate
    @torch.no_grad()
    def evaluate_with_relations(model, dataset, references, ids):
        metrics = original_evaluate(model, dataset, references, ids)
        splits = {dataset.by_id[f]['split'] for f in ids}
        errors, auxiliary_errors = [], []
        for row in references['relations']:
            if not row['valid'] or row['split'] not in splits:
                continue
            samples = {s:model.dataset_sample(dataset,f) for s,f in row['endpoint_ids'].items()}
            predictions = {s:model(sample) for s,sample in samples.items()}
            prediction = model.relation(samples, predictions, row['relation_index'])
            errors.append(abs(float(prediction['reported'])-row['delta_eV']))
            auxiliary_errors.append(abs(float(prediction['auxiliary'])-row['delta_eV']))
        metrics.update(relation_count=len(errors),
            reported_relation_MAE_eV=float(np.mean(errors)) if errors else None,
            auxiliary_relation_MAE_eV=float(np.mean(auxiliary_errors)) if errors else None)
        return metrics
    finetune.evaluate = evaluate_with_relations
    finetune.train(args)
    # Correct the inherited historical run's single-surface explanatory note.
    status = Path(args.output)/'TRAINING_STATUS.json'
    report = read_json(status)
    report['note'] = 'Audited OPT frames; complete validation split across three surfaces; authoritative final endpoints for relation supervision. Test not used. Referenced TOTEN rather than raw total-energy output.'
    write_json(status, report)
