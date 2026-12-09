"""Exact frozen out-of-fold inference on all 16 downloaded DFT input geometries."""
import collections
import gc
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('CV_CPU_THREADS','2')
PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'experiments'))
sys.path.insert(0, str(PROJECT / 'src'))
sys.path.insert(0, str(PROJECT / 'experiments'))
sys.path.insert(0, str(PROJECT / 'src'))
import numpy as np
import torch
from ase.io import read as ase_read
from ase.geometry import find_mic
from eq_explainability.core import load_fold, fixed_rng, update_atoms
from eq_explainability.run import state_digest
from cv_training.common import sha,write

ROOT=PROJECT/'results/dft_mechanism_validation_20261009'
BACKUP=ROOT/'remote_backup_20261009'
OUT=ROOT/'analysis'
SOURCE=PROJECT/'results/eq_explainability_20261008/mechanism_hypotheses/revision_20261009/REVISED_FIGURE_SOURCE_DATA.json'


def main():
    OUT.mkdir(exist_ok=True)
    target=OUT/'matched_ml_predictions.json'
    if target.exists():
        raise RuntimeError('Matched inference already exists; preserve it rather than overwrite')
    records=json.loads((ROOT/'manifest.json').read_text(encoding='utf-8'))
    source=json.loads(SOURCE.read_text(encoding='utf-8'))
    pairs={r['surface']:r for r in source['pairs'] if
           (r['surface']=='Ni3Zn_100' and r['index']==2) or
           (r['surface']=='CuPd_110' and r['index']==3)}
    folds=sorted({r['fold'] for r in pairs.values()})
    output=[];provenance=[]
    for fold in folds:
        ds,model,proof=load_fold(fold)
        before=state_digest(model)
        assert not model.training and not any(p.requires_grad for p in model.parameters())
        for record in records:
            surface=record['surface'];state=record['state'];pair=pairs[surface]
            if pair['fold']!=fold:continue
            assert ds.splits[surface]=='test'
            fid=record['source_frame_id']
            assert ds.endpoint_rows[surface,state]['frame_id']==fid
            base=model.dataset_sample(ds,fid)
            a0=base['atoms'];data=ds.arrays(fid)
            job=BACKUP/'jobs'/record['job_id']
            for name,expected in record['input_hashes'].items():
                assert sha(job/name)==expected
            vasp=ase_read(job/'POSCAR',format='vasp')
            order=np.asarray(record['vasp_order_to_source_index'])
            inverse=np.argsort(order)
            assert np.array_equal(np.sort(order),np.arange(len(a0)))
            reconstructed=vasp[inverse]
            precision_dr=find_mic(a0.positions-reconstructed.positions,a0.cell,a0.pbc)[0]
            precision_difference=float(np.linalg.norm(precision_dr,axis=1).max())
            assert precision_difference < 1e-4,('Endpoint identity mismatch',record['job_id'],precision_difference)
            assert np.allclose(a0.cell,reconstructed.cell,rtol=0,atol=1e-5)
            assert collections.Counter(a0.numbers)==collections.Counter(reconstructed.numbers)
            # Preserve atom identities/tags/constraints but use the ACTUAL DFT input
            # coordinates and cell, not the lower-precision dataset copy.
            atoms=a0.copy();atoms.numbers=reconstructed.numbers
            atoms.set_cell(reconstructed.cell);atoms.positions=reconstructed.positions
            assert np.array_equal(atoms.positions,reconstructed.positions)
            changed=np.flatnonzero(atoms.numbers!=a0.numbers)
            mapping={int(k):i for i,k in enumerate(data['atom_ids']) if k>=0}
            expected=sorted(mapping[k] for k in record['exchange_atom_ids'])
            assert changed.tolist()==expected,(record['job_id'],changed.tolist(),expected)
            sample=update_atoms(model,base,atoms)
            dft=json.loads((job/'result.json').read_text())
            assert dft['status']=='CONVERGED' and dft['energy_force_valid']
            f_dft=np.asarray(dft['forces_eV_per_A'])[inverse]
            repetitions=[]
            for repeat in range(3):
                key=f'mechanism:{surface}:{record["route_index"]}:{repeat}{state}'
                with torch.no_grad(),fixed_rng(key):
                    prediction=model(sample)
                force=prediction['forces'].detach().cpu().numpy()
                energy=float(prediction['energy'])
                assert np.isfinite(force).all() and np.isfinite(energy)
                repetitions.append(dict(repeat=repeat,key=key,native_energy_eV=energy,
                                        forces_eV_per_A=force.tolist()))
            # Reference offset is kept fixed to this surface/composition for all cases.
            # It cancels exactly in same-composition endpoint differences and responses.
            ref=ds.refs['records'][fid]
            row=ds.by_id[fid]
            total_dft_original=float(row['energy_eV']) if 'energy_eV' in row else float(ds.arrays(fid)['energy'])
            offset=total_dft_original-float(ref['referenced_energy_eV'])
            output.append(dict(job_id=record['job_id'],surface=surface,state=state,
                case=record['case'],fold=fold,source_frame_id=fid,route_index=record['route_index'],
                test_partition_verified=True,DFT_energy_toten_eV=dft['energy_toten_eV'],
                DFT_forces_eV_per_A=f_dft.tolist(),force_loss_mask=data['force_loss_mask'].tolist(),
                fixed=data['fixed'].tolist(),roles=sample['roles'].cpu().tolist(),
                original_roles=base['roles'].cpu().tolist(),atom_ids=data['atom_ids'].tolist(),
                numbers=atoms.numbers.tolist(),positions=atoms.positions.tolist(),
                cell=atoms.cell.array.tolist(),pbc=atoms.pbc.tolist(),tags=atoms.get_tags().tolist(),
                exchange_atom_ids=record['exchange_atom_ids'],reference_offset_eV=offset,
                original_DFT_energy_eV=total_dft_original,repetitions=repetitions,
                primary_repeat=0,old_ML_target_reusable=record['old_ML_target_reusable'],
                input_hashes=record['input_hashes']))
            output[-1]['dataset_to_DFT_input_max_precision_difference_A']=precision_difference
            print('MATCHED_INFERENCE',record['job_id'],'fold',fold,
                  'native_energy',repetitions[0]['native_energy_eV'],flush=True)
        assert state_digest(model)==before and sha(proof['checkpoint'])==proof['checkpoint_sha256']
        proof.update(parameters_unchanged=True,eval_mode=True,training=False)
        provenance.append(proof)
        del model,ds;gc.collect();torch.cuda.empty_cache()
    assert len(output)==16
    write(target,dict(rows=output,provenance=provenance,
        source_figure_sha256=sha(SOURCE),manifest_sha256=sha(ROOT/'manifest.json'),
        code_sha256=sha(__file__),training=False,primary_repeat=0,
        repetitions='Numerical SO3-frame jitter repeats, not independent trained seeds or physical samples',
        force_mode='Original independent direct equivariant force head, not asserted to be energy gradient'))
    print('MATCHED_INFERENCE_COMPLETE',len(output),flush=True)


if __name__=='__main__':
    main()
