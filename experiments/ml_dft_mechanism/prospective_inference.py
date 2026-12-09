"""Lock frozen OOF model responses on the exact 19 prepared DFT inputs."""
import collections
import datetime as dt
import gc
import os
from pathlib import Path
import sys
os.environ.setdefault('CV_CPU_THREADS','2')
PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'experiments'))
sys.path.insert(0, str(PROJECT / 'src'))
import numpy as np
import torch
from ase.io import read as ase_read
from ase.geometry import find_mic
from eq_explainability.core import load_fold, fixed_rng, update_atoms
from eq_explainability.run import state_digest
from cv_training.common import read,write,sha

OUT=PROJECT/'results/ml_dft_hypothesis_tests_20261009'
BATCH=OUT/'dft_batch_01'

def main():
    target=BATCH/'FROZEN_ML_PREDICTIONS.json'
    assert not target.exists(),'Preserve previously locked predictions'
    manifest=read(BATCH/'manifest.json');assert len(manifest)==19
    assert all(not r['human_approved'] and r['status']=='PREPARED_NOT_SUBMITTED' for r in manifest)
    plan=read(OUT/'CONTACT_MANIFEST.json')
    folds={r['surface']:r['fold'] for r in plan}
    old=read(PROJECT/'results/ml_dft_mechanism_20261009/SCAN_MANIFEST.json')
    source={r['surface']:r for r in old if r['authoritative_endpoint'] and r['state'] in ['CO_NH2','CHO_NH2']}
    output=[];proofs=[]
    for fold in sorted({folds[r['surface']] for r in manifest}):
        ds,model,proof=load_fold(fold);before=state_digest(model)
        assert not model.training and not any(p.requires_grad for p in model.parameters())
        for r in manifest:
            if folds[r['surface']]!=fold:continue
            assert ds.splits[r['surface']]=='test'
            fid=r['source_frame_id'];base=model.dataset_sample(ds,fid);a0=base['atoms'];x=ds.arrays(fid)
            job=Path(r['directory'])
            assert all(sha(job/name)==v for name,v in r['input_hashes'].items())
            ordered=ase_read(job/'POSCAR',format='vasp');order=np.asarray(r['vasp_order_to_source_index'])
            assert np.array_equal(np.sort(order),np.arange(len(a0)))
            restored=ordered[np.argsort(order)]
            assert collections.Counter(restored.numbers)==collections.Counter(a0.numbers)
            atoms=a0.copy();atoms.numbers=restored.numbers;atoms.positions=restored.positions;atoms.set_cell(restored.cell)
            mask=x['fixed'].any(axis=1)
            assert np.max(np.linalg.norm(find_mic(atoms.positions[mask]-a0.positions[mask],a0.cell,a0.pbc)[0],axis=1))<1e-4
            changed=np.flatnonzero(atoms.numbers!=a0.numbers)
            imap={int(v):i for i,v in enumerate(x['atom_ids'])}
            assert changed.tolist()==sorted(imap[v] for v in r.get('exchange_atom_ids',[]))
            sample=update_atoms(model,base,atoms)
            with torch.no_grad(),fixed_rng('prospective:'+r['surface']+':'+r['state']):pred=model(sample)
            energy=float(pred['energy']);force=pred['forces'].cpu().numpy()
            assert np.isfinite(energy) and np.isfinite(force).all()
            output.append(dict(job_id=r['job_id'],surface=r['surface'],state=r['state'],case=r['case'],
                source_frame_id=fid,fold=fold,native_energy_eV=energy,
                forces_eV_A=force.tolist(),max_free_force_eV_A=float(np.linalg.norm(force*x['force_loss_mask'],axis=1).max()),
                test_partition_verified=True,input_hashes=r['input_hashes']))
            print('LOCKED_ML',r['job_id'],energy,flush=True)
        assert before==state_digest(model) and sha(proof['checkpoint'])==proof['checkpoint_sha256']
        proof.update(parameters_unchanged=True,training=False,eval_mode=True);proofs.append(proof)
        del ds,model;gc.collect();torch.cuda.empty_cache()
    assert len(output)==19
    by={(r['surface'],r['state'],r['case']):r['native_energy_eV'] for r in output}
    contrasts=[]
    for surface,coads,bonded in [('CoGa3_101','CO_NH2','CONH2'),('AlNi3_110','CHO_NH2','HCONH2')]:
        # Both local sites start with the majority element; the shared donor is the
        # other element. Audit stable identities before orienting the canonical S.
        row=source[surface];ds_atoms=None
        scores={};responses={}
        for state in [coads,bonded]:
            ec=by[surface,state,'C_exchange'];en=by[surface,state,'N_exchange'];eo=by[surface,state,'original']
            # Inspect prepared source-order species; S=E(B_C,A_N)-E(A_C,B_N).
            mr=next(r for r in manifest if r['surface']==surface and r['state']==state and r['case']=='C_exchange')
            aa=ase_read(Path(mr['directory'])/'POSCAR',format='vasp')[np.argsort(mr['vasp_order_to_source_index'])]
            amap={int(v):i for i,v in enumerate(mr['vasp_order_to_atom_id'])}
            # atom-ID mapping above is VASP order; use an explicit source-order map.
            source_ids=np.asarray(mr['vasp_order_to_atom_id'])[np.argsort(mr['vasp_order_to_source_index'])]
            ids={int(v):i for i,v in enumerate(source_ids)}
            at_c=int(aa.numbers[ids[row['C_site_id']]])
            assert at_c in [row['A'],row['B']]
            scores[state]=(ec-en) if at_c==row['B'] else (en-ec)
            responses[state]=dict(C_exchange_eV=ec-eo,N_exchange_eV=en-eo)
        s=scores[coads];t=abs(s)-np.sign(s)*scores[bonded]
        contrasts.append(dict(hypotheses=['H1','H2'],surface=surface,route=coads,
            allocation_scores_eV=scores,exchange_responses_eV=responses,tradeoff_eV=float(t)))
    for surface,state in [('Ni3Zn_100','CO_NH2'),('AlNi3_110','CHO_NH2')]:
        lift=by[surface,state,'h030_lift'];yp=by[surface,state,'h030_yaw_plus'];ym=by[surface,state,'h030_yaw_minus']
        contrasts.append(dict(hypotheses=['H3'],surface=surface,state=state,
            penalty_eV=lift-.5*(yp+ym),lift_response_eV=lift-by[surface,state,'original'],
            control_response_eV=.5*(yp+ym)-by[surface,state,'original']))
    write(target,dict(created_at=dt.datetime.now(dt.timezone.utc).isoformat(),
        status='LOCKED_BEFORE_DFT_SUBMISSION',rows=output,contrasts=contrasts,provenance=proofs,
        manifest_sha256=sha(BATCH/'manifest.json'),code_sha256=sha(__file__),new_training=False,
        native_reference_note='Same-composition differences cancel fixed reference offsets; do not report native output as raw TOTEN',
        force_note='Independent equivariant force head, not asserted to equal energy gradient',DFT_results_consulted=False))
    print('COMPLETE',len(output),contrasts,flush=True)

if __name__=='__main__':main()
