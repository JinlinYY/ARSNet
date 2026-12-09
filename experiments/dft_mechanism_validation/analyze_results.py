# -*- coding: utf-8 -*-
"""Independent DFT audit and paired response analysis; no fitting or training."""
import collections
import hashlib
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np
from ase import Atoms
from ase.io import read
from ase.geometry import find_mic

ROOT=Path(__file__).resolve().parents[2] / 'results/dft_mechanism_validation_20261009'
BACKUP=ROOT/'remote_backup_20261009'
OUT=ROOT/'analysis'
CASES=['original','C_exchange','N_exchange','far_exchange']
SURFACES=['Ni3Zn_100','CuPd_110']
ROUTES={'Ni3Zn_100':('CO_NH2','CONH2'),'CuPd_110':('CHO_NH2','HCONH2')}


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for c in iter(lambda:f.read(4*1024*1024),b''):h.update(c)
    return h.hexdigest()


def save(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')


def masked_mae(a,b,mask):
    return float((np.abs(a-b)*mask).sum()/mask.sum())


def main():
    ml=json.loads((OUT/'matched_ml_predictions.json').read_text(encoding='utf-8'))
    manifest=json.loads((ROOT/'manifest.json').read_text(encoding='utf-8'))
    evidence={};audit=[];rows=[]
    for record in manifest:
        jid=record['job_id'];job=BACKUP/'jobs'/jid
        pred=next(r for r in ml['rows'] if r['job_id']==jid)
        xml=ET.parse(job/'vasprun.xml').getroot()
        calc=xml.findall('calculation');assert len(calc)==1
        out=(job/'OUTCAR').read_text(errors='replace')
        assert 'aborting loop because EDIFF is reached' in out
        assert 'General timing and accounting informations for this job' in out
        parsed=read(job/'vasprun.xml',index=-1)
        energy=float(parsed.get_potential_energy(force_consistent=True))
        fv=parsed.get_forces(apply_constraint=False)
        order=np.asarray(record['vasp_order_to_source_index']);inverse=np.argsort(order)
        f=fv[inverse]
        dft=json.loads((job/'result.json').read_text())
        assert dft['exit_code']==0 and dft['electronic_converged']
        assert abs(energy-dft['energy_toten_eV'])<2e-5
        assert np.allclose(f,np.asarray(pred['DFT_forces_eV_per_A']),rtol=0,atol=1e-7)
        assert np.allclose(parsed.positions[inverse],pred['positions'],rtol=0,atol=2e-7)
        effective={}
        for key in ['GGA','ENCUT','ISPIN','ISMEAR','SIGMA','EDIFF','NELM','NSW','IBRION','LREAL','ISYM','LASPH','LDIPOL','LDAU']:
            values=xml.findall('.//parameters//i[@name="%s"]'%key)
            if not values:values=xml.findall('./incar/i[@name="%s"]'%key)
            effective[key]=values[-1].text.strip() if values else None
        assert effective['ISPIN']=='1' and float(effective['ENCUT'])==350
        assert int(effective['NSW'])==0 and float(effective['EDIFF'])<=1e-6
        potentials=re.findall(r'TITEL\s*=\s*([^\n]+)',(job/'POTCAR').read_text(errors='replace'))
        fixed=np.asarray(pred['fixed'],bool);mask=np.asarray(pred['force_loss_mask'],float)
        assert mask.shape==f.shape and np.array_equal(mask>0,~fixed)
        pos=read(job/'POSCAR',format='vasp')
        fixed_vasp=np.zeros_like(fv,dtype=bool)
        for c in pos.constraints:
            idx=c.get_indices()
            if hasattr(c,'mask'):fixed_vasp[idx]=c.mask
            else:fixed_vasp[idx]=True
        assert np.array_equal(fixed_vasp[inverse],fixed)
        primary=pred['repetitions'][0];fm=np.asarray(primary['forces_eV_per_A'])
        em=primary['native_energy_eV']+pred['reference_offset_eV']
        row=dict(job_id=jid,surface=record['surface'],case=record['case'],state=record['state'],
            fold=pred['fold'],DFT_total_eV=energy,ML_total_display_eV=em,
            ML_native_eV=primary['native_energy_eV'],reference_offset_eV=pred['reference_offset_eV'],
            energy_error_eV=em-energy,absolute_energy_error_eV=abs(em-energy),
            free_force_MAE_eV_A=masked_mae(fm,f,mask),free_components=int(mask.sum()),
            DFT_fmax_free_eV_A=float(np.linalg.norm(f*mask,axis=1).max()),
            ML_fmax_free_eV_A=float(np.linalg.norm(fm*mask,axis=1).max()),
            native_energy_jitter_std_eV=float(np.std([r['native_energy_eV'] for r in pred['repetitions']],ddof=1)),
            max_dataset_geometry_precision_difference_A=pred['dataset_to_DFT_input_max_precision_difference_A'],
            SCF_steps=dft['scf_steps'],DFT_source_id='DFT:'+jid,ML_source_id='ML:'+jid)
        rows.append(row)
        proof=dict(job_id=jid,independent_XML_OUTCAR_audit=True,effective_parameters=effective,
            potcar_titles=potentials,geometry_identity_pass=True,force_mask_identity_pass=True,
            input_hashes=record['input_hashes'],output_hashes={n:sha(job/n) for n in ['vasprun.xml','OUTCAR','result.json']})
        audit.append(proof)
        evidence[row['DFT_source_id']]=dict(type='DFT_STATIC',job_id=jid,energy_eV=energy,hash=sha(job/'vasprun.xml'))
        evidence[row['ML_source_id']]=dict(type='ML_frozen_OOF',job_id=jid,fold=pred['fold'],
            checkpoint_sha256=next(p['checkpoint_sha256'] for p in ml['provenance'] if p['fold']==pred['fold']))
    by={(r['surface'],r['case'],r['state']):r for r in rows}
    raw={(r['surface'],r['case'],r['state']):r for r in ml['rows']}
    differences=[];responses=[];force_responses=[];role_responses=[]
    for surface in SURFACES:
        left,right=ROUTES[surface]
        for case in CASES:
            l=by[surface,case,left];r=by[surface,case,right]
            baseline_l=by[surface,'original',left];baseline_r=by[surface,'original',right]
            assert abs(l['reference_offset_eV']-r['reference_offset_eV'])<1e-8
            proofs=[next(a for a in audit if a['job_id']==by[surface,c,s]['job_id']) for c in CASES for s in ROUTES[surface]]
            assert all(p['effective_parameters']==proofs[0]['effective_parameters'] for p in proofs)
            # POTCAR may repeat H blocks; compare element-specific blocks rather than file hashes.
            def signatures(p):
                text=(BACKUP/'jobs'/p['job_id']/'POTCAR').read_bytes()
                groups=text.split(b'End of Dataset')
                sig={}
                for g in groups:
                    title=re.search(rb'TITEL\s*=\s*([^\r\n]+)',g)
                    if title:
                        key=title.group(1).decode().strip();h=hashlib.sha256(g.strip()).hexdigest()
                        assert key not in sig or sig[key]==h
                        sig[key]=h
                return sig
            assert all(signatures(p)==signatures(proofs[0]) for p in proofs)
            d=dict(surface=surface,case=case,coads_state=left,bonded_state=right,
                   DFT_delta_eV=r['DFT_total_eV']-l['DFT_total_eV'],
                   ML_delta_eV=r['ML_native_eV']-l['ML_native_eV'],
                   DFT_coads_shift_eV=l['DFT_total_eV']-baseline_l['DFT_total_eV'],
                   DFT_bonded_shift_eV=r['DFT_total_eV']-baseline_r['DFT_total_eV'],
                   ML_coads_shift_eV=l['ML_native_eV']-baseline_l['ML_native_eV'],
                   ML_bonded_shift_eV=r['ML_native_eV']-baseline_r['ML_native_eV'],
                   source_ids=[l['DFT_source_id'],r['DFT_source_id'],l['ML_source_id'],r['ML_source_id']])
            assert collections.Counter(raw[surface,case,left]['numbers'])==collections.Counter(raw[surface,case,right]['numbers'])
            d['absolute_delta_error_eV']=abs(d['ML_delta_eV']-d['DFT_delta_eV'])
            differences.append(d)
            if case=='original':continue
            original=next(t for t in differences if t['surface']==surface and t['case']=='original')
            v=dict(d,DFT_response_eV=d['DFT_delta_eV']-original['DFT_delta_eV'],
                   ML_response_eV=d['ML_delta_eV']-original['ML_delta_eV'])
            v['response_error_eV']=v['ML_response_eV']-v['DFT_response_eV']
            v['absolute_response_error_eV']=abs(v['response_error_eV'])
            v['sign_agreement']=bool(np.sign(v['DFT_response_eV'])==np.sign(v['ML_response_eV']))
            v['source_ids']+=original['source_ids']
            assert abs(v['DFT_response_eV']-(d['DFT_bonded_shift_eV']-d['DFT_coads_shift_eV']))<1e-8
            responses.append(v)
            for state in ROUTES[surface]:
                swap=raw[surface,case,state];orig=raw[surface,'original',state]
                mask=np.asarray(swap['force_loss_mask']);fixed=np.asarray(swap['fixed'])
                fd=np.asarray(swap['DFT_forces_eV_per_A'])-np.asarray(orig['DFT_forces_eV_per_A'])
                fp=np.asarray(swap['repetitions'][0]['forces_eV_per_A'])-np.asarray(orig['repetitions'][0]['forces_eV_per_A'])
                force_responses.append(dict(surface=surface,case=case,state=state,
                    response_component_MAE_eV_A=masked_mae(fp,fd,mask),
                    DFT_response_rms_eV_A=float(np.sqrt(((fd*mask)**2).sum()/mask.sum())),
                    ML_response_rms_eV_A=float(np.sqrt(((fp*mask)**2).sum()/mask.sum()))))
                roles=np.asarray(orig['roles']);ids=np.asarray(orig['atom_ids'])
                for role,label in [(0,'C/O fragment'),(1,'N fragment'),(2,'near metal'),(3,'far metal')]:
                    m=mask*(roles==role)[:,None]
                    if not m.sum():continue
                    role_responses.append(dict(surface=surface,case=case,state=state,role=label,
                        free_components=int(m.sum()),
                        DFT_response_rms_eV_A=float(np.sqrt(((fd*m)**2).sum()/m.sum())),
                        ML_response_rms_eV_A=float(np.sqrt(((fp*m)**2).sum()/m.sum())),
                        response_component_MAE_eV_A=masked_mae(fp,fd,m)))
    metrics=dict(n_DFT_configurations=16,n_matched_perturbations=6,n_surface_route_systems=2,
        response_MAE_eV=float(np.mean([r['absolute_response_error_eV'] for r in responses])),
        endpoint_difference_MAE_eV=float(np.mean([r['absolute_delta_error_eV'] for r in differences])),
        direction_matches=sum(r['sign_agreement'] for r in responses),
        energy_MAE_all_16_eV=float(np.mean([r['absolute_energy_error_eV'] for r in rows])),
        force_MAE_all_16_eV_A=float(sum(r['free_force_MAE_eV_A']*r['free_components'] for r in rows)/sum(r['free_components'] for r in rows)))
    metrics['local_direction_matches']=sum(r['sign_agreement'] for r in responses if r['case']!='far_exchange')
    metrics['local_direction_total']=4
    for surface in SURFACES:
        r={v['case']:v for v in responses if v['surface']==surface}
        metrics[surface]=dict(carbon_over_nitrogen_response_ratio=abs(r['C_exchange']['DFT_response_eV']/r['N_exchange']['DFT_response_eV']),
            carbon_over_far_response_ratio=abs(r['C_exchange']['DFT_response_eV']/r['far_exchange']['DFT_response_eV']),
            DFT_far_common_mode_eV=(r['far_exchange']['DFT_coads_shift_eV']+r['far_exchange']['DFT_bonded_shift_eV'])/2)
    # The tiny far response is not a precision-converged zero: k-mesh/cutoff/spin scans have not been performed.
    evidence_graph={'nodes':evidence,'derived_nodes':{},'layer_counts':{'DFT_STATIC':16,'ML_frozen_OOF':16,'derived_endpoint_differences':8,'derived_double_differences':6},
        'hypotheses':{'carbon_site_dominance':'supported only for these two fixed-geometry paired interventions',
                      'relaxed_activity_or_barrier_change':'unavailable; no new OPT/NEB'},
        'old_eight_state_registry_modified':False}
    for i,r in enumerate(differences+responses):
        evidence_graph['derived_nodes'][f'derived:{i}']={'surface':r['surface'],'case':r['case'],'source_ids':r['source_ids']}
    save('DFT_AUDIT.json',dict(rows=audit,all_16_pass=True,
        same_per_element_potentials_and_effective_settings_within_system=True,
        precision_convergence_tests=False,spin_polarization_tests=False))
    save('SOURCE_DATA.json',dict(configurations=rows,endpoint_differences=differences,responses=responses,
        force_responses=force_responses,role_force_responses=role_responses,metrics=metrics,
        protocols={'DFT':'RPBE/350eV/ISPIN1/EDIFF1e-6 fixed geometry TOTEN',
                   'ML':'matched actual POSCAR coordinates, source atom order, frozen held-out fold, primary SO3 repeat 0',
                   'not_independent':'Three SO3-frame repeats are numerical checks, not independent trained seeds; all interventions share their original endpoints',
                   'convergence_limit':'No claim that <3meV far effects are numerically resolved without k-mesh/cutoff checks'},
        inference_hash=sha(OUT/'matched_ml_predictions.json'),code_hash=sha(__file__)))
    save('EVIDENCE_GRAPH.json',evidence_graph)
    print(json.dumps({'metrics':metrics,'responses':responses,'configurations':rows},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
