# -*- coding: utf-8 -*-
"""All outcomes retained; trajectory-aware summaries and source-linked evidence."""
from collections import defaultdict,Counter
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2] / 'results/ml_dft_mechanism_20261009'
DFT=ROOT.parent/'dft_mechanism_validation_20261009'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def med(values):return float(np.median(values)) if len(values) else None

def main():
    ml=read(ROOT/'ML_SCAN_RESULTS.json');ext=read(ROOT/'ML_ENDPOINT_EXTENSION.json');protocol=read(ROOT/'PROTOCOL.json')
    dd=read(DFT/'analysis/SOURCE_DATA.json');matched=read(DFT/'analysis/matched_ml_predictions.json')
    assert len(ml['rows'])==protocol['accepted_frames']
    assert not ml['training'] and all(p['parameters_unchanged'] for p in ml['provenance'])
    assert all(r['test_partition_verified'] for r in ml['rows'])
    groups=defaultdict(list)
    for r in ml['rows']:groups[r['surface'],r['state'],r['calculation_id']].append(r)
    segments=[]
    for (surface,state,cid),rr in sorted(groups.items()):
        control=[r for r in rr if r['remote_score_eV'] is not None]
        segments.append(dict(surface=surface,state=state,calculation_id=cid,frames=len(rr),
            A=rr[0]['A_symbol'],B=rr[0]['B_symbol'],score_median_eV=med([r['score_eV'] for r in rr]),
            absolute_local_score_median_eV=med([abs(r['score_eV']) for r in control]),
            absolute_remote_score_median_eV=med([abs(r['remote_score_eV']) for r in control]),
            force_q50_eV_A=med([r['predicted_swap_fmax_eV_A'] for r in rr]),
            low_force_score_median_eV=med([r['score_eV'] for r in rr if r['original_DFT_fmax_eV_A']<=.1]),
            low_force_frames=sum(r['original_DFT_fmax_eV_A']<=.1 for r in rr)))
    groups2=defaultdict(list)
    for r in segments:groups2[r['surface'],r['state']].append(r)
    summaries=[]
    for (surface,state),rr in sorted(groups2.items()):
        score=med([r['score_median_eV'] for r in rr]);low=[r['low_force_score_median_eV'] for r in rr if r['low_force_score_median_eV'] is not None]
        summaries.append(dict(surface=surface,state=state,A=rr[0]['A'],B=rr[0]['B'],score_eV=score,
            frames=sum(r['frames'] for r in rr),segments=len(rr),preferred_C=rr[0]['A'] if score>0 else rr[0]['B'],
            preferred_N=rr[0]['B'] if score>0 else rr[0]['A'],low_force_score_eV=med(low),
            low_force_frames=sum(r['low_force_frames'] for r in rr),
            segment_positive_fraction=sum(r['score_median_eV']>0 for r in rr)/len(rr)))
    byfid={r['frame_id']:r for r in ml['rows']};endpoints=[]
    for r in ext['rows']:
        c=byfid[r['coads_frame_id']];sc=c['score_eV'];sb=r['bonded_score_eV']
        endpoints.append(dict(r,coads_score_eV=sc,coads_preferred_C=c['A_symbol'] if sc>0 else c['B_symbol'],
            coads_preferred_N=c['B_symbol'] if sc>0 else c['A_symbol'],
            oriented_coads_advantage_eV=abs(sc),oriented_bonded_advantage_eV=float(np.sign(sc)*sb),
            coads_stabilization_tradeoff_eV=float(abs(sc)-np.sign(sc)*sb),
            allocation_sign_preserved=bool(sc*sb>0)))
    # The exact DFT configurations are separate from any extended-scan donor choices.
    db={(r['surface'],r['case'],r['state']):r for r in dd['configurations']};alloc=[];trade=[]
    for surface,states in [('Ni3Zn_100',['CO_NH2','CONH2']),('CuPd_110',['CHO_NH2','HCONH2'])]:
        ds=[]
        for state in states:
            X=db[surface,'C_exchange',state];Y=db[surface,'N_exchange',state]
            score=X['DFT_total_eV']-Y['DFT_total_eV'];pred=X['ML_native_eV']-Y['ML_native_eV']
            row=dict(surface=surface,state=state,stage='coads' if state==states[0] else 'bonded',
                DFT_score_eV=score,ML_score_eV=pred,absolute_error_eV=abs(score-pred),
                source_ids=[X['DFT_source_id'],Y['DFT_source_id'],X['ML_source_id'],Y['ML_source_id']])
            ds.append(row);alloc.append(row)
        sign=float(np.sign(ds[0]['DFT_score_eV']))
        trade.append(dict(surface=surface,DFT_coads_advantage_eV=abs(ds[0]['DFT_score_eV']),
            DFT_bonded_advantage_eV=sign*ds[1]['DFT_score_eV'],
            DFT_tradeoff_eV=sign*(ds[0]['DFT_score_eV']-ds[1]['DFT_score_eV']),
            ML_coads_advantage_eV=sign*ds[0]['ML_score_eV'],ML_bonded_advantage_eV=sign*ds[1]['ML_score_eV'],
            ML_tradeoff_eV=sign*(ds[0]['ML_score_eV']-ds[1]['ML_score_eV']),
            source_ids=ds[0]['source_ids']+ds[1]['source_ids']))
    attrs=[r for r in ml['attributions'] if r['completeness_pass']]
    fidelity=[]
    for r in attrs:
        scale=abs(r['score_eV']-r['baseline_score_eV'])
        if scale<.05:continue
        for frac in [0,.1,.25,.5,.75,1]:
            rr=[x for x in r['fidelity'] if x['fraction']==frac]
            for group in ['high','low','random']:
                vals=[x['absolute_response_eV']/scale for x in rr if x['order']==group or (group=='random' and x['order'].startswith('random_'))]
                fidelity.append(dict(surface=r['surface'],state=r['state'],fraction=frac,group=group,
                    normalized_response=med(vals),normalization_eV=scale))
    high25={(r['surface'],r['state']):r['normalized_response'] for r in fidelity if r['group']=='high' and r['fraction']==.25}
    random25={(r['surface'],r['state']):r['normalized_response'] for r in fidelity if r['group']=='random' and r['fraction']==.25}
    controls=[r for r in segments if r['absolute_remote_score_median_eV'] is not None]
    metrics=dict(scanned_structures=len(ml['rows']),unique_assignment_forwards=sum(r['unique_forwards'] for r in ml['rows']),
        surfaces=len({r['surface'] for r in ml['rows']}),segments=len(segments),surface_routes=len(summaries),
        attribution_cases=len(ml['attributions']),attribution_completeness_pass=len(attrs),fidelity_cases=len(high25),
        high_exceeds_random_at_25_percent=sum(high25[k]>random25[k] for k in high25),
        local_exceeds_remote_segments=sum(r['absolute_local_score_median_eV']>r['absolute_remote_score_median_eV'] for r in controls),
        local_remote_segments=len(controls),
        endpoint_pairs=len(endpoints),endpoint_sign_preserved=sum(r['allocation_sign_preserved'] for r in endpoints),
        positive_tradeoff_pairs=sum(r['coads_stabilization_tradeoff_eV']>0 for r in endpoints),
        DFT_allocation_MAE_eV=float(np.mean([r['absolute_error_eV'] for r in alloc])),
        DFT_response_MAE_eV=dd['metrics']['response_MAE_eV'],
        ML_swapped_fmax_median_eV_A=med([r['predicted_swap_fmax_eV_A'] for r in ml['rows']]),
        low_original_force_frames=sum(r['original_DFT_fmax_eV_A']<=.1 for r in ml['rows']),
        numerical_scope='descriptive hierarchical summaries; no pseudo-independent frame confidence interval')
    # Every derived value keeps same-evidence-type input IDs.
    nodes={};derived={}
    for r in ml['rows']:
        for kind,p in r['predictions'].items():
            nodes['ML:'+r['frame_id']+':'+kind]=dict(type='ML_FROZEN_OOF',fold=r['fold'],
                energy_eV=p['energy_eV'],source_structure_sha256=r['source_structure_hash'])
        derived['allocation:'+r['frame_id']]=dict(type='DERIVED_ML',score_eV=r['score_eV'],
            source_ids=['ML:'+r['frame_id']+':local_X','ML:'+r['frame_id']+':local_Y'])
    for r in dd['configurations']:
        nodes[r['DFT_source_id']]=dict(type='DFT_STATIC',energy_eV=r['DFT_total_eV'],job_id=r['job_id'])
        nodes[r['ML_source_id']]=dict(type='ML_MATCHED_DFT_GEOMETRY',energy_eV=r['ML_native_eV'],fold=r['fold'])
    for r in endpoints:
        for kind,p in r['predictions'].items():
            nodes['ML_bonded:'+r['bonded_frame_id']+':'+kind]=dict(type='ML_FROZEN_OOF_ENDPOINT',
                energy_eV=p['energy_eV'],fold=r['fold'],coads_atom_mapping=r['coads_frame_id'])
        product_ids=['ML_bonded:'+r['bonded_frame_id']+':local_X','ML_bonded:'+r['bonded_frame_id']+':local_Y']
        derived['bonded_allocation:'+r['bonded_frame_id']]=dict(type='DERIVED_ML_ENDPOINT',
            score_eV=r['bonded_score_eV'],source_ids=product_ids)
        derived['ML_tradeoff:'+r['surface']+':'+r['state']]=dict(type='DERIVED_ML_ENDPOINT',
            value_eV=r['coads_stabilization_tradeoff_eV'],source_ids=product_ids+[
                'ML:'+r['coads_frame_id']+':local_X','ML:'+r['coads_frame_id']+':local_Y'])
    for i,r in enumerate(alloc):
        derived['DFT_allocation:'+str(i)]=dict(type='DERIVED_DFT',score_eV=r['DFT_score_eV'],source_ids=r['source_ids'][:2])
    for r in trade:
        derived['DFT_tradeoff:'+r['surface']]=dict(type='DERIVED_DFT',value_eV=r['DFT_tradeoff_eV'],
            source_ids=[s for s in r['source_ids'] if s.startswith('DFT:')])
    counts=dict(Counter(n['type'] for n in nodes.values()));counts.update(dict(Counter(n['type'] for n in derived.values())))
    graph=dict(nodes=nodes,derived=derived,layer_counts=counts,
        hypotheses={'local_allocation':'model-scale hypothesis, two DFT representative systems supported at fixed geometry',
        'reactant_product_tradeoff':'exploratory state-dependent allocation, not a barrier or activity conclusion',
        'nitrogen_contact_release_cost':'not independently tested by these element swaps'},old_state_registry_modified=False)
    write(ROOT/'EVIDENCE_GRAPH.json',graph)
    result=dict(protocol=protocol,metrics=metrics,segments=segments,surface_routes=summaries,
        endpoint_pairs=endpoints,DFT_allocations=alloc,DFT_tradeoffs=trade,DFT_previous=dd,
        attributions=attrs,fidelity=fidelity,force_distributions={
            'original_DFT':[r['original_DFT_fmax_eV_A'] for r in ml['rows']],
            'ML_swapped':[r['predicted_swap_fmax_eV_A'] for r in ml['rows']]},
        evidence_counts=counts,hashes={p.name:sha(p) for p in [ROOT/'ML_SCAN_RESULTS.json',ROOT/'ML_ENDPOINT_EXTENSION.json',
            DFT/'analysis/SOURCE_DATA.json',DFT/'analysis/DFT_AUDIT.json']},
        limitations=['representatives preselected in earlier model analysis, not an unbiased prospective validation set',
            'reuses existing 16 DFT STATIC jobs; no new DFT or training',
            '1335 correlated trajectory frames are not 1335 catalysts',
            'fixed-geometry metal placement includes strain; independent force head is not energy gradient',
            'N-contact release, electronic origin, relaxed stability and reaction barriers remain unverified'])
    write(ROOT/'FIGURE_SOURCE_DATA.json',result)
    print(json.dumps(dict(metrics=metrics,surface_routes=summaries,endpoints=endpoints,DFT_tradeoffs=trade,evidence_counts=counts),indent=2,ensure_ascii=False))

if __name__=='__main__':main()
