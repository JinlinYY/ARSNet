"""Shared budget, split, force masks and validation selection for four models."""
import argparse
from contextlib import nullcontext
from functools import lru_cache
import json
import os
from pathlib import Path
import random
import time
import traceback

import numpy as np
import torch
from torch.nn import functional as F
from .common import ROOT, MODELS, WORKSPACE, read, write, digest, sha
from .dataset import FoldDataset
from reaction_state_learning import RELATIONS

SCALE = 2.887317180633545

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(int(os.environ.get('CV_CPU_THREADS', '4')))
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

def build(args):
    if args.backbone == 'dpa':
        from dpa_reaction.model import DPAReactionModel
        return DPAReactionModel(MODELS['dpa'], branch='OC20M', improved=args.mode == 'improved', device='cuda')
    if args.mode == 'plain':
        from reaction_state_learning.finetune_baseline import PlainEquiformer
        return PlainEquiformer(MODELS['equiformer'], device='cuda', seed=args.seed)
    from reaction_state_learning.online_model import OnlineReactionModel
    model = OnlineReactionModel(MODELS['equiformer'], device='cuda', seed=args.seed)
    return model

def sample(model, ds, frame_id, backbone):
    return model.sample(ds, frame_id) if backbone == 'dpa' else model.dataset_sample(ds, frame_id)

def infer(model, ds, frame_id, backbone):
    local_seed = int(ds.by_id[frame_id]['structure_hash'][:8], 16) % (2**31)
    cuda = next(model.parameters()).is_cuda
    with torch.random.fork_rng(devices=[0] if cuda else []):
        torch.random.default_generator.manual_seed(local_seed)
        if cuda:
            torch.cuda.manual_seed(local_seed)
        with torch.enable_grad() if backbone == 'dpa' else torch.no_grad():
            p = model(sample(model, ds, frame_id, backbone))
            forces = p['forces'].detach().cpu().numpy()
            return float(p['energy'].detach()), forces

def frame_loss(model, ds, frame_id, backbone):
    prediction = model(sample(model, ds, frame_id, backbone))
    row = ds.by_id[frame_id]; arrays = ds.arrays_basic(frame_id)
    target = row['energy_eV'] if backbone == 'dpa' else ds.refs['records'][frame_id]['referenced_energy_eV']
    e = (prediction['energy'] - prediction['energy'].new_tensor(target)).abs()
    mask = torch.as_tensor(~arrays['fixed'], device=prediction['forces'].device)
    f = prediction['forces'].new_tensor(arrays['forces'])
    error = (prediction['forces'] - f) * mask
    free = mask.any(-1)
    force = torch.linalg.vector_norm(error, dim=-1)[free].mean() if free.any() else e * 0
    return (4 * e + 100 * force) / SCALE

def relation_loss(model, ds, row, backbone):
    if row['split'] != 'train' or not row['valid']:
        raise ValueError('Only valid training relations may provide gradients')
    samples = {s: sample(model, ds, f, backbone) for s,f in row['endpoint_ids'].items()}
    predictions = {s: model(x) for s,x in samples.items()}
    p = model.relation(samples, predictions, row['relation_index'])
    target = p['reported'].new_tensor(row['delta_eV'])
    return F.smooth_l1_loss(p['reported'], target) + F.smooth_l1_loss(p['auxiliary'], target) + .1 * F.smooth_l1_loss(p['auxiliary'], p['reported'])

def summarize(entries):
    n = len(entries); components = sum(e['force_components'] for e in entries)
    return dict(frames=n, total_energy_MAE_eV=sum(abs(e['total_error_eV']) for e in entries)/n,
        native_reference_MAE_eV=sum(abs(e['native_reference_error_eV']) for e in entries)/n,
        force_MAE_eV_A=sum(e['force_absolute_sum'] for e in entries)/components if components else None,
        force_components=components)

def evaluate(model, ds, ids, backbone, out, label):
    model.eval(); start = time.monotonic()
    surfaces = sorted({ds.by_id[f]['surface'] for f in ids})
    clean_p = {s: infer(model, ds, ds.endpoint_rows[s,'clean']['frame_id'], backbone)[0] for s in surfaces}
    entries = []
    authoritative = {r['frame_id'] for r in ds.endpoint_rows.values()}
    with (out / (label + '_predictions.jsonl')).open('w', encoding='utf-8') as stream:
        for i, frame_id in enumerate(ids):
            row = ds.by_id[frame_id]; reference = ds.refs['records'][frame_id]
            energy, forces = infer(model, ds, frame_id, backbone)
            ferr = np.empty(0)
            if forces is not None:
                arrays = ds.arrays_basic(frame_id); mask = ~arrays['fixed']
                ferr = np.abs(forces - arrays['forces'])[mask]
            if not np.isfinite(energy) or not np.isfinite(ferr).all():
                raise FloatingPointError('Nonfinite evaluation')
            ref_target = reference['referenced_energy_eV']; true_clean = ds.endpoint_rows[row['surface'],'clean']['energy_eV']
            reservoir = reference['reference_constant_eV'] - true_clean
            native = energy if backbone == 'equiformer' else energy-clean_p[row['surface']]-reservoir
            displayed_total = energy + reference['reference_constant_eV'] if backbone == 'equiformer' else energy
            total_error = displayed_total-row['energy_eV']
            paired_error = energy-clean_p[row['surface']]-ref_target if backbone == 'equiformer' else native-ref_target
            entry = dict(frame_id=frame_id, surface=row['surface'], state=row['state'],
                target_total_eV=row['energy_eV'], predicted_total_or_display_eV=displayed_total,
                total_error_eV=total_error, native_reference_error_eV=native-ref_target,
                DFT_clean_reference_error_eV=total_error, predicted_clean_reference_error_eV=paired_error,
                force_absolute_sum=float(ferr.sum()), force_components=int(ferr.size),
                authoritative_endpoint=frame_id in authoritative,
                valid_target_state=not row['endpoint_geometry_flags'])
            stream.write(json.dumps(entry, allow_nan=False)+'\n'); entries.append(entry)
            if (i+1) % 100 == 0:
                stream.flush()
                write(out / 'evaluation_progress.json', dict(stage=label, frames=i+1, total=len(ids), elapsed=time.monotonic()-start))
    by_surface = {s:summarize([e for e in entries if e['surface']==s]) for s in surfaces}
    by_state = {s:summarize([e for e in entries if e['state']==s]) for s in sorted({e['state'] for e in entries})}
    macro_e = float(np.mean([m['native_reference_MAE_eV'] for m in by_surface.values()]))
    force_maes = [m['force_MAE_eV_A'] for m in by_surface.values() if m['force_MAE_eV_A'] is not None]
    macro_f = float(np.mean(force_maes)) if force_maes else None
    endpoints = [e for e in entries if e['authoritative_endpoint'] and e['valid_target_state'] and e['state']!='clean'
                 and not ds.endpoint_rows[e['surface'],'clean']['endpoint_geometry_flags']]
    endpoint_metrics = {}
    for state in ['overall'] + sorted({e['state'] for e in endpoints}):
        selected = endpoints if state == 'overall' else [e for e in endpoints if e['state']==state]
        endpoint_metrics[state] = dict(n=len(selected), **{k:float(np.mean([abs(e[k]) for e in selected])) if selected else None
                  for k in ['native_reference_error_eV','DFT_clean_reference_error_eV','predicted_clean_reference_error_eV']})
    metrics = dict(**summarize(entries), by_surface=by_surface, by_state=by_state,
        surface_macro_native_reference_MAE_eV=macro_e, surface_macro_force_MAE_eV_A=macro_f,
        validation_score=macro_e if macro_f is None else macro_e+10*macro_f,
        endpoint_reference_metrics=endpoint_metrics,
        elapsed_seconds=time.monotonic()-start,
        energy_note='Equiformer total is known-reference display restoration; DPA total is independent raw TOTEN. Native reference targets agree; training targets differ.',
        structure_note='Fixed DFT OPT geometries; not ML relaxation or STATIC adsorption energies')
    write(out / (label + '.json'), metrics)
    return metrics

def gradient_report(model):
    report = {}
    for name,p in model.named_parameters():
        if p.grad is None:
            continue
        if not torch.isfinite(p.grad).all():
            raise FloatingPointError('Nonfinite gradient: ' + name)
        group = 'relations' if name.startswith('relations.') else 'local_center' if name.startswith(('local_changes.','center_residual.')) else 'backbone_or_heads'
        report[group] = report.get(group, 0.) + float(p.grad.norm())
    return report

def train(args):
    device = getattr(args, 'device', 'cuda')
    cuda = device == 'cuda'
    seed_all(args.seed)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    ds = FoldDataset(args.fold); model = build(args)
    uses_relations = args.mode == 'improved'
    lane = run_lane(args)
    out = ROOT / f'fold_{args.fold:02d}' / f'{lane}_seed{args.seed}'
    if args.smoke:
        out = ROOT / 'smoke' / lane
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'last.pt').exists() and not args.resume:
        raise FileExistsError('Checkpoint exists; explicit resume required')
    config = dict(backbone=args.backbone, mode=args.mode, fold=args.fold, seed=args.seed,
        epochs=args.epochs, lr=1e-5, adapter_lr=1e-4, weights=[4.,100.], scale=SCALE,
        relation_weight=.2 if uses_relations else 0., relation_every=32,
        train_ids=ds.train_ids, val_ids=ds.val_ids, dataset_hash=ds.summary['dataset_hash'],
        split_hash=ds.summary['split_hash'], plan_hash=ds.plan['plan_hash'],
        foundation_sha256=sha(MODELS[args.backbone]), model=model.provenance,
        criterion=ds.plan['selection'], smoke=args.smoke,
        code_hash=digest({p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}))
    signature = digest(config); write(out / 'config.json', config)
    groups = [dict(params=[p for n,p in model.named_parameters() if n.startswith('backbone.') and p.requires_grad],lr=1e-5),
              dict(params=[p for n,p in model.named_parameters() if not n.startswith('backbone.') and p.requires_grad],lr=1e-4)]
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    step, epoch, position, order, relation_cursor, best = 0,0,0,[],0,float('inf')
    evidence = {}; start = time.monotonic(); latest = None
    if args.resume:
        saved = torch.load(args.resume, map_location=device, weights_only=False)
        if saved['signature'] != signature:
            raise ValueError('Resume signature mismatch')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        step,epoch,position,order,relation_cursor,best = [saved[k] for k in ['step','epoch','position','order','relation_cursor','best']]
        evidence = saved['gradient_evidence']
        random.setstate(saved['python_rng']); np.random.set_state(saved['numpy_rng'])
        torch.set_rng_state(saved['torch_rng'].cpu())
        if cuda:
            torch.cuda.set_rng_state(saved['cuda_rng'].cpu())
    elif args.backbone=='dpa' and not args.smoke:
        from dpa_reaction.experiment import calibrate_training_bias
        calibrate_training_bias(model, ds, out)
    relations = [r for r in ds.refs['relations'] if r['split']=='train' and r['valid']]
    def save(name):
        state = dict(signature=signature, config=config, model=model.state_dict(), optimizer=optimizer.state_dict(),
            step=step,epoch=epoch,position=position,order=order,relation_cursor=relation_cursor,best=best,
            gradient_evidence=evidence,python_rng=random.getstate(),numpy_rng=np.random.get_state(),
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if cuda else None)
        temporary = out / (name+'.tmp'); torch.save(state,temporary); temporary.replace(out/name)
    def progress():
        write(out / 'progress.json',dict(pid=os.getpid(), step=step,epochs_completed=epoch,position=position,
            frames_per_epoch=len(ds.train_ids),epochs_requested=args.epochs,relations=relation_cursor,
            elapsed_seconds=time.monotonic()-start, gradient_evidence=evidence,
            peak_allocated_MiB=torch.cuda.max_memory_allocated()/1048576 if cuda else None,
            peak_reserved_MiB=torch.cuda.max_memory_reserved()/1048576 if cuda else None,
            stage='training' if epoch<args.epochs else 'final_test'))
    if not args.resume and not args.smoke:
        evaluate(model,ds,ds.val_ids,args.backbone,out,'initial_validation')
        save('last.pt'); progress()
    ids = ds.train_ids
    if args.smoke:
        # Real structures only; include largest training system and actual relation graph.
        ids = sorted(ds.train_ids,key=lambda f:-ds.by_id[f]['natoms'])[:8]
    for _ in range(epoch,args.epochs if not args.smoke else 1):
        if not order or position==len(order):
            order=ids.copy(); random.shuffle(order); position=0
        model.train()
        while position<len(order):
            optimizer.zero_grad(set_to_none=True)
            loss=frame_loss(model,ds,order[position],args.backbone)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite loss')
            loss.backward()
            interval=4 if args.smoke else 32
            if uses_relations and relations and (step+1)%interval==0:
                candidates=sorted(relations,key=lambda r:-sum(ds.by_id[f]['natoms'] for f in r['endpoint_ids'].values())) if args.smoke else relations
                rloss=relation_loss(model,ds,candidates[relation_cursor%len(candidates)],args.backbone)
                if not torch.isfinite(rloss):
                    raise FloatingPointError('Nonfinite relation loss')
                (.2*rloss).backward(); relation_cursor+=1
            if step%250==0 or (uses_relations and (step+1)%interval==0):
                for k,v in gradient_report(model).items():
                    evidence[k]=evidence.get(k,False) or v>0
            torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
            optimizer.step(); step+=1; position+=1
            if step%250==0 or args.smoke:
                if not args.smoke: save('last.pt')
                progress()
                print('TRAIN',args.backbone,args.mode,args.fold,epoch,position,step,float(loss.detach()),flush=True)
        epoch+=1; order=[]; position=0
        if args.smoke:
            if cuda:
                torch.cuda.synchronize()
            expected={'backbone_or_heads','local_center','relations'} if args.mode=='improved' else {'backbone_or_heads'}
            if not all(evidence.get(k) for k in expected):
                raise ValueError('Missing smoke gradients: '+str(evidence))
            write(out/'SMOKE_OK.json',dict(success=True,steps=step,gradient_evidence=evidence,
                 peak_reserved_MiB=torch.cuda.max_memory_reserved()/1048576 if cuda else None,
                 peak_allocated_MiB=torch.cuda.max_memory_allocated()/1048576 if cuda else None,
                 seconds=time.monotonic()-start,model=model.provenance))
            return
        latest=evaluate(model,ds,ds.val_ids,args.backbone,out,f'validation_epoch_{epoch:03d}')
        if latest['validation_score']<best:
            best=latest['validation_score']; save('best.pt')
        save('last.pt'); progress()
    selected=torch.load(out/'best.pt',map_location=device,weights_only=False)
    model.load_state_dict(selected['model'])
    final=evaluate(model,ds,ds.test_ids,args.backbone,out,'best_test')
    write(out/'COMPLETE.json',dict(complete=True,step=step,epochs=epoch,best_epoch=selected['epoch'],
         signature=signature,metrics=final,elapsed_seconds=time.monotonic()-start,
         independent_fresh_foundation=not (
             {'fitted_baseline_sha256', 'warm_start_sha256'} & model.provenance.keys()
         )))

def run_lane(args):
    return f'{args.backbone}_{args.mode}'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--fold',type=int,required=True,choices=range(1,7))
    p.add_argument('--backbone',choices=['dpa','equiformer'],required=True)
    p.add_argument('--mode',choices=['plain','improved'],required=True)
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--seed',type=int,default=101)
    p.add_argument('--resume')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    try:
        train(args)
    except Exception:
        lane = run_lane(args)
        base=ROOT/'smoke'/lane if args.smoke else ROOT/f'fold_{args.fold:02d}'/f'{lane}_seed{args.seed}'
        write(base/'FAILED.json',dict(error=traceback.format_exc(),pid=os.getpid()))
        raise

if __name__=='__main__':
    main()
