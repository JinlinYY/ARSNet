"""In-memory fold overlay. Source JSON, arrays and old partitions never change."""
from pathlib import Path
from .common import DATA, ROOT, read, digest
import reaction_state_learning.finetune_final as upstream

_sha = upstream.sha256
upstream.sha256 = lambda path: _sha(Path(str(path).replace('\\', '/')))

class FoldDataset(upstream.FinalDataset):
    def __init__(self, fold):
        super().__init__(DATA)
        self.fold = int(fold)
        self.plan = read(ROOT / 'FOLD_PLAN.json')
        self.fold_info = read(ROOT / f'fold_{self.fold:02d}/split.json')
        if self.summary['dataset_hash'] != self.plan['dataset_hash']:
            raise ValueError('Campaign dataset mismatch')
        check = {k:v for k,v in self.fold_info.items() if k != 'split_hash'}
        if digest(check) != self.fold_info['split_hash']:
            raise ValueError('Fold split checksum mismatch')
        self.splits = self.fold_info['assignments']
        self.summary['split_hash'] = self.fold_info['split_hash']
        self.audit_hash = digest(dict(source_audit=self.audit_hash, fold=self.fold_info))
        for row in self.rows:
            row['split'] = self.splits[row['surface']]
        self.endpoints = [dict(frame_id=r['frame_id'], split=r['split'], surface=r['surface'],
                               state=r['state'], valid=not r['endpoint_geometry_flags'])
                          for r in self.endpoint_rows.values()]
        self.refs = self.references()
        self.train_ids = [r['frame_id'] for r in self.rows if r['split'] == 'train']
        self.val_ids = [r['frame_id'] for r in self.rows if r['split'] == 'val']
        self.test_ids = [r['frame_id'] for r in self.rows if r['split'] == 'test']
        for a,b in [(self.train_ids,self.val_ids),(self.train_ids,self.test_ids),(self.val_ids,self.test_ids)]:
            if set(a) & set(b):
                raise ValueError('Frame leakage')
        family_sets = [{r['family_id'] for r in self.rows if r['split'] == p} for p in ['train','val','test']]
        if any(family_sets[i] & family_sets[j] for i,j in [(0,1),(0,2),(1,2)]):
            raise ValueError('Composition-family leakage')
