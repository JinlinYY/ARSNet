"""Two NEW modules: aligned local changes and role-aware stoichiometric factors.

PyTorch attention primitives; no legacy model imports. The independent energy
function never receives another state, a relation ID, or a DFT energy label.
"""
import torch
from torch import nn
from torch.nn import functional as F
from . import STATES, RELATIONS, CHANGE_PAIRS, RELATION_PAIRS


def mlp(input_dim, hidden, output_dim):
    return nn.Sequential(nn.Linear(input_dim, hidden), nn.SiLU(), nn.Linear(hidden, output_dim))


class GatedPool(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.gate = nn.Linear(hidden, 1)

    def forward(self, values):
        if len(values) == 0:
            return values.new_zeros(values.shape[-1])
        return (torch.softmax(self.gate(values).squeeze(-1), dim=0)[:, None] * values).sum(0)


class AlignedLocalChanges(nn.Module):
    """Module 1: within-state local interaction AND mapped inter-state changes."""
    def __init__(self, hidden=128, heads=4, cutoff=5.0, use_changes=True):
        super().__init__()
        self.cutoff, self.use_changes = cutoff, use_changes
        self.local_attention = nn.MultiheadAttention(hidden, heads, batch_first=True, dropout=0)
        self.local_norm = nn.LayerNorm(hidden)
        self.role_embedding = nn.Embedding(4, hidden)
        self.pools = nn.ModuleList([GatedPool(hidden) for _ in range(3)])
        self.fusion = mlp(3*hidden+3, hidden, hidden)
        # 3 feature vectors plus source/target/difference of 15 geometric descriptors.
        self.change_mlp = mlp(3*hidden+45, hidden, hidden)
        self.change_pool = GatedPool(hidden)
        self.pair_type = nn.Embedding(6, hidden)

    def structure(self, h, sample):
        roles = sample['roles']
        selected = torch.where(roles < 3)[0]
        enhanced = h
        if len(selected):
            q = h[selected] + self.role_embedding(roles[selected])
            distance = sample['distances'][selected][:, selected]
            # Self-attention on the diagonal makes isolated atoms safe.
            update, _ = self.local_attention(q[None], q[None], q[None],
                attn_mask=distance > self.cutoff, need_weights=False)
            values = self.local_norm(q + update[0])
            enhanced = h.index_copy(0, selected, values)
        mask = torch.stack([(roles == i).any() for i in range(3)])
        pooled = [self.pools[i](enhanced[roles == i]) for i in range(3)]
        token = self.fusion(torch.cat(pooled + [mask.to(h.dtype)]))
        return dict(token=token, atoms=enhanced, role_mask=mask)

    def change(self, source, target, source_state, target_state, pair_index):
        hs, ht = source_state['atoms'], target_state['atoms']
        if not self.use_changes or not source['mapping_valid'] or not target['mapping_valid']:
            return hs.new_zeros(hs.shape[-1]), False
        a = {int(k): i for i,k in enumerate(source['atom_ids'].tolist()) if k >= 0}
        b = {int(k): i for i,k in enumerate(target['atom_ids'].tolist()) if k >= 0}
        common = sorted(a.keys() & b.keys())
        # The same slab atoms are compared even if their local-role membership changes.
        common = [k for k in common if source['roles'][a[k]] < 3 or target['roles'][b[k]] < 3]
        if not common:
            return hs.new_zeros(hs.shape[-1]), False
        ii = torch.tensor([a[k] for k in common], device=hs.device)
        jj = torch.tensor([b[k] for k in common], device=hs.device)
        gs, gt = source['geometry'][ii], target['geometry'][jj]
        atoms = self.change_mlp(torch.cat((hs[ii], ht[jj], ht[jj]-hs[ii], gs, gt, gt-gs), -1))
        atoms = atoms + self.pair_type.weight[pair_index]
        return self.change_pool(atoms), True


class RoleAwareRelations(nn.Module):
    """Module 2: relation-specific endpoint roles, signed coefficients and changes."""
    def __init__(self, hidden=128, heads=4, use_role_attention=True):
        super().__init__()
        self.use_role_attention = use_role_attention
        self.state_embedding = nn.Embedding(len(STATES), hidden)
        self.endpoint_role = nn.Embedding(5, hidden)
        self.relation_type = nn.Embedding(4, hidden)
        self.signed_coefficient = nn.Linear(1, hidden, bias=False)
        self.type_projection = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(2)])
        self.change_projection = nn.Linear(hidden+1, hidden)
        self.attention = nn.ModuleList([nn.MultiheadAttention(hidden, heads, batch_first=True, dropout=0) for _ in range(2)])
        self.norm = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(2)])
        self.head = mlp(hidden, hidden, 1)

    @staticmethod
    def role(state):
        return 0 if state == 'clean' else 1 if state in ('CO','CHO') else 2 if state=='NH2' else 3 if '_' in state else 4

    def forward(self, nodes, changes, index):
        coefficients = RELATIONS[index][1]
        values = []
        for state, coefficient in coefficients.items():
            x = nodes[state]['token'] + self.state_embedding.weight[STATES.index(state)]
            if self.use_role_attention:
                x = self.type_projection[0 if index < 2 else 1](x)
                x = x + self.endpoint_role.weight[self.role(state)]
                x = x + self.signed_coefficient(x.new_tensor([coefficient]))
            values.append(x)
        endpoints = torch.stack(values)
        query = self.relation_type.weight[index]
        for pair_index in RELATION_PAIRS[index]:
            value, valid = changes[pair_index]
            # Explicit change mask: a missing change is not physical zero change.
            query = query + self.change_projection(torch.cat([value, value.new_tensor([float(valid)])]))
        if self.use_role_attention:
            for attn, norm in zip(self.attention, self.norm):
                update, weights = attn(query[None,None], endpoints[None], endpoints[None])
                query = norm(query + update[0,0])
        else:
            query = query + endpoints.mean(0)
            weights = endpoints.new_full((1,1,len(endpoints)), 1/len(endpoints))
        return self.head(query).squeeze(-1), weights[0,0]


class ReactionStateModel(nn.Module):
    def __init__(self, feature_dim=128, hidden=128, heads=4, use_changes=True, use_role_attention=True):
        super().__init__()
        self.config = dict(feature_dim=feature_dim, hidden=hidden, heads=heads,
                           use_changes=use_changes, use_role_attention=use_role_attention)
        # Shared trainable adapter; no cross-state information is used here.
        self.project = nn.Sequential(nn.Linear(feature_dim, hidden), nn.SiLU(), nn.LayerNorm(hidden))
        self.energy_head = mlp(hidden, hidden, 1)
        self.register_buffer('element_offset', torch.zeros(119))
        self.local_changes = AlignedLocalChanges(hidden, heads, use_changes=use_changes)
        self.relations = RoleAwareRelations(hidden, heads, use_role_attention)

    def energy(self, sample):
        h = self.project(sample['features'])
        # Offsets are statistical train-only baselines, NOT gas reference energies.
        return self.energy_head(h).sum() + self.element_offset[sample['numbers']].sum()

    def forward(self, samples):
        if not samples:
            raise ValueError('Empty bundle')
        if len({s['surface'] for s in samples.values()}) != 1:
            raise ValueError('Cross-surface graph forbidden')
        nodes, energies = {}, {}
        for state, sample in samples.items():
            h = self.project(sample['features'])
            energies[state] = self.energy_head(h).sum() + self.element_offset[sample['numbers']].sum()
            nodes[state] = self.local_changes.structure(h, sample)
        example = next(iter(energies.values()))
        changes = {}
        for i, (left, right) in enumerate(CHANGE_PAIRS):
            if left in samples and right in samples:
                changes[i] = self.local_changes.change(samples[left], samples[right], nodes[left], nodes[right], i)
            else:
                changes[i] = (example.new_zeros(self.config['hidden']), False)
        reported, auxiliary, valid, attentions = [], [], [], []
        for i, (_, coefficients) in enumerate(RELATIONS):
            present = all(s in samples for s in coefficients)
            valid.append(present)
            if present:
                reported.append(sum(c*energies[s] for s,c in coefficients.items()))
                aux, attention = self.relations(nodes, changes, i)
                auxiliary.append(aux)
                attentions.append(attention)
            else:
                reported.append(example * 0)
                auxiliary.append(example * 0)
                attentions.append(None)
        return dict(energies=energies, reported=torch.stack(reported), auxiliary=torch.stack(auxiliary),
                    relation_mask=torch.tensor(valid, dtype=torch.bool, device=example.device),
                    changes=changes, nodes=nodes, endpoint_attention=attentions)


def multitask_loss(prediction, energy_targets, relation_targets, relation_mask,
                   energy_weight=1., relation_weight=1., consistency_weight=1.):
    """No target energy enters forward(); labels are used only here."""
    energy_values = [F.smooth_l1_loss(prediction['energies'][s], prediction['reported'].new_tensor(y))
                     for s,y in energy_targets.items() if s in prediction['energies']]
    zero = prediction['reported'].sum() * 0
    energy = torch.stack(energy_values).mean() if energy_values else zero
    mask = relation_mask & prediction['relation_mask'] & torch.isfinite(relation_targets)
    if mask.any():
        relation = (F.smooth_l1_loss(prediction['reported'][mask], relation_targets[mask]) +
                    F.smooth_l1_loss(prediction['auxiliary'][mask], relation_targets[mask])) / 2
        consistency = F.smooth_l1_loss(prediction['auxiliary'][mask], prediction['reported'][mask])
    else:
        relation, consistency = zero, zero
    total = energy_weight*energy + relation_weight*relation + consistency_weight*consistency
    return total, dict(energy=float(energy.detach()), relation=float(relation.detach()),
                       consistency=float(consistency.detach()), energy_count=len(energy_values),
                       relation_count=int(mask.sum()))
