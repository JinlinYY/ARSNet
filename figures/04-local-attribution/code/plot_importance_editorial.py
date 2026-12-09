"""Evidence-led redesign of the existing importance composite; frozen data only."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from scipy.stats import gaussian_kde
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, Rectangle

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT/'src'))
import plot_three_surfaces as structure

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'importance_editorial_20261010'
INPUTS = {'attributions': ROOT/'plot-data/attributions.json',
          'statistics': ROOT/'plot-data/statistics.json'}
W, H = 183., 220.
INK = '#19232C'
ROLE_NAMES = ['C fragment', 'N fragment', 'Near metal', 'Far metal']
ROLE_COLORS = ['#B94732', '#245E87', '#268B83', '#877296']
CURVES = [('high', '#BE3E37', '-', 'o', 'High importance'),
          ('matched_random', '#26333E', '--', 's', 'Matched random'),
          ('low', '#178C8C', ':', '^', 'Low importance')]
SHARE_CMAP = LinearSegmentedColormap.from_list('share',
    ['#FFF8EE', '#F8DDAC', '#EEAD73', '#DC7051', '#B33E40', '#722D41'])


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def ax_mm(fig, x, y, width, height):
    return fig.add_axes([x/W, y/H, width/W, height/H])


def text_mm(fig, x, y, text, **kwargs):
    return fig.text(x/W, y/H, text, **kwargs)


def title(fig, x, y, letter, text):
    text_mm(fig, x, y, letter, fontsize=10, fontweight='bold', va='bottom')
    text_mm(fig, x+5.2, y+.1, text, fontsize=8.3, va='bottom')


def style():
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 7.7,
        'font.weight': 'normal', 'axes.titleweight': 'normal', 'axes.titlesize': 8.3,
        'axes.labelsize': 7.8, 'xtick.labelsize': 7.1, 'ytick.labelsize': 7.1,
        'axes.linewidth': .55, 'xtick.major.width': .55, 'ytick.major.width': .55,
        'xtick.major.size': 2.2, 'ytick.major.size': 2.2,
        'xtick.major.pad': 2, 'ytick.major.pad': 2,
        'text.color': INK, 'axes.labelcolor': INK, 'axes.edgecolor': INK,
        'xtick.color': INK, 'ytick.color': INK, 'mathtext.default': 'regular',
        'axes.spines.top': False, 'axes.spines.right': False,
        'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42})


def matte_sphere(ax, xy, radius, rgba, layer):
    """Soft vector light shading, without reflective glints or outlined halos."""
    color = np.array(rgba[:3])
    ax.add_patch(Circle(xy, radius, facecolor=color*.80, edgecolor='#73808A',
                        lw=.22, zorder=layer))
    for k in range(1, 13):
        t = k/12
        center = xy+np.array([-.13, .16])*radius*t
        light = np.clip(color*(.81+.22*t)+.012*t, 0, 1)
        ax.add_patch(Circle(center, radius*(1-.056*k), facecolor=light,
                            edgecolor='none', zorder=layer+k*.0006))


def render_structures(fig, records):
    structure.sphere = matte_sphere
    structure.NODE_CMAP = LinearSegmentedColormap.from_list('restrained_node',
        [(0, '#EDF1F4'), (.16, '#EDF1F4'), (.35, '#F4D47E'),
         (.60, '#ED8B43'), (.82, '#CC383A'), (1, '#790E36')])
    lookup = {(r['surface'], r['state']): r for r in records}
    prepared = {key: structure.prepare(r) for key, r in lookup.items()}
    nmax = max(max(np.abs(r['node_signed_eV'])) for r in records)
    emax = max(max(p[2].values()) for p in prepared.values())
    nn, en = PowerNorm(.22, 0, nmax), PowerNorm(.32, 0, emax)
    grid = fig.add_gridspec(3, 7, left=12/W, right=182/W,
                            bottom=135/H, top=212/H, wspace=.01, hspace=.025)
    shown = []
    for row, surface in enumerate(structure.SURFACES):
        cloud = np.concatenate([prepared[surface, st][1].positions @ structure.basis()
                                for st in structure.STATES])
        lo, hi = cloud.min(0)-1.05, cloud.max(0)+1.10
        lim = [(lo[0], hi[0]), (lo[1], hi[1])]
        for col, state in enumerate(structure.STATES):
            r = lookup[surface, state]
            ax = fig.add_subplot(grid[row, col])
            pairs = structure.draw(ax, r, prepared[surface, state], nn, en, lim)
            for artist in list(ax.texts):
                artist.remove()
            # C and N identities are embedded in their atom symbols; no floating
            # three-letter callouts or metal identifiers clutter the structure.
            p = prepared[surface, state][1].positions @ structure.basis()
            for i, (z, role) in enumerate(zip(r['numbers'], r['roles'])):
                if role < 2 and z in [6, 7]:
                    value = float(nn(abs(r['node_signed_eV'][i])))
                    ax.text(*p[i, :2], 'C' if z == 6 else 'N', fontsize=5.7,
                            color='white' if value >= .69 else INK,
                            ha='center', va='center', zorder=100)
            if row == 0:
                ax.set_title(structure.TITLES[col], fontsize=8.4, pad=7)
            if col == 0:
                ax.text(-.33, .5, structure.SURFACE_LABELS[row], transform=ax.transAxes,
                        rotation=90, ha='center', va='center', fontsize=8.1)
                ax.text(-.33, 1.01, chr(97+row), transform=ax.transAxes,
                        ha='center', va='bottom', fontsize=10, fontweight='bold')
            shown.append({'surface': surface, 'state': state,
                          'shown_pairs': pairs, 'geometry_limits': lim})
    for x, norm, cmap, ticks, labels, name in [
        (25, nn, structure.NODE_CMAP, [0, .001, .01, .1, nmax],
         ['0', '0.001', '0.01', '0.1', f'{nmax:.3g}'], 'Node |IG| (eV)'),
        (114, en, structure.EDGE_CMAP, [0, .001, .01, emax],
         ['0', '0.001', '0.01', f'{emax:.3g}'], 'Message-pair |IG| (eV)'),
    ]:
        ca = ax_mm(fig, x, 128.1, 54, 1.6)
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ca,
                          orientation='horizontal')
        cb.set_ticks(ticks, labels=labels)
        cb.ax.tick_params(labelsize=6.8, pad=1, length=2)
        cb.set_label(name, fontsize=7.6, labelpad=2)
        cb.outline.set_linewidth(.5)
    return {'structures': shown, 'node_max_eV': nmax, 'edge_max_eV': emax,
            'node_gamma': .22, 'edge_gamma': .32, 'camera_preserved': True}


def role_raincloud(fig, data):
    title(fig, 3, 114.5, 'd', 'Role-selective enrichment')
    ax = ax_mm(fig, 25, 69, 43, 40.5)
    rng = np.random.default_rng(20261010)
    result = []
    for role, color in enumerate(ROLE_COLORS):
        by = defaultdict(list)
        for r in data['role_enrichment']:
            if r['role'] == role:
                by[r['family']].append(r['log2_enrichment'])
        values = np.array([np.mean(v) for _, v in sorted(by.items())])
        xx = np.linspace(values.min(), values.max(), 200)
        density = gaussian_kde(values)(xx)
        density = density/density.max()*.29
        ax.fill_between(xx, role-.08, role-.08-density, color=color,
                        alpha=.29, lw=0, zorder=1)
        ax.plot(xx, role-.08-density, color=color, lw=.75, zorder=2)
        jitter = rng.uniform(.14, .29, len(values))
        ax.scatter(values, role+jitter, s=8.8, color=color, alpha=.65,
                   linewidths=.3, edgecolors='white', zorder=3)
        r = data['role_enrichment_metrics'][str(role)]
        ax.errorbar(r['mean'], role-.025,
                    xerr=[[r['mean']-r['lo']], [r['hi']-r['mean']]],
                    fmt='o', color=INK, mfc='white', mec=INK, ms=3.7,
                    lw=1.2, capsize=2, mew=.7, zorder=5)
        fold = 2**r['mean']
        ax.text(6.1, role, f'{fold:.1f}×' if fold >= 1 else f'{fold:.2f}×',
                ha='right', va='center', fontsize=7.4, color=INK)
        result.append({'role': role, 'family_values_log2': values.tolist(),
                       'summary': r, 'geometric_mean_fold': fold})
    ax.axvline(0, color=INK, lw=.6, ls=(0, (3, 3)), zorder=0)
    ax.set_xlim(-6., 6.4)
    ax.set_ylim(3.55, -.65)
    ax.set_yticks(range(4), ROLE_NAMES)
    ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_xlabel('Enrichment (log$_2$)', labelpad=3)
    ax.tick_params(axis='y', length=0, pad=3)
    ax.spines['left'].set_visible(False)
    return result


def state_matrix(fig, records):
    title(fig, 75, 114.5, 'e', 'State-resolved importance')
    ax = ax_mm(fig, 96, 65.5, 76.5, 44)
    lookup = {(r['surface'], r['state']): r for r in records}
    result = []
    labels = []
    for row, surface in enumerate(structure.SURFACES):
        start = row*4.6
        for role in range(4):
            y = start+role
            labels.append((y, ROLE_NAMES[role]))
            ax.add_patch(Rectangle((-.20, y-.42), .08, .84, facecolor=ROLE_COLORS[role],
                                    edgecolor='none', clip_on=False))
            for col, state in enumerate(structure.STATES):
                r = lookup[surface, state]
                roles = np.asarray(r['roles'])
                vals = np.abs(r['node_signed_eV'])
                present = bool(np.any(roles == role))
                share = float(vals[roles == role].sum()/vals.sum())
                cell = Rectangle((col-.47, y-.43), .94, .86,
                                 facecolor=SHARE_CMAP(share) if present else '#F1F3F5',
                                 edgecolor='none')
                ax.add_patch(cell)
                label = ('<0.1' if 0 < share*100 < .05 else f'{share*100:.1f}') if present else '–'
                ax.text(col, y, label, ha='center', va='center', fontsize=6.7,
                        color='white' if share > .60 else INK)
                result.append({'surface': surface, 'state': state, 'role': role,
                               'present': present, 'share': share,
                               'frame_id': r['frame_id'], 'fold': r['fold']})
        name = surface.split('_')[0]
        name = {'Ni3Zn': 'Ni$_3$Zn', 'GaPt3': 'GaPt$_3$'}.get(name, name)
        ax.text(-2.05, start+1.5, name, ha='center', va='center',
                rotation=90, fontsize=7.5, clip_on=False)
    ax.set_ylim(12.74, -.52)
    ax.set_xlim(-.52, 6.52)
    ax.set_yticks([y for y, _ in labels],
                  ['C frag.', 'N frag.', 'Near', 'Far']*3)
    ax.tick_params(axis='y', labelsize=6.7, length=0, pad=4)
    ax.set_xticks(range(7), structure.TITLES, rotation=32,
                  ha='right', rotation_mode='anchor', fontsize=7.0)
    ax.tick_params(axis='x', length=0, pad=3)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ca = ax_mm(fig, 175, 65.5, 1.5, 44)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 100), cmap=SHARE_CMAP), cax=ca)
    cb.set_ticks([0, 25, 50, 75, 100])
    cb.ax.tick_params(labelsize=6.7, length=1.7, pad=1.4)
    cb.ax.set_title('%', fontsize=7.4, pad=4)
    cb.outline.set_linewidth(.5)
    return result


def paired_difference(data, kind, fraction):
    by = defaultdict(lambda: defaultdict(list))
    for r in data['fidelity_curves']:
        if r['kind'] == kind and r['fraction'] == fraction and r['order'] in ['high', 'matched_random']:
            by[r['family']][r['order']].append(r['normalized_response'])
    values = np.array([np.mean(v['high'])-np.mean(v['matched_random']) for _, v in sorted(by.items())])
    rng = np.random.default_rng(211)
    samples = values[rng.integers(0, len(values), (5000, len(values)))].mean(1)
    return {'fraction': fraction, 'mean': float(values.mean()),
            'lo': float(np.quantile(samples, .025)), 'hi': float(np.quantile(samples, .975)),
            'families': len(values), 'family_values': values.tolist()}


def masking_tracks(fig, data):
    result = {}
    for col, kind in enumerate(['node', 'edge']):
        left = 17 if col == 0 else 108
        title(fig, left-14, 52.1, chr(102+col), kind.capitalize()+' masking')
        ax = ax_mm(fig, left, 31, 69, 17.8)
        for order, color, linestyle, marker, _ in CURVES:
            rows = sorted([r for r in data['fidelity_curve_metrics']
                           if r['kind'] == kind and r['order'] == order and r['fraction'] <= .5],
                          key=lambda r: r['fraction'])
            xx = [r['fraction']*100 for r in rows]
            ax.fill_between(xx, [r['lo'] for r in rows], [r['hi'] for r in rows],
                            color=color, alpha=.11 if order != 'low' else .06, lw=0)
            ax.plot(xx, [r['mean'] for r in rows], color=color, ls=linestyle, lw=1.15,
                    marker=marker, ms=2.4, mfc='white' if order == 'matched_random' else color,
                    mew=.55, zorder=3)
        ax.set_xlim(0, 50)
        ax.set_ylim(-.018, .88)
        ax.set_yticks([0, .4, .8])
        ax.set_ylabel('Norm. |ΔE|', labelpad=3)
        ax.set_xticks([0, 10, 25, 50])
        ax.tick_params(axis='x', labelbottom=False, length=0)
        ax.spines['bottom'].set_visible(False)
        rr = data['fidelity_metrics'][kind]
        text_mm(fig, left+69, 26.6,
                f'ΔAUC {rr["mean"]:.3f}  [95% CI {rr["lo"]:.3f}, {rr["hi"]:.3f}]',
                ha='right', fontsize=7.0, color=INK)
        delta = [paired_difference(data, kind, f) for f in [0, .05, .1, .25, .5]]
        dax = ax_mm(fig, left, 13.5, 69, 9.2)
        xx = np.array([r['fraction']*100 for r in delta])
        yy = np.array([r['mean'] for r in delta])
        lo, hi = np.array([r['lo'] for r in delta]), np.array([r['hi'] for r in delta])
        dax.axhline(0, color=INK, lw=.55, ls=(0, (3, 3)))
        dax.fill_between(xx, lo, hi, color=CURVES[0][1], alpha=.13, lw=0)
        dax.plot(xx, yy, color=CURVES[0][1], lw=1.0, marker='o', ms=2.2, mew=0)
        dax.set_xlim(0, 50)
        dax.set_ylim(-.035, .30)
        dax.set_xticks([0, 10, 25, 50])
        dax.set_yticks([0, .2])
        dax.set_ylabel('Δ response', labelpad=3)
        dax.set_xlabel('Masked '+kind+'s (%)', labelpad=2)
        result[kind] = {'paired_difference_curve': delta, 'AUC': rr,
                        'response_definition': '|E_mask-E_full| / sum(abs(IG))',
                        'difference_definition': 'High importance minus matched random'}
    handles = [Line2D([0], [0], color=color, ls=ls, marker=marker, ms=3,
                      lw=1.2, label=label) for _, color, ls, marker, label in CURVES]
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(.53, 2.2/H),
               ncol=3, frameon=False, fontsize=7.3, handlelength=2.4,
               columnspacing=2., handletextpad=.5, borderaxespad=0)
    return result


def write_guide():
    pass


def main():
    style()
    hashes = {name: sha(path) for name, path in INPUTS.items()}
    raw, data = read(INPUTS['attributions']), read(INPUTS['statistics'])
    assert len(raw['records']) == 21
    assert all(r['node_completeness_pass'] and r['edge']['completeness_pass'] for r in raw['records'])
    assert data['counts']['families'] == 18
    OUT.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(W/25.4, H/25.4), facecolor='white')
    geometries = render_structures(fig, raw['records'])
    roles = role_raincloud(fig, data)
    matrix = state_matrix(fig, raw['records'])
    fidelity = masking_tracks(fig, data)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = [ax.get_tightbbox(renderer).extents.tolist() for ax in fig.axes]
    bounds += [artist.get_window_extent(renderer).extents.tolist() for artist in [*fig.texts, *fig.legends]]
    width, height = fig.bbox.width, fig.bbox.height
    inside = all(b[0] >= -1 and b[1] >= -1 and b[2] <= width+1 and b[3] <= height+1 for b in bounds)
    paths = {}
    for ext in ['pdf', 'svg', 'png']:
        path = OUT/('LOCAL_CENTER_IMPORTANCE_EDITORIAL.'+ext)
        fig.savefig(path, dpi=600, facecolor='white')
        paths[ext] = str(path)
    plt.close(fig)
    assert hashes == {name: sha(path) for name, path in INPUTS.items()}
    for surface in structure.SURFACES:
        for state in structure.STATES:
            assert np.isclose(sum(r['share'] for r in matrix if r['surface'] == surface and r['state'] == state), 1.)
    write(OUT/'FIGURE_SOURCE_DATA.json', {
        'page_mm': [W, H], 'output_files': paths,
        'inputs': {name: {'path': str(p), 'sha256': hashes[name]} for name, p in INPUTS.items()},
        'provenance': raw['provenance'], 'selection': raw['selection_rule'],
        'structures': geometries, 'role_enrichment': roles,
        'state_matrix': matrix, 'masking_tracks': fidelity,
        'roles': ROLE_NAMES, 'role_colors': ROLE_COLORS,
        'new_training': False, 'new_inference': False,
        'new_statistics': 'Family-paired high-minus-matched response CI from existing saved masking data only',
        'scope': {'statistics': '31 coadsorption endpoints / 19 surfaces / 18 families',
                  'state_comparison': '21 structures / 3 surfaces / 7 states; descriptive only'},
    })
    write(OUT/'QA_REPORT.json', {'input_hashes_unchanged': True, 'shares_sum_1': True,
        'IG_complete': '21/21', 'all_axes_titles_legends_within_page': inside,
        'bounds_pixels': bounds, 'page_pixels': [width, height],
        'matrix_cells': len(matrix), 'model_training': False,
        'visual_review': 'PENDING', 'output_files': paths})
    write_guide()
    print('EDITORIAL_FIGURE_COMPLETE', json.dumps(paths), flush=True)


if __name__ == '__main__':
    main()
