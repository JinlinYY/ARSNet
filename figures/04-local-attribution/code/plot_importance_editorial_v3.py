"""Element-outline legend, four-column masking, and a distinct state palette."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from ase.data import covalent_radii, chemical_symbols
from ase.geometry import find_mic

import plot_importance_editorial as base
import plot_three_surfaces as structure

OUT = base.ROOT/'importance_editorial_v3_20261010'
W, H = 183., 208.
ELEMENT_COLORS = {
    29: '#AD792C', 46: '#6D79A6', 28: '#348069', 30: '#9155A5',
    31: '#338EA4', 78: '#747F8A',
    6: '#24272C', 7: '#2454CD', 8: '#C52C4A', 1: '#B6BFC7',
}
ELEMENT_ORDER = [29, 46, 28, 30, 31, 78, 6, 7, 8, 1]
NODE_CMAP = LinearSegmentedColormap.from_list('node_v3',
    [(0, '#EDF1F4'), (.16, '#EDF1F4'), (.35, '#F4D47E'),
     (.60, '#ED8B43'), (.82, '#CC383A'), (1, '#790E36')])
COOL_SHARE_CMAP = LinearSegmentedColormap.from_list('state_cool',
    ['#F3FAF9', '#CBE9E3', '#88C9CA', '#4F9DB7', '#416E9F', '#3F3B79'])


def axes(fig, x, y, width, height):
    return fig.add_axes([x/W, y/H, width/W, height/H])


def text(fig, x, y, value, **kwargs):
    return fig.text(x/W, y/H, value, **kwargs)


def heading(fig, x, y, letter, value):
    text(fig, x, y, letter, fontsize=10, fontweight='bold', va='bottom')
    text(fig, x+4.6, y+.1, value, fontsize=7.9, va='bottom')


def atom(ax, xy, radius, rgba, z, layer):
    # Node importance remains the fill. Element identity has a separate channel.
    base.matte_sphere(ax, xy, radius, rgba, layer)
    ax.add_patch(Circle(xy, radius, facecolor='none', edgecolor=ELEMENT_COLORS[z],
                        lw=.70 if z > 8 else .78, zorder=layer+.009))


def draw_structure(ax, r, prepared, nn, en, lim):
    atoms, displayed, pairs, top = prepared
    projection = structure.basis()
    p = displayed.positions @ projection
    roles = np.asarray(r['roles'])
    nodes = np.abs(r['node_signed_eV'])
    events, shown = [], []
    ads = np.flatnonzero(roles < 2)
    for k, i in enumerate(ads):
        for j in ads[k+1:]:
            v = find_mic(displayed.positions[j]-displayed.positions[i], displayed.cell, displayed.pbc)[0]
            if np.linalg.norm(v) < 1.18*(covalent_radii[atoms.numbers[i]]+covalent_radii[atoms.numbers[j]]):
                q = np.array([displayed.positions[i], displayed.positions[i]+v]) @ projection
                events.append((q[:, 2].mean(), 'line', {'q': q, 'width': .4, 'color': '#69737B'}))
    for (i, j), value in top:
        vector = find_mic(displayed.positions[j]-displayed.positions[i], displayed.cell, displayed.pbc)[0]
        segments = []
        for start, end in [(displayed.positions[i], displayed.positions[i]+vector),
                           (displayed.positions[j]-vector, displayed.positions[j])]:
            q = np.array([start, end]) @ projection
            if any(np.allclose(q, old, atol=1e-6) for old in segments):
                continue
            segments.append(q)
            v = q[1]-q[0]
            dist = np.linalg.norm(v)
            if dist < 1e-8:
                continue
            left = min(.35*dist, structure.radius(atoms.numbers[i])*.83)
            right = min(.35*dist, structure.radius(atoms.numbers[j])*.83)
            q = np.array([q[0]+v/dist*left, q[1]-v/dist*right])
            score = float(en(value))
            events.append((q[:, 2].mean()+.05, 'line',
                           {'q': q, 'width': .45+1.75*score, 'color': structure.EDGE_CMAP(score)}))
        shown.append({'pair': [i, j], 'pair_absolute_IG_eV': value})
    events.extend((p[i, 2], 'atom', {'index': i}) for i in range(len(atoms)))
    for rank, (_, kind, args) in enumerate(sorted(events, key=lambda event: event[0])):
        layer = rank*.02
        if kind == 'atom':
            i = args['index']
            z = int(atoms.numbers[i])
            atom(ax, p[i, :2], structure.radius(z), NODE_CMAP(nn(nodes[i])), z, layer)
        else:
            q = args['q']
            ax.plot(q[:, 0], q[:, 1], color=args['color'], lw=args['width'],
                    zorder=layer, solid_capstyle='round')
    ax.set_xlim(*lim[0])
    ax.set_ylim(*lim[1])
    ax.set_aspect('equal')
    ax.axis('off')
    assert len(ax.texts) == 0, 'No element letters should be embedded in atom spheres'
    return shown


def structures(fig, records):
    lookup = {(r['surface'], r['state']): r for r in records}
    prepared = {key: structure.prepare(r) for key, r in lookup.items()}
    nmax = max(max(np.abs(r['node_signed_eV'])) for r in records)
    emax = max(max(p[2].values()) for p in prepared.values())
    nn, en = PowerNorm(.22, 0, nmax), PowerNorm(.32, 0, emax)
    grid = fig.add_gridspec(3, 7, left=12/W, right=182/W,
                            bottom=123/H, top=200/H, wspace=.01, hspace=.025)
    shown = []
    for row, surface in enumerate(structure.SURFACES):
        points = np.concatenate([prepared[surface, st][1].positions @ structure.basis()
                                 for st in structure.STATES])
        lo, hi = points.min(0)-1.05, points.max(0)+1.10
        lim = [(lo[0], hi[0]), (lo[1], hi[1])]
        for col, state in enumerate(structure.STATES):
            ax = fig.add_subplot(grid[row, col])
            messages = draw_structure(ax, lookup[surface, state], prepared[surface, state], nn, en, lim)
            if row == 0:
                ax.set_title(structure.TITLES[col], fontsize=8.4, pad=7)
            if col == 0:
                ax.text(-.33, .5, structure.SURFACE_LABELS[row], transform=ax.transAxes,
                        rotation=90, ha='center', va='center', fontsize=8.1)
                ax.text(-.33, 1.01, chr(97+row), transform=ax.transAxes,
                        ha='center', va='bottom', fontsize=10, fontweight='bold')
            shown.append({'surface': surface, 'state': state, 'shown_pairs': messages,
                          'geometry_limits': lim})
    handles = [Line2D([0], [0], marker='o', ls='', mfc='white',
                      mec=ELEMENT_COLORS[z], mew=1.15, ms=5.8,
                      label=chemical_symbols[z]) for z in ELEMENT_ORDER]
    text(fig, 16, 120.3, 'Element (outline)', ha='left', va='center', fontsize=7.2)
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(.61, 120.3/H),
               ncol=10, frameon=False, fontsize=7.2, handlelength=.9,
               handletextpad=.35, columnspacing=.8, borderaxespad=0)
    for x, norm, cmap, ticks, labels, name in [
        (25, nn, NODE_CMAP, [0, .001, .01, .1, nmax],
         ['0', '0.001', '0.01', '0.1', f'{nmax:.3g}'], 'Node |IG| (sphere fill, eV)'),
        (114, en, structure.EDGE_CMAP, [0, .001, .01, emax],
         ['0', '0.001', '0.01', f'{emax:.3g}'], 'Message-pair |IG| (line, eV)'),
    ]:
        ca = axes(fig, x, 113.0, 54, 1.6)
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ca,
                          orientation='horizontal')
        cb.set_ticks(ticks, labels=labels)
        cb.ax.tick_params(labelsize=6.8, pad=1, length=2)
        cb.set_label(name, fontsize=7.2, labelpad=2)
        cb.outline.set_linewidth(.5)
    return {'structures': shown, 'node_max_eV': nmax, 'edge_max_eV': emax,
            'node_gamma': .22, 'edge_gamma': .32,
            'element_encoding': 'Outline only; sphere fill remains absolute node IG',
            'element_colors': {chemical_symbols[z]: ELEMENT_COLORS[z] for z in ELEMENT_ORDER},
            'letters_inside_spheres': False, 'camera_preserved': True}


def middle(fig, records, data):
    # Reuse the previous statistics and chart implementation; move the whole
    # middle block up relative to the new single-row bottom panels.
    original_axes, original_title = base.ax_mm, base.title
    base.ax_mm = lambda fig, x, y, width, height: axes(fig, x, y-12, width, height)
    base.title = lambda fig, x, y, letter, value: heading(fig, x, y-12, letter, value)
    base.SHARE_CMAP = COOL_SHARE_CMAP
    try:
        roles = base.role_raincloud(fig, data)
        matrix = base.state_matrix(fig, records)
    finally:
        base.ax_mm, base.title = original_axes, original_title
    return roles, matrix


def four_masking_panels(fig, data):
    lefts = [14.5, 59., 103.5, 148.]
    result, positions = {}, []
    for col, (kind, contrast, name) in enumerate([
        ('node', False, 'Node response'), ('node', True, 'Node contrast'),
        ('edge', False, 'Edge response'), ('edge', True, 'Edge contrast'),
    ]):
        left = lefts[col]
        heading(fig, left-11.5, 40.0, chr(102+col), name)
        ax = axes(fig, left, 16.0, 32., 22.)
        if not contrast:
            for order, color, ls, marker, _ in base.CURVES:
                rows = sorted([r for r in data['fidelity_curve_metrics']
                               if r['kind'] == kind and r['order'] == order and r['fraction'] <= .5],
                              key=lambda r: r['fraction'])
                xx = np.array([r['fraction']*100 for r in rows])
                ax.fill_between(xx, [r['lo'] for r in rows], [r['hi'] for r in rows],
                                color=color, alpha=.11 if order != 'low' else .06, lw=0)
                ax.plot(xx, [r['mean'] for r in rows], color=color, ls=ls, lw=1.1,
                        marker=marker, ms=2.1,
                        mfc='white' if order == 'matched_random' else color, mew=.5)
            ax.set_ylim(-.018, .88)
            ax.set_yticks([0, .4, .8])
            ax.set_ylabel('Norm. |ΔE|', labelpad=3)
        else:
            rows = [base.paired_difference(data, kind, f) for f in [0, .05, .1, .25, .5]]
            xx = np.array([r['fraction']*100 for r in rows])
            ax.axhline(0, color=base.INK, lw=.55, ls=(0, (3, 3)))
            ax.fill_between(xx, [r['lo'] for r in rows], [r['hi'] for r in rows],
                            color=base.CURVES[0][1], alpha=.13, lw=0)
            ax.plot(xx, [r['mean'] for r in rows], color=base.CURVES[0][1],
                    lw=1.1, marker='o', ms=2.3, mew=0)
            ax.set_ylim(-.035, .30)
            ax.set_yticks([0, .1, .2, .3])
            ax.set_ylabel('High − random', labelpad=3)
            rr = data['fidelity_metrics'][kind]
            ax.text(.98, .97, f'ΔAUC {rr["mean"]:.3f}\n95% CI [{rr["lo"]:.3f}, {rr["hi"]:.3f}]',
                    transform=ax.transAxes, fontsize=5.9, ha='right', va='top',
                    linespacing=1.35, color=base.INK)
            result[kind] = {'paired_difference_curve': rows, 'AUC': rr,
                            'response_definition': '|E_mask-E_full| / sum(abs(IG))',
                            'difference_definition': 'High importance minus matched random'}
        ax.set_xlim(0, 50)
        ax.set_xticks([0, 25, 50])
        ax.set_xlabel('Masked (%)', labelpad=2)
        ax.tick_params(labelsize=6.8)
        positions.append({'letter': chr(102+col), 'name': name,
                          'axis_mm': [left, 16., 32., 22.]})
    handles = [Line2D([0], [0], color=color, ls=ls, marker=marker, ms=3,
                      lw=1.2, label=label) for _, color, ls, marker, label in base.CURVES]
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(.53, 3.0/H),
               ncol=3, frameon=False, fontsize=7.3, handlelength=2.4,
               columnspacing=2., handletextpad=.5, borderaxespad=0)
    return result, positions


def main():
    base.style()
    base.W, base.H = W, H
    raw = base.read(base.INPUTS['attributions'])
    data = base.read(base.INPUTS['statistics'])
    hashes = {key: base.sha(path) for key, path in base.INPUTS.items()}
    assert len(raw['records']) == 21
    assert all(r['node_completeness_pass'] and r['edge']['completeness_pass'] for r in raw['records'])
    OUT.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(W/25.4, H/25.4), facecolor='white')
    geom = structures(fig, raw['records'])
    roles, matrix = middle(fig, raw['records'], data)
    fidelity, positions = four_masking_panels(fig, data)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = [ax.get_tightbbox(renderer).extents.tolist() for ax in fig.axes]
    bounds += [artist.get_window_extent(renderer).extents.tolist() for artist in [*fig.texts, *fig.legends]]
    width, height = fig.bbox.width, fig.bbox.height
    inside = all(b[0] >= -1 and b[1] >= -1 and b[2] <= width+1 and b[3] <= height+1 for b in bounds)
    paths = {}
    for ext in ['pdf', 'svg', 'png']:
        path = OUT/('LOCAL_CENTER_IMPORTANCE_V3.'+ext)
        fig.savefig(path, dpi=600, facecolor='white')
        paths[ext] = str(path)
    plt.close(fig)
    assert hashes == {key: base.sha(path) for key, path in base.INPUTS.items()}
    source = {'page_mm': [W, H], 'output_files': paths,
        'inputs': {key: {'path': str(path), 'sha256': hashes[key]} for key, path in base.INPUTS.items()},
        'provenance': raw['provenance'], 'selection': raw['selection_rule'],
        'structures': geom, 'role_enrichment': roles, 'state_matrix': matrix,
        'state_palette': {'colors': ['#F3FAF9', '#CBE9E3', '#88C9CA', '#4F9DB7', '#416E9F', '#3F3B79'],
                          'normalization': 'Linear, 0-100 percent'},
        'masking_tracks': fidelity, 'masking_axis_positions': positions,
        'new_training': False, 'new_inference': False,
        'legend_contract': {'sphere_fill': 'Absolute conditional node IG, shared non-linear warm scale',
                            'sphere_outline': 'Chemical element, categorical colors in separate legend',
                            'blue_lines': 'Absolute directed-message IG summed over both directions',
                            'matrix_cells': 'Within-structure absolute node IG share, linear cool scale'},
        'scope': {'statistics': '31 coadsorption endpoints / 19 surfaces / 18 families',
                  'state_comparison': '21 structures / 3 surfaces / 7 states; descriptive only'},
        'claim': 'Model-output dependence, not physical atomic energy or isolated retraining benefit'}
    base.write(OUT/'FIGURE_SOURCE_DATA.json', source)
    base.write(OUT/'QA_REPORT.json', {'input_hashes_unchanged': True, 'IG_complete': '21/21',
        'all_axes_titles_legends_within_page': inside, 'bounds_pixels': bounds,
        'page_pixels': [width, height], 'matrix_cells': len(matrix),
        'all_masking_plots_same_row': len({p['axis_mm'][1] for p in positions}) == 1,
        'element_labels_inside_atoms': False, 'element_color_channel': 'Outline only',
        'visual_review': 'PENDING', 'output_files': paths})
    print('IMPORTANCE_V3_COMPLETE', paths['pdf'], flush=True)


if __name__ == '__main__':
    main()
