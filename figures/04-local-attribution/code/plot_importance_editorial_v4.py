"""Layout-only revision: quantitative panels first, structural rows last."""
import json
from math import isclose

from matplotlib.transforms import blended_transform_factory
import plot_importance_editorial_v3 as previous

base = previous.base
plt = previous.plt
OUT = base.ROOT/'rendered'
W, H = 242., 220.
PANEL_MAP = {'a': 'g', 'b': 'h', 'c': 'i', 'd': 'a', 'e': 'b',
             'f': 'c', 'g': 'd', 'h': 'e', 'i': 'f'}


def block(fig, draw, shift_mm, mapping, legend_anchor=None, *, x_scale=1., y_scale=1.):
    """Reposition an existing artist block in figure coordinates."""
    counts = (len(fig.axes), len(fig.texts), len(fig.legends))
    result = draw()
    axes = fig.axes[counts[0]:]
    texts = fig.texts[counts[1]:]
    legends = fig.legends[counts[2]:]
    for ax in axes:
        rect = ax.get_position(original=True)
        ax.set_position([rect.x0*x_scale, rect.y0*y_scale+shift_mm/H,
                         rect.width*x_scale, rect.height*y_scale], which='both')
        for artist in ax.texts:
            if artist.get_fontweight() == 'bold' and artist.get_text() in mapping:
                artist.set_text(mapping[artist.get_text()])
    for artist in texts:
        x, y = artist.get_position()
        artist.set_position((x*x_scale, y*y_scale+shift_mm/H))
        if artist.get_fontweight() == 'bold' and artist.get_text() in mapping:
            artist.set_text(mapping[artist.get_text()])
    if legends:
        assert len(legends) == 1 and legend_anchor is not None
        x, y_mm = legend_anchor
        legends[0].set_bbox_to_anchor((x, (y_mm*y_scale+shift_mm)/H), transform=fig.transFigure)
    return result, axes, texts


def same_payload(actual, expected):
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            same_payload(value, expected[key]) for key, value in actual.items())
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(
            same_payload(x, y) for x, y in zip(actual, expected))
    if isinstance(actual, float) and isinstance(expected, float):
        return isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)
    return actual == expected


def main():
    base.style()
    base.W, base.H = W, H
    previous.W, previous.H = W, H
    raw = base.read(base.INPUTS['attributions'])
    data = base.read(base.INPUTS['statistics'])
    old_source = base.read(base.ROOT/'plot-data/layout-reference.json')
    hashes = {key: base.sha(path) for key, path in base.INPUTS.items()}
    assert len(raw['records']) == 21
    assert all(r['node_completeness_pass'] and r['edge']['completeness_pass'] for r in raw['records'])
    OUT.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(W/25.4, H/25.4), facecolor='white')

    # Align the upper headings and extend the enrichment and heatmap axes
    # down alongside the four stacked masking plots.
    (roles, matrix), summary_axes, summary_titles = block(
        fig, lambda: previous.middle(fig, raw['records'], data),
        212. - 102.5 * 1.9, {'d': 'a', 'e': 'b'}, y_scale=1.9)
    role_axis, matrix_axis, colorbar_axis = summary_axes
    rect = role_axis.get_position()
    role_axis.set_position([rect.x0, rect.y0, rect.width - 9./W, rect.height])
    role_axis.set_xlim(-6., 8.1)
    for label in role_axis.texts:
        label.set_x(7.9)
    for ax in (matrix_axis, colorbar_axis):
        rect = ax.get_position()
        ax.set_position([rect.x0 - 9./W, rect.y0, rect.width, rect.height])
    for heading in summary_titles[2:]:
        x, y = heading.get_position()
        heading.set_position((x - 9./W, y))
    (fidelity, positions), masking_axes, masking_texts = block(
        fig, lambda: previous.four_masking_panels(fig, data), 0.,
        {'f': 'c', 'g': 'd', 'h': 'e', 'i': 'f'}, (239./W, 108.))
    legend = fig.legends[-1]
    handles = legend.get_lines()
    labels = [label.get_text() for label in legend.get_texts()]
    legend.remove()
    masking_axes[0].legend(handles, labels, loc="lower right",
                           bbox_to_anchor=(.99, .06), frameon=False,
                           fontsize=5.8, handlelength=1.8, labelspacing=.25)
    for index, (ax, entry) in enumerate(zip(masking_axes, positions)):
        heading_y = 212. - 25.5 * index
        rect = [189., heading_y - 18.5, 47., 14.5]
        ax.set_position([rect[0]/W, rect[1]/H, rect[2]/W, rect[3]/H])
        letter, title = masking_texts[2*index:2*index+2]
        letter.set_position((174.5/W, heading_y/H))
        title.set_position((182.1/W, (heading_y+.1)/H))
        entry.update(letter=PANEL_MAP[entry['letter']], axis_mm=rect)
    for ax in masking_axes[:-1]:
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelbottom=False)
    geom, structure_axes, _ = block(
        fig, lambda: previous.structures(fig, raw['records']), -104.,
        {'a': 'g', 'b': 'h', 'c': 'i'}, (.61, 120.3), x_scale=W/183.)

    element_heading = next(label for label in fig.texts
                           if label.get_text() == "Element (outline)")
    element_heading.set_position((49./W, 16./H))
    element_heading.set_ha("center")
    fig.legends[-1].set_bbox_to_anchor((49./W, 9.5/H))
    for ax, left in zip(structure_axes[-2:], (103., 175.)):
        ax.set_position([left/W, 12./H, 58./W, 1.6/H])
    for ax in structure_axes[::7]:
        for label in ax.texts:
            label.set_transform(blended_transform_factory(fig.transFigure, ax.transAxes))
            label.set_x((4.5 if label.get_fontweight() == "bold" else 9.)/W)

    # Ensure that reordering has not modified any scientific values or geometry.
    numerical_payload = {'structures': geom, 'role_enrichment': roles,
                         'state_matrix': matrix, 'masking_tracks': fidelity}
    for key, value in numerical_payload.items():
        assert same_payload(json.loads(json.dumps(value)), old_source[key]), f'Layout-only revision changed {key}'
    for label in fig.texts:
        label.set_fontsize(label.get_fontsize() * 1.63)
    for ax in fig.axes:
        labels = [ax.title, ax.xaxis.label, ax.yaxis.label, *ax.texts,
                  *ax.get_xticklabels(), *ax.get_yticklabels()]
        for label in labels:
            label.set_fontsize(label.get_fontsize() * 1.51)
    for legend in [masking_axes[0].get_legend(), *fig.legends]:
        for label in legend.get_texts():
            label.set_fontsize(label.get_fontsize() * 1.63)
    for ax in masking_axes:
        ax.yaxis.label.set_fontsize(9.0)
    masking_axes[0].get_legend().set_bbox_to_anchor((.99, .035))
    for label in masking_axes[0].get_legend().get_texts():
        label.set_fontsize(8.0)
    structure_axes[-2].tick_params(axis="x", labelsize=9)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = [ax.get_tightbbox(renderer).extents.tolist() for ax in fig.axes]
    bounds += [artist.get_window_extent(renderer).extents.tolist()
               for artist in [*fig.texts, *fig.legends]]
    width, height = fig.bbox.width, fig.bbox.height
    inside = all(b[0] >= -1 and b[1] >= -1 and b[2] <= width+1 and b[3] <= height+1 for b in bounds)
    assert inside, 'A plot label extends beyond the new page'
    letters = []
    for artist in [*fig.texts, *[t for ax in fig.axes for t in ax.texts]]:
        if artist.get_fontweight() == 'bold' and artist.get_text() in 'abcdefghi':
            bb = artist.get_window_extent(renderer)
            letters.append({'letter': artist.get_text(), 'xy_mm': [bb.x0*W/width, bb.y0*H/height]})
    upper = sorted(letters[:6], key=lambda item: (round(item['xy_mm'][0], 1), -item['xy_mm'][1]))
    ordered = upper + sorted(letters[6:], key=lambda item: -item['xy_mm'][1])
    assert ''.join(item['letter'] for item in ordered) == 'abcdefghi', ordered
    assert max(ax.get_position().y1 for ax in structure_axes) < min(
        ax.get_position().y0 for ax in masking_axes)

    paths = {}
    for ext in ['pdf', 'svg', 'png']:
        path = OUT/('LOCAL_CENTER_IMPORTANCE_STACKED.'+ext)
        fig.savefig(path, dpi=600, facecolor='white')
        paths[ext] = str(path)
    plt.close(fig)
    assert hashes == {key: base.sha(path) for key, path in base.INPUTS.items()}
    source = dict(old_source)
    source.update({'page_mm': [W, H], 'output_files': paths, **numerical_payload,
        'masking_axis_positions': positions, 'panel_renumbering_old_to_new': PANEL_MAP,
        'panel_reading_order': [item['letter'] for item in ordered],
        'layout_change': 'Quantitative a-b; masking c-f stacked to the right; structural g-i at bottom',
        'layout_only': True, 'previous_version_preserved': True})
    base.write(OUT/'FIGURE_SOURCE_DATA.json', source)
    base.write(OUT/'QA_REPORT.json', {
        'input_hashes_unchanged': True, 'scientific_payload_matches_v3_within_tolerance': True,
        'IG_complete': '21/21', 'all_axes_titles_legends_within_page': inside,
        'bounds_pixels': bounds, 'page_pixels': [width, height],
        'matrix_cells': len(matrix), 'masking_plots_stacked': True,
        'all_structural_rows_below_quantitative_panels': True,
        'panel_reading_order': [item['letter'] for item in ordered],
        'panel_positions': ordered, 'element_labels_inside_atoms': False,
        'element_color_channel': 'Outline only', 
        'output_files': paths})
    print('IMPORTANCE_V4_COMPLETE', paths['pdf'], flush=True)


if __name__ == '__main__':
    main()
