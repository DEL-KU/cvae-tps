"""One compact plot of k and cp trajectory errors for each held-out target.

Run: python scripts/plot_donor_holdout.py
Reads saved results; does not refit curves or repeat donor selection.
"""

import hashlib
import json
from cvae_tps.paths import ROOT

import argparse
from pathlib import Path

import numpy as np

from cvae_tps.plotting import plt, save_figure, legend_above

NAMES = {
    'myers2000_aetb12': 'AETB-12', 'myers2000_aetb8': 'AETB-8',
    'myers2000_cerrachrome': 'Cerrachrome', 'myers2000_li900': 'LI-900',
    'myers2000_qfelt6_tabi': 'Q-felt', 'myers2000_rcg': 'RCG',
    'myers2000_saffil': 'Saffil', 'myers2000_tufi': 'TUFI',
    'williams1992_li2200': 'LI-2200', 'jardin2020_42crmo4': '42CrMo4',
    'myers2000_in617': 'IN617', 'williams1992_al2024': 'Al-2024',
    'williams1992_al2219': 'Al-2219', 'hanemann2025_pekk_a': 'PEKK-A',
    'stegelmann2018_ultem_1000': 'ULTEM 1000',
    'stegelmann2018_ultem_9075': 'ULTEM 9075',
    'stegelmann2018_ultem_crs_5001': 'ULTEM CRS 5001',
    'myers2000_rtv': 'RTV', 'ohlhorst1997_boeing_rohr_t300_hybrid': 'Boeing/Rohr',
    'ohlhorst1997_larc7a': 'LaRC-7A', 'ohlhorst1997_larc7c': 'LaRC-7C',
}
CAPTION = (
    r'\caption{Held-out relative RMS errors for conductivity and heat-capacity '
    r'reconstruction using anchor-normalized trajectory weighting.}' '\n'
    r'\label{fig:holdout_reconstruction}' '\n'
)


def main():
    from cvae_tps.paths import output_directory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT / "artifacts/materials/transfer_validation.json")
    args = parser.parse_args()
    output = output_directory(args.output, "materials/donor_holdout")
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    report_bytes = args.report.read_bytes()
    report = json.loads(report_bytes)
    for name, filename in [('database', 'properties_thermal_nonablative.json'),
                           ('manifest', 'material_model_manifest.json')]:
        digest = hashlib.sha256((ROOT/'data'/filename).read_bytes()).hexdigest()
        if report['provenance'][name+'_sha256'] != digest:
            raise ValueError('Source inputs changed; regenerate the five-family audit')
    rows = [r for r in report['results'] if r['status'] == 'evaluated']
    if len({(r['model_id'], r['property']) for r in rows}) != len(rows):
        raise ValueError('Expected exactly one selected result per material and property')
    # Sort by manifest family, preserving source order within each family.
    material_family = {r['model_id']: r['family_id'] for r in rows}
    materials = sorted(material_family, key=material_family.get)
    positions = {key: i for i, key in enumerate(materials)}
    plotted = []
    fig, ax = plt.subplots(figsize=(7, 7))
    for prop, color, marker, offset, symbol in [
        ('k', '#0072B2', 's', -.17, r'$k$'),
        ('cp', '#D55E00', 'o', .17, r'$c_p$'),
    ]:
        subset = [r for r in rows if r['property'] == prop]
        errors = np.array([r['held_out_errors']['relative_rmse_percent'] for r in subset])
        if not len(errors) or not np.isfinite(errors).all() or np.any(errors < 0) or max(errors) > 60:
            raise ValueError('Review plotted data and axis limits')
        y = [positions[r['model_id']]+offset for r in subset]
        ax.scatter(errors, y, s=16, marker=marker,
                   facecolors=color if prop == 'k' else 'white', edgecolors=color,
                   linewidths=.9, zorder=3,
                   label=f'{symbol} ($n={len(subset)}$): median {np.median(errors):.2f}\\%')
        for r, error in zip(subset, errors):
            plotted.append(dict(property=prop, model_id=r['model_id'], family=r['family_id'],
                                transfer_RMS_percent=float(error), n_held_out=r['n_held_out']))
    for family in sorted(set(material_family.values())):
        y = [positions[key] for key in materials if material_family[key] == family]
        ax.text(1.035, np.mean(y), family, transform=ax.get_yaxis_transform(),
                ha='left', va='center', color='.35')
        if min(y) > 0:
            ax.axhline(min(y)-.5, color='.82', lw=.65, zorder=0)
    ax.set(ylim=(len(materials)-.4, -.6), xlim=(-1, 60), xticks=range(0, 61, 15),
           xlabel=r'Held-out relative RMS error (\%)',
           yticks=range(len(materials)), yticklabels=[NAMES[key] for key in materials])
    ax.grid(axis='x', zorder=0)
    ax.tick_params(direction='out', length=3, width=.65)
    ax.tick_params(axis='y', length=0, pad=4)
    legend_above(ax, ax.get_legend_handles_labels()[0], ncols=1)
    paths = save_figure(fig, figures/'holdout_reconstruction')
    fig.savefig(figures / "holdout_reconstruction.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    (output/'holdout_caption.tex').write_text(CAPTION, encoding='utf-8')
    (output/'holdout_figure_data.json').write_text(json.dumps(dict(
        source_report_sha256=hashlib.sha256(report_bytes).hexdigest(),
        protocol='alternating', grouping='five_families', distance_mode='anchor_normalized', points=plotted), indent=2)+'\n', encoding='utf-8')
    print('Plotted', len(plotted), 'material-property errors in one axes:', *paths, sep='\n')


if __name__ == '__main__':
    main()
