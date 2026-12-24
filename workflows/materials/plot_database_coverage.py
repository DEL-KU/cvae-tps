"""Temperature coverage of the 58-material database.

Run from the repository root: python -m workflows.materials.plot_database_coverage
Coverage uses existing thermal-property evidence without filling missing values.
"""

import argparse
import os
from cvae_tps.paths import ROOT

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from cvae_tps.plotting import ASHBY_STYLE, plt, save_figure, legend_above  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

COLORS = ASHBY_STYLE["family_colors"]
PROPERTIES = {'k', 'k_eff', 'cp', 'rho', 'specific_enthalpy', 'thermal_diffusivity'}



def collect_records(database):
    """Use stored SI conversions once; keep source states and branches separate."""
    records = []
    for source in database['series']:
        if source['property'] not in PROPERTIES:
            continue
        record = dict(source)
        record['id'] = source['series_id']
        record['kind'] = 'table'
        record['temperature_K'] = np.asarray(source['temperature_C']) + 273.15
        record['plot_property'] = 'k' if source['property'] == 'k_eff' else source['property']
        # Some legacy effective-k series are stored under k, not k_eff.
        record['effective_k'] = record['plot_property'] == 'k' and (
            source['property'] == 'k_eff' or 'effective' in source['definition'].lower())
        records.append(record)

    for source in database['equations']:
        # Ti64's published fit duplicates its already included tabulated data.
        if 'coefficients_ascending' not in source:
            continue
        record = dict(source)
        record['id'] = source['equation_id']
        record['kind'] = 'equation'
        record['plot_property'] = source['property']
        lo, hi = np.asarray(source['valid_temperature_range_C']) + 273.15
        record['temperature_K'] = np.linspace(lo, hi, 160)
        record['values'] = np.polynomial.polynomial.polyval(
            record['temperature_K'], source['coefficients_ascending'])
        records.append(record)

    for source in database['constants']:
        if source['property'] not in {'rho', 'cp'}:
            continue
        record = dict(source)
        record.update(id=source['constant_id'], kind='constant',
                      plot_property=source['property'], values=[source['value']])
        record['temperature_K'] = ([] if source['temperature_C'] is None
                                   else [source['temperature_C'] + 273.15])
        # Nomex's constant cp has a documented engineering-model interval.
        if source['property'] == 'cp' and source['temperature_C'] is None:
            model = next(m for m in database['material_models']
                         if m['properties']['cp']['id'] == source['constant_id'])
            record['temperature_K'] = np.asarray(model['model_temperature_range_C']) + 273.15
            record['values'] = [source['value'], source['value']]
            record['kind'] = 'constant_model'
        records.append(record)
    return records


def merged_intervals(intervals):
    result = []
    for lo, hi in sorted(intervals):
        if result and lo <= result[-1][1]:
            result[-1][1] = max(result[-1][1], hi)
        else:
            result.append([float(lo), float(hi)])
    return result


def material_intervals(records):
    spans = defaultdict(list)
    for r in records:
        if len(r['temperature_K']):
            spans[r['material']].append([min(r['temperature_K']), max(r['temperature_K'])])
    return {name: merged_intervals(intervals) for name, intervals in spans.items()}


def coverage_figure(database, spans, limit):
    """Five family rows; individual spans reveal the evidence behind each union."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    family_names = []
    for i, (family, color) in enumerate(COLORS.items()):
        names = sorted(r['material'] for r in database['coverage_audit']
                       if r['family_id'] == family)
        union = merged_intervals([span for name in names for span in spans[name]])
        for lo, hi in union:
            ax.barh(i, hi-lo, left=lo, height=.72, color=color, alpha=.12)
        # One small row per material: multiple disconnected intervals stay separate.
        for y, name in zip(np.linspace(i-.30, i+.30, len(names)), names):
            for lo, hi in spans[name]:
                ax.plot([lo, hi], [y, y], color=color, lw=.65, solid_capstyle='butt')
        label = database['material_families'][family]['name']
        label = label.replace(' and ', ' and\n').replace('Polymer-matrix composites',
                                                                 'Polymer-matrix\ncomposites')
        family_names.append(label + f' ({len(names)})')
    ax.set(yticks=range(5), yticklabels=family_names, ylim=(4.6, -.6),
           xlim=(0, limit), xlabel=r'Temperature, $T$ [K]')
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x')
    for side in ['top', 'right', 'left']:
        ax.spines[side].set_visible(False)
    legend_above(ax, [Line2D([], [], color='#666666', lw=.8,
                              label='Individual material'),
                       Patch(facecolor='#666666', alpha=.12, label='Family union')])
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path)
    from cvae_tps.paths import output_directory

    args = parser.parse_args()
    args.output_dir = output_directory(args.output_dir, "materials/database")
    output = args.output_dir
    args.output_dir = output / "figures"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source = ROOT/'data/properties_thermal_nonablative.json'
    database = json.loads(source.read_text(encoding='utf-8'))
    records = collect_records(database)
    converted = {ref['id'] for r in records if r['kind'] == 'table'
                 for ref in r.get('derived_from', [])
                 if ref['collection'] == 'series'}
    # Every omitted molar/normalized/volume series has a plotted SI conversion.
    assert all(r['series_id'] in converted for r in database['series']
               if r['property'] not in PROPERTIES)
    expected = {r['material'] for r in database['coverage_audit']}
    assert len(expected) == 58
    assert {r['material'] for r in records} == expected
    spans = material_intervals(records)
    assert set(spans) == expected
    for r in records:
        t, v = r['temperature_K'], r['values']
        assert not len(t) or len(t) == len(v), r['id']
        assert np.all(np.isfinite(v)) and np.all(np.isfinite(t)), r['id']
        if r['plot_property'] != 'specific_enthalpy':
            assert np.all(np.asarray(v) > 0), r['id']
    limit = 500 * np.ceil(max(hi for intervals in spans.values() for lo,hi in intervals)/500)
    fig = coverage_figure(database, spans, limit)
    save_figure(fig, args.output_dir/'database_temperature_coverage')
    fig.savefig(args.output_dir / 'database_temperature_coverage.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    property_materials = {prop: {r['material'] for r in records if r['plot_property'] == prop}
                          for prop in ('k', 'cp', 'specific_enthalpy', 'rho')}
    assert len(property_materials['k']) == 44
    assert len(property_materials['cp'] | property_materials['specific_enthalpy']) == 42
    assert len(property_materials['rho']) == 44
    report = {
        'source':str(source.relative_to(ROOT)), 'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'material_count':len(expected), 'family_counts':dict(Counter(r['family_id'] for r in database['coverage_audit'])),
        'material_intervals_K':spans,
        'property_counts':{'k':44, 'cp_or_h':42, 'rho':44},
        'caption':'Temperature coverage of existing thermal-property evidence for all 58 named materials. Each thin line represents one material; shading gives the family union. Intervals span the recorded temperatures of individual series or published model domains, with gaps between records preserved. Coverage of any property is sufficient; these are neither complete-property nor service-temperature ranges. Constants without a specified temperature do not extend coverage.',
        'exclusions':'Molar cp, cp/T^3 and specific volume are represented by their stored SI cp and density conversions, without duplicate plotting. The Ti64 equation duplicates stored observations and is omitted. Exposure/time series and surface emissivity are outside the thermal-coverage scope.',
        'plotted_records':[{'id':r['id'],'material':r['material'],'family':r['family_id'],
                            'property':r['plot_property'],'kind':r['kind'],
                            'source_id':r['source_id'],'origin':r.get('origin'),
                            'condition':r.get('condition'), 'direction':r.get('direction'),
                            'effective_k':r.get('effective_k',False)} for r in records],
    }
    report["source"] = Path(os.path.relpath(source, output)).as_posix()
    report["figures"] = [path.relative_to(output).as_posix() for path in sorted(args.output_dir.iterdir())]
    (output/'database_index.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Verified: Coverage includes all 58 materials; property counts are 44/42/44.')
    print('Output:',args.output_dir)


if __name__ == '__main__':
    main()
