"""Reproduce the anchor-normalized k/cp holdout experiment."""

import csv
import hashlib
from cvae_tps.paths import ROOT

from html import escape
import json
import argparse
from pathlib import Path


import jax
import numpy as np
from cvae_tps.material_models.response_groups import FAMILIES
from cvae_tps.material_models.manifest import resolve_manifest
from cvae_tps.material_models.transfer import DEFAULT_BANDWIDTH
from cvae_tps.material_models.transfer_validation import validate_transfers

NOTES = (
    'The 25 complete source models supply five family donor pools. Each target is excluded from its pool. '
    'Alternating target-property observations within common support are retained; the remaining points are scored. '
    'Available auxiliary trajectories also inform weights. Each comparison trajectory is divided by its own value '
    'at the target anchor temperature. Squared log ratios are averaged over temperatures, then equally over properties. '
    'Density and properties available only at the anchor are excluded. With no shape information, weights are uniform. '
    'Conductivity derived from caloric assumptions is excluded when reconstructing heat capacity. '
    'The bandwidth is fixed at 0.1. The target fitted curve and hidden values never enter prediction. '
    'These are source-table reconstruction tests, not independent experimental validation. Shared engineering and '
    'caloric data limit independence; broad family membership does not establish equivalent material states or service suitability. '
    'The method was developed using this dataset; this is not an untouched external test. '
    'The raw database is unchanged, and the 58-material database has not been completed by augmentation.'
)


def load_inputs(library_path=ROOT / "artifacts/materials/donor_library.json"):
    """Read the unchanged source inputs and verify donor-library provenance."""
    raw = {name: path.read_bytes() for name, path in {
        'library': library_path,
        'manifest': ROOT/'data/material_model_manifest.json',
        'database': ROOT/'data/properties_thermal_nonablative.json',
    }.items()}
    library, manifest = json.loads(raw['library']), json.loads(raw['manifest'])
    hashes = {name+'_sha256': hashlib.sha256(value).hexdigest() for name, value in raw.items()}
    if any(library[name+'_sha256'] != hashes[name+'_sha256'] for name in ('manifest', 'database')):
        raise ValueError('Regenerate the donor library: input hashes differ')
    manifest = resolve_manifest(manifest, raw['database'])
    return manifest, library, {**hashes, 'source_registry': library['source_registry']}


def write_report(report, output):
    output.mkdir(parents=True, exist_ok=True)
    (output/'transfer_validation.json').write_text(
        json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    rows, points = [], []
    for r in report['results']:
        row = dict(property=r['property'], family=r['family_id'], material=r['material'],
                   model_id=r['model_id'], status=r['status'], donors=len(r['donor_ids']),
                   observed='', hidden='', Tmin_K='', Tmax_K='', anchor_K='', anchor_value='',
                   RMS_percent='', max_percent='', weights='', notes=r.get('reason', ''))
        if r['status'] == 'evaluated':
            row.update(observed=r['n_target_values_used'], hidden=r['n_held_out'],
                       Tmin_K=r['temperature_range_K'][0], Tmax_K=r['temperature_range_K'][1],
                       anchor_K=r['anchor_temperature_K'], anchor_value=r['anchor_value'],
                       RMS_percent=r['held_out_errors']['relative_rmse_percent'],
                       max_percent=r['held_out_errors']['max_absolute_relative_error_percent'],
                       weights='; '.join(f'{d}: {w:.6g}' for d, w in zip(r['donor_ids'], r['weights'])),
                       notes=r['evidence_note']+' '+str(r['omitted_features']))
            for t, y, predicted in zip(r['held_out_temperature_K'], r['held_out_source_values'], r['predictions']):
                points.append(dict(property=r['property'], model_id=r['model_id'],
                                   temperature_K=t, source_value=y, prediction=predicted,
                                   relative_error_percent=100*(predicted-y)/y))
        rows.append(row)
    for name, data in [('transfer_summary.csv', rows), ('held_out_predictions.csv', points)]:
        with (output/name).open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
    fields = ['property', 'family', 'material', 'status', 'donors', 'observed', 'hidden',
              'Tmin_K', 'Tmax_K', 'RMS_percent', 'max_percent', 'notes']
    body = []
    for row in rows:
        cells = [f'{row[key]:.3f}' if isinstance(row[key], float) else str(row[key]) for key in fields]
        body.append('<tr>'+''.join('<td>'+escape(v)+'</td>' for v in cells)+'</tr>')
    html = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>Normalized trajectory reconstruction</title>'
            '<style>body{font:14px/1.5 system-ui;margin:24px}table{border-collapse:collapse}'
            'td,th{border:1px solid #ccd4db;padding:8px;vertical-align:top}th{background:#e7eef4}</style>'
            '<h1>Normalized trajectory reconstruction</h1><p>'+escape(report['notes'])+'</p>'
            '<p>Full weights, distances, observed samples, source references and reconstructed curves '
            'are in transfer_validation.json. Ineligible targets retain their exclusion reasons.</p>'
            '<h2>Aggregate results</h2><pre>'+escape(json.dumps(report['summary'], indent=2))+'</pre>'
            '<h2>All targets</h2><table><tr>'+''.join('<th>'+escape(key)+'</th>' for key in fields)
            +'</tr>'+''.join(body)+'</table></html>')
    (output/'transfer_summary.html').write_text(html, encoding='utf-8')


def main():
    from cvae_tps.paths import output_directory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--library", type=Path, default=ROOT / "artifacts/materials/donor_library.json")
    args = parser.parse_args()
    output = output_directory(args.output, "materials/transfer_validation")
    output.mkdir(parents=True, exist_ok=True)
    jax.config.update('jax_enable_x64', True)
    manifest, library, provenance = load_inputs(args.library)
    results, summaries = [], []
    for prop in ('k', 'cp'):
        batch = validate_transfers(manifest, library, prop)
        tested = [r for r in batch if r['status'] == 'evaluated']
        rms = [r['held_out_errors']['relative_rmse_percent'] for r in tested]
        summary = dict(property=prop, total=len(batch), evaluated=len(tested),
                       excluded=len(batch)-len(tested), held_out_points=sum(r['n_held_out'] for r in tested),
                       median_RMS_percent=float(np.median(rms)),
                       mean_RMS_percent=float(np.mean(rms)), worst_RMS_percent=float(max(rms)))
        summaries.append(summary)
        results.extend(batch)
        print(json.dumps(summary))
    report = dict(scope='25 complete source models; alternating retained/withheld target points',
                  distance_mode='anchor_normalized', families=FAMILIES, bandwidth_h=DEFAULT_BANDWIDTH,
                  notes=NOTES, aggregation='Median of per-material relative RMS errors; each target has equal weight.',
                  provenance=provenance, summary=summaries, results=results)
    write_report(report, output)


if __name__ == '__main__':
    main()
