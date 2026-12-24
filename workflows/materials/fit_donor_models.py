"""Build donor models and screen empirical conductivity and heat-capacity fits."""

import argparse
import csv
import hashlib
from cvae_tps.paths import ROOT

from html import escape
import json
from pathlib import Path


import jax
from cvae_tps.material_models.donors import fit_donor_library
from cvae_tps.material_models.manifest import resolve_manifest


def write_summary(donors, output):
    rows = []
    for donor in donors:
        k, cp = [donor['properties'][p] for p in ('k', 'cp')]
        cp_fit = cp.get('rejected_fit', cp)
        cp_errors = cp_fit.get('source_fit_errors', {})
        cp_curve_errors = cp_fit.get('representation_errors', {})
        k_errors = k.get('representation_errors', {})
        rows.append({
            'material': donor['material'], 'model_id': donor['model_id'],
            'family': donor['family_id'],
            'Tmin_K': donor['temperature_range_K'][0], 'Tmax_K': donor['temperature_range_K'][1],
            'k_rule': k['table_row'], 'k_status': k['status'],
            'k_source_RMS_percent': k.get('in_domain_source_errors', {}).get('relative_rmse_percent', ''),
            'k_curve_RMS_percent': k_errors.get('relative_rmse_percent', ''),
            'k_curve_max_percent': k_errors.get('max_absolute_relative_error_percent', ''),
            'k_polynomial_degree': k.get('degree', ''),
            'k_polynomial_passes': k.get('passes_representation_screen', ''),
            'cp_rule': cp['table_row'], 'cp_status': cp['status'],
            'cp_fit_RMS_percent': cp_errors.get('relative_rmse_percent', ''),
            'cp_fit_max_percent': cp_errors.get('max_absolute_relative_error_percent', ''),
            'cp_curve_RMS_percent': cp_curve_errors.get('relative_rmse_percent', ''),
            'cp_curve_max_percent': cp_curve_errors.get('max_absolute_relative_error_percent', ''),
            'cp_polynomial_degree': cp.get('degree', ''),
            'cp_fit_passes': cp_fit.get('passes_representation_screen', ''),
            'cp_fallback_reason': cp.get('fallback_reason', ''),
            'cp_fit_points': cp_fit.get('n_source_points', ''),
            'cp_fit_residual_dof': cp_fit.get('residual_degrees_of_freedom', ''),
            'all_properties_evaluable': donor['all_properties_evaluable'],
            'blocked_reason': k.get('reason', cp.get('reason', '')),
        })
    with (output/'fit_summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    fields = ['material', 'k_rule', 'k_status', 'k_curve_RMS_percent', 'k_curve_max_percent', 'cp_rule', 'cp_status',
              'cp_curve_RMS_percent', 'cp_curve_max_percent', 'cp_fit_passes', 'cp_fallback_reason', 'blocked_reason']
    body = []
    for row in rows:
        cells = [f'{row[k]:.2f}' if isinstance(row[k], float) else str(row[k]) for k in fields]
        style = '' if row['all_properties_evaluable'] else ' class="blocked"'
        body.append('<tr'+style+'>'+''.join('<td>'+escape(c)+'</td>' for c in cells)+'</tr>')
    count = sum(d['all_properties_evaluable'] for d in donors)
    k_fits = [d['properties']['k'] for d in donors if 'passes_representation_screen' in d['properties']['k']]
    cp_fits = [d['properties']['cp'].get('rejected_fit', d['properties']['cp']) for d in donors]
    cp_fits = [c for c in cp_fits if 'passes_representation_screen' in c]
    k_passed = sum(c['passes_representation_screen'] for c in k_fits)
    cp_passed = sum(c['passes_representation_screen'] for c in cp_fits)
    html = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>Property fit audit</title>'
            '<style>body{font:14px/1.5 system-ui;margin:24px;color:#192a39}table{border-collapse:collapse}'
            'td,th{border:1px solid #ccd5dd;padding:8px;text-align:left;vertical-align:top}'
            '.blocked{background:#fff5e4}th{background:#e9eff5}</style>'
            '<h1>Conductivity and heat-capacity fit audit</h1>'
            f'<p>{count} of {len(donors)} property sets are evaluable. '
            f'{k_passed}/{len(k_fits)} conductivity fits and {cp_passed}/{len(cp_fits)} heat-capacity fits pass.</p>'
            '<p>Both fitted properties require positive curves, relative RMS error at most 5%, and maximum '
            'absolute relative error at most 15% against source interpolation. Check temperatures are 1001 '
            'uniformly spaced values plus source knots within each model interval. These are representation '
            'errors, not independent experimental validation.</p>'
            '<p>Empirical polynomials for k and cp fit 201 uniform-temperature interpolation evaluations. '
            'Shomate heat capacities fit stored source points. Ti-6Al-4V cp uses a screened quartic. A failed Shomate fit is replaced by '
            'source interpolation; the table reports the rejected fit errors and marks the fallback explicitly. '
            'Blank errors indicate a retained rule, published equation or constant, not a new fit. '
            'Source-point fitting residuals and wider fitting intervals remain in the CSV and JSON.</p>'
            '<p>Source states, phase applicability and transfer suitability require separate interpretation. '
            'Piecewise-linear rules retain derivative jumps; enthalpy is integrated exactly from the active heat capacity.</p>'
            '<table><tr>'+''.join('<th>'+escape(k)+'</th>' for k in fields)
            +'</tr>'+''.join(body)+'</table></html>')
    (output/'fit_summary.html').write_text(html, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    from cvae_tps.paths import output_directory

    args = parser.parse_args()
    args.output = output_directory(args.output, "materials/donors")
    args.output.mkdir(parents=True, exist_ok=True)
    jax.config.update('jax_enable_x64', True)
    raw = (ROOT/'data/properties_thermal_nonablative.json').read_bytes()
    database = json.loads(raw)
    manifest_raw = (ROOT/'data/material_model_manifest.json').read_bytes()
    manifest = resolve_manifest(json.loads(manifest_raw), raw)
    digest = hashlib.sha256(raw).hexdigest()
    donors = fit_donor_library(manifest, database)
    source_ids = {s for d in donors for s in d['source_ids']}
    report = {
        'scope': 'Table-assigned donor curves for the 25 complete source models',
        'database_sha256': digest, 'manifest_sha256': hashlib.sha256(manifest_raw).hexdigest(),
        'fit_scope': 'Empirical k/cp polynomials (including Ti-6Al-4V quartics for both properties) and source-point Shomate fits screened against source interpolation on the model interval with common 5% RMS / 15% maximum relative-error limits and positivity checks. Failed heat-capacity fits retain source interpolation with the rejected fit recorded.',
        'coefficient_convention': 'Shomate stores A/M through E/M; no fictitious molar mass is assigned to mixtures.',
        'validation': 'Numerical checks and source residuals only. No independent coefficient, phase-applicability, or donor-transfer validation.',
        'differentiability': 'Smooth within equation branches. Piecewise-linear rules and diffusivity interpolation have derivative jumps at knots.',
        'transfer_constraint': 'Use supported overlap and retain state/applicability metadata. Average normalized coefficients only in a common linear basis; otherwise combine the donor expressions.',
        'source_registry': {s: database['source_registry'][s] for s in sorted(source_ids)},
        'donors': donors,
    }
    (args.output/'donor_library.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    write_summary(donors, args.output)
    count = sum(d['all_properties_evaluable'] for d in donors)
    print(f'{len(donors)} source models audited: {count} evaluable property sets, {len(donors)-count} blocked property sets.')
    for prop in ('k', 'cp'):
        fits = [d['properties'][prop].get('rejected_fit', d['properties'][prop]) for d in donors]
        fits = [c for c in fits if 'passes_representation_screen' in c]
        print(f'{prop}: {sum(c["passes_representation_screen"] for c in fits)}/{len(fits)} fitted curves pass.')
    print('Heat-capacity fallbacks:', ', '.join(d['material'] for d in donors if 'rejected_fit' in d['properties']['cp']) or 'none')


if __name__ == '__main__':
    main()
