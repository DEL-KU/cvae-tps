"""Explicit source pairings and calls to the unchanged family-transfer routines."""

import numpy as np

from cvae_tps.cvae.trajectory_data import sample_property_curves
from cvae_tps.material_models.table_curves import evaluate_curve
from cvae_tps.material_models.transfer import (
    DEFAULT_BANDWIDTH, make_family_trajectory, normalize_trajectory_samples,
    trajectory_distance_weights,
)


UNITS = {'k': 'W/(m K)', 'cp': 'J/(kg K)', 'rho': 'kg/m3'}
SOURCE_DENSITIES = {
    'cezairliyan1970_molybdenum_001_cp_mass': 'cezairliyan1970_molybdenum_001_rho_ref',
    'cezairliyan1971_tungsten_001_cp_mass': 'cezairliyan1971_tungsten_001_rho_ref',
    'cezairliyan1971_tantalum_001_cp_mass': 'cezairliyan1971_tantalum_001_rho_ref',
}
REFERENCE_TARGETS = (
    *SOURCE_DENSITIES, 'hust1971_aerospace_004', 'hust1971_aerospace_003',
    'cezairliyan1971_niobium_001_cp_mass', 'cezairliyan1973_nb1zr_001',
    'hust1971_aerospace_001', 'hay2022_refractory_004',
    'hay2022_refractory_005', 'hay2022_refractory_006',
)
BLOCKED_REFERENCES = {
    'nasa1971_insulators_008': 'interval_effective_conductivity_requires_integral_model',
    'owen1972_rtv560': 'thermal_records_not_paired_to_standard_or_deaerated_density',
    'herzog2025_hdpe_001': 'missing_k_anchor',
}


def prepare_targets(records, references):
    """Select one state per sidecar ID; never pool different specimen histories."""
    by_id = {item['reference']['id']: item for item in records}
    expected = set(REFERENCE_TARGETS) | set(BLOCKED_REFERENCES)
    if set(references) != expected:
        raise ValueError('Reference IDs changed; review explicit target pairings first')
    targets = []
    for key, values in references.items():
        matches = [item for item in records if item['record'].get('material_state_id') == key]
        primary = by_id.get(key, matches[0] if matches else None)
        if primary is None:
            raise ValueError(f'Unknown reference identity: {key}')
        record = primary['record']
        evidence = {}
        for prop, value in values.items():
            if prop not in UNITS or not np.isfinite([value['T'], value['value']]).all() or min(value['T'], value['value']) <= 0:
                raise ValueError(f'Invalid reference: {key}/{prop}')
            evidence[prop] = dict(reference=dict(file='data/material_reference_properties.json',
                                                 material_id=key, property=prop), record=value)
        target = dict(material_state_id=key, material=record['material'],
                      family_id=record['family_id'], condition=record.get('condition'),
                      identity_source=primary, reference_properties=evidence,
                      source_properties={}, rejection_reasons=[])
        if key in BLOCKED_REFERENCES:
            target['rejection_reasons'] = [BLOCKED_REFERENCES[key]]
        else:
            if record['property'] in ('k', 'cp') and record['unit'] == UNITS[record['property']]:
                target['source_properties'][record['property']] = primary
            if key in SOURCE_DENSITIES:
                target['source_properties']['rho'] = by_id[SOURCE_DENSITIES[key]]
            target['pairing_basis'] = ('Grade-compatible reference properties augment the selected '
                                       'source identity; reference values are not same-specimen '
                                       'measurements. Other source histories are not merged.')
        targets.append(target)
    return targets


def reconstruct(target, prop, donors, bounds):
    """Use source knots for shape; anchor-only features do not dilute distances."""
    references = target['reference_properties']
    anchor = references[prop]['record']['T']
    shapes, donor_shapes, comparison, omissions = [], [], {}, {}
    for feature in ('k', 'cp'):
        reference = references[feature]['record']
        if reference['T'] != anchor:
            raise ValueError('Explicit common-temperature reference anchors are required')
        source = target['source_properties'].get(feature)
        if (feature == 'k' and prop == 'cp' and source
                and source['record'].get('origin') in ('calculated', 'inverse_estimated')):
            omissions[feature] = 'Conductivity depends on caloric assumptions.'
            continue
        temperatures, values = np.array([anchor]), np.array([reference['value']])
        if source:
            record = source['record']
            source_t = np.asarray(record['temperature_C']) + 273.15
            inside = (source_t >= bounds[0]) & (source_t <= bounds[1])
            temperatures = np.r_[source_t[inside], temperatures]
            values = np.r_[np.asarray(record['values'])[inside], values]
        comparison[feature] = dict(temperature_K=temperatures.tolist(), values=values.tolist(),
                                   anchor=references[feature], source=source)
        if not np.any(abs(temperatures-anchor) > 1e-8):
            omissions[feature] = 'Only an anchor; normalized value is one for every material.'
            continue
        curves = [d['properties'][feature] for d in donors]
        normalized = normalize_trajectory_samples(values,
            np.array([evaluate_curve(c, temperatures) for c in curves]), reference['value'],
            np.array([float(evaluate_curve(c, anchor)) for c in curves]))
        shapes.append(np.asarray(normalized[0]))
        donor_shapes.append(np.asarray(normalized[1]))
    if shapes:
        distances, weights = trajectory_distance_weights(shapes, donor_shapes)
    else:
        distances = np.zeros(len(donors))
        weights = np.full(len(donors), 1 / len(donors))
    curve = make_family_trajectory([d['properties'][prop] for d in donors], weights, bounds,
                                   anchor, references[prop]['record']['value'], UNITS[prop])
    provenance = dict(method='family_guided_reconstruction', target_anchor=references[prop],
                      bandwidth_h=DEFAULT_BANDWIDTH, distance_mode='anchor_normalized',
                      shape_informative=bool(shapes), comparison_samples=comparison,
                      shape_omissions=omissions, distances=distances.tolist(),
                      donor_weights={d['model_id']: float(w) for d, w in zip(donors, weights)},
                      donor_property_sources={d['model_id']: d['properties'][prop].get('source_record')
                                              for d in donors},
                      transfer_validated=False)
    return curve, provenance


def build_addition(target, donors, sample_count):
    """Return a complete bounded material, or explicit exclusion reasons."""
    if target['rejection_reasons']:
        return None, target['rejection_reasons']
    key = target['material_state_id']
    references, sources = target['reference_properties'], target['source_properties']
    properties, provenance = {}, {}
    pool = [d for d in donors if d['family_id'] == target['family_id'] and d['all_properties_evaluable']
            and d['material_state_id'] != key]
    if not pool:
        return None, ['no_training_family_donor']
    bounds = [max(d['temperature_range_K'][0] for d in pool),
              min(d['temperature_range_K'][1] for d in pool)]
    if bounds[0] >= bounds[1]:
        return None, ['no_common_donor_interval']
    if any(not bounds[0] <= references[p]['record']['T'] <= bounds[1] for p in ('k', 'cp')):
        return None, ['reference_anchor_outside_common_donor_interval']
    for prop in ('k', 'cp'):
        properties[prop], provenance[prop] = reconstruct(target, prop, pool, bounds)
    reconstructed = ['k', 'cp']
    density_source = references.get('rho', sources.get('rho'))
    if density_source is None:
        return None, ['missing_scalar_density']
    density = density_source['record']['value']
    properties['rho'] = dict(kind='constant', status='nominal_density_retained', unit='kg/m3',
                             value=density, temperature_range_K=bounds)
    provenance['rho'] = dict(method='fixed_nominal_density', source=density_source,
                             note='Reference density is fixed by the existing dataset convention; no density curve is inferred.')
    reference = references['cp']['record']['T']
    properties['h'] = dict(kind='enthalpy', status='derived_from_cp', unit='J/kg',
                           temperature_range_K=bounds, reference_temperature_K=reference,
                           reference_enthalpy_J_kg=0., cp=properties['cp'])
    provenance['h'] = dict(method='exact_integral_of_cp', depends_on='cp',
                           reference_temperature_K=reference, reference_enthalpy_J_kg=0.)
    temperature = np.linspace(*bounds, sample_count)
    trajectory = sample_property_curves(key, properties['k'], properties['cp'], density, temperature)
    # Verify the declared interval independently of the exported sampling grid.
    for prop in ('k', 'cp'):
        values = np.asarray(evaluate_curve(properties[prop], np.linspace(*bounds, 1001)))
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError(f'Incomplete representation: {key}/{prop}')
    enthalpy = np.asarray(evaluate_curve(properties['h'], temperature))
    if not np.isfinite(enthalpy).all():
        raise ValueError(f'Incomplete enthalpy: {key}')
    return dict(model_id=key, material_state_id=key, material=target['material'],
                family_id=target['family_id'], population='additional',
                condition=target['condition'], pairing_basis=target['pairing_basis'],
                identity_source=target['identity_source'],
                reconstructed_properties=reconstructed, temperature_range_K=bounds,
                properties=properties, property_provenance=provenance,
                samples=dict(temperature_K=temperature.tolist(),
                             k_W_mK=trajectory.properties[:, 0].tolist(),
                             cp_J_kgK=trajectory.properties[:, 1].tolist(),
                             rho_kg_m3=density, h_J_kg=enthalpy.tolist(),
                             valid_mask=trajectory.valid_mask.tolist())), []
