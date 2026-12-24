"""Build the fixed training folds under the existing anchored-transfer rules.

Source curves and reference anchors remain distinct from reconstructed curves.
No CVAE training, source refitting, or synthetic identity creation occurs here.
"""

from collections import Counter
import hashlib
import json
from cvae_tps.paths import ROOT

from pathlib import Path

import numpy as np


from cvae_tps.cvae.cross_validation import material_folds
from cvae_tps.cvae.dataset import sample_catalog
from cvae_tps.material_models.response_groups import FAMILIES
from cvae_tps.material_models.transfer import DEFAULT_BANDWIDTH
from cvae_tps.material_models.catalog import evaluate_material, catalog_from_manifest
from cvae_tps.material_models.manifest import resolve_manifest
from .augmentation_targets import build_addition, prepare_targets


def load_inputs(root):
    paths = dict(database=root / 'data/properties_thermal_nonablative.json',
                 manifest=root / 'data/material_model_manifest.json',
                 library=root / 'artifacts/materials/donor_library.json',
                 settings=root / 'configs/cvae_studies.json',
                 references=root / 'data/material_reference_properties.json')
    raw = {key: path.read_bytes() for key, path in paths.items()}
    hashes = {key: hashlib.sha256(value).hexdigest() for key, value in raw.items()}
    inputs = {key: json.loads(value) for key, value in raw.items()}
    for name in ('database', 'manifest'):
        for record in (inputs['library'], inputs['settings']['protocol']):
            if record[name + '_sha256'] != hashes[name]:
                raise ValueError(f'Stale {name} provenance')
    inputs['manifest'] = resolve_manifest(inputs['manifest'], raw['database'])
    return inputs, hashes


def source_records(database):
    """Keep original references and records, including state and source limits."""
    return [dict(reference=dict(collection=collection, id=record[id_key]), record=record)
            for collection, id_key in [('series', 'series_id'), ('constants', 'constant_id'),
                                       ('equations', 'equation_id')]
            for record in database[collection]]


def support(record):
    """Necessary anchor support only; this does not establish state pairing."""
    temperatures = record.get('valid_temperature_range_C', record.get('temperature_C'))
    if temperatures is None:
        return None
    values = record.get('values', [record.get('value', 1.)])
    if not np.isfinite(values).all() or np.any(np.asarray(values) <= 0):
        return None
    temperatures = np.atleast_1d(temperatures).astype(float) + 273.15
    if not np.isfinite(temperatures).all() or temperatures.min() <= 0:
        return None
    return [float(temperatures.min()), float(temperatures.max())]


def audit_candidate(material, records, donors, rejection_reasons=()):
    """Reject impossible completions before trying any state-specific transfer.

    The tests deliberately allow all records of a named material together.
    Failure even under this permissive screen proves that a more restrictive
    state pairing cannot succeed. Passing it is NOT permission to merge states.
    """
    families = {item['record']['family_id'] for item in records}
    if len(families) != 1:
        raise ValueError(f'Ambiguous family: {material}')
    family = families.pop()
    pool = [d for d in donors if d['family_id'] == family and d['all_properties_evaluable']]
    evidence = {prop: [item for item in records if item['record']['property'] == prop
                       and item['record']['unit'] == unit]
                for prop, unit in [('k', 'W/(m K)'), ('cp', 'J/(kg K)'), ('rho', 'kg/m3')]}
    intervals = {prop: [bounds for item in evidence[prop]
                       if (bounds := support(item['record'])) is not None]
                 for prop in ('k', 'cp')}
    reasons = list(rejection_reasons)
    reasons += [f'missing_{prop}_anchor' for prop in ('k', 'cp') if not intervals[prop]]
    # A thermal CVAE uses one source-supported nominal density per identity.
    densities = [item for item in evidence['rho']
                 if item['reference']['collection'] in ('constants', 'reference_properties')
                 and np.isfinite(item['record']['value']) and item['record']['value'] > 0]
    if not densities:
        reasons.append('missing_scalar_density')
    if not pool:
        reasons.append('no_training_family_donor')
        common = None
    else:
        common = [max(d['temperature_range_K'][0] for d in pool),
                  min(d['temperature_range_K'][1] for d in pool)]
        if common[0] >= common[1]:
            reasons.append('no_common_donor_interval')
        if all(intervals.values()) and not any(
                max(k[0], cp[0], common[0]) <= min(k[1], cp[1], common[1])
                for k in intervals['k'] for cp in intervals['cp']):
            reasons.append('no_common_target_anchor_support')
    if not reasons:
        # Never silently discard a newly eligible material or guess its state.
        raise ValueError(f'{material}: passes necessary gates; add an explicit state-paired '
                         'target definition before applying make_family_trajectory')
    return dict(material=material, family_id=family, status='excluded', reasons=reasons,
                required_properties=['k', 'cp', 'rho'], source_evidence=evidence,
                other_evidence=[item for item in records
                                if item['record']['property'] not in ('k', 'cp', 'rho')],
                donor_ids=[d['model_id'] for d in pool], donor_common_interval_K=common,
                target_anchor_support_K=intervals)


def reference_records(target):
    """Expose sidecar evidence to the audit without editing the source database."""
    units = {'k': 'W/(m K)', 'cp': 'J/(kg K)', 'rho': 'kg/m3'}
    return [dict(reference=dict(collection='reference_properties', **item['reference']),
                 record=dict(material=target['material'], family_id=target['family_id'],
                             property=prop, unit=units[prop], value=item['record']['value'],
                             temperature_C=item['record']['T']-273.15,
                             reference_record=item['record']))
            for prop, item in target['reference_properties'].items()]


def coverage(materials):
    intervals = sorted(item['temperature_range_K'] for item in materials)
    union = []
    for lo, hi in intervals:
        if union and lo <= union[-1][1]:
            union[-1][1] = max(union[-1][1], hi)
        else:
            union.append([lo, hi])
    return dict(envelope_K=[intervals[0][0], max(hi for _, hi in intervals)] if intervals else None,
                union_intervals_K=union, sum_material_interval_width_K=sum(hi-lo for lo, hi in intervals),
                material_intervals_K={m['material_state_id']: m['temperature_range_K'] for m in materials})


def source_materials(catalog, models, sample_count):
    """Export unchanged source trajectories with references to the verified source database."""
    materials = []
    for trajectory in sample_catalog(catalog, sample_count):
        definition = models[trajectory.material_id]
        materials.append(dict(model_id=trajectory.material_id,
                              material_state_id=definition['material_state_id'],
                              material=definition['material'], family_id=definition['family_id'],
                              population='original', reconstructed_properties=[],
                              temperature_range_K=list(trajectory.bounds),
                              property_provenance={prop: dict(method='original_catalog',
                                  source=definition['properties'][prop])
                                  for prop in ('k', 'cp', 'rho')},
                              samples=dict(temperature_K=trajectory.temperature.tolist(),
                                           k_W_mK=trajectory.properties[:, 0].tolist(),
                                           cp_J_kgK=trajectory.properties[:, 1].tolist(),
                                           rho_kg_m3=trajectory.density,
                                           h_J_kg=evaluate_material(catalog[trajectory.material_id],
                                               trajectory.temperature)['h_J_kg'].tolist(),
                                           valid_mask=trajectory.valid_mask.tolist())))
    for material in materials:
        material['property_provenance']['h'] = dict(method='exact_integral_of_cp',
            depends_on='cp', reference=models[material['model_id']]['enthalpy'])
    return materials


def build_folds(root=ROOT):
    inputs, hashes = load_inputs(root)
    database, manifest, library, settings = (inputs[key] for key in
                                            ('database', 'manifest', 'library', 'settings'))
    protocol = settings['protocol']
    catalog = catalog_from_manifest(manifest)
    if len(protocol['folds']) != 5 or material_folds(catalog, 5, protocol['split_seed']) != protocol['folds']:
        raise ValueError('The five recorded identity folds changed')
    models = {model['model_id']: model for model in manifest['models']}
    donors = {donor['model_id']: donor for donor in library['donors']}
    if set(models) != set(donors):
        raise ValueError('Donor library differs from the source model catalog')
    records = source_records(database)
    targets = prepare_targets(records, inputs['references'])
    targets_by_name = {target['material']: target for target in targets}
    if len(targets_by_name) != len(targets):
        raise ValueError('Review multiple reference states of the same candidate material')
    represented_names = {model['material'] for model in models.values()}
    candidates = sorted({item['record']['material'] for item in records} - represented_names)
    outputs = []
    for number, fold in enumerate(protocol['folds'], 1):
        training_ids = {models[key]['material_state_id'] for key in fold['training']}
        validation_ids = {models[key]['material_state_id'] for key in fold['validation']}
        validation_names = {models[key]['material'] for key in fold['validation']}
        if training_ids & validation_ids:
            raise ValueError('Training and validation share material identities')
        pool = [donors[key] for key in fold['training']
                if donors[key]['material_state_id'] in training_ids
                and donors[key]['material_state_id'] not in validation_ids]
        if len(pool) != len(fold['training']):
            raise ValueError('Donor state identities differ from the fold')
        # Exclude aliases carrying a held-out state ID before candidate screening.
        candidate_records = [item for item in records
                             if item['record'].get('material_state_id') not in validation_ids
                             and item['record']['material'] not in validation_names]
        materials = source_materials({key: catalog[key] for key in fold['training']},
                                     models, protocol['samples_per_material'])
        original_materials = list(materials)
        audits = []
        for name in candidates:
            if name in validation_names:
                continue
            evidence = [item for item in candidate_records if item['record']['material'] == name]
            if not evidence:
                continue
            target = targets_by_name.get(name)
            reasons = []
            if target:
                if target['material_state_id'] in validation_ids:
                    continue
                addition, reasons = build_addition(target, pool, protocol['samples_per_material'])
                if addition:
                    materials.append(addition)
                    continue
                evidence += reference_records(target)
            audits.append(audit_candidate(name, evidence, pool, reasons))
        identities = [m['material_state_id'] for m in materials]
        if len(identities) != len(set(identities)) or set(identities) & validation_ids:
            raise ValueError('Duplicate or held-out identity in augmented training data')
        before = Counter(m['family_id'] for m in original_materials)
        after = Counter(m['family_id'] for m in materials)
        reconstructed = Counter(p for m in materials for p in m['reconstructed_properties'])
        summary = dict(fold=number, original_identities=len(training_ids),
                       additional_identities=len(materials)-len(original_materials),
                       total_identities=len(materials), validation_identities=len(validation_ids),
                       family_before={f: before[f] for f in FAMILIES},
                       family_after={f: after[f] for f in FAMILIES},
                       reconstructed_properties={p: reconstructed[p] for p in ('k', 'cp', 'rho')},
                       temperature_before=coverage(original_materials),
                       temperature_additional=coverage(materials[len(original_materials):]),
                       temperature_after=coverage(materials),
                       exclusion_reason_counts=dict(Counter(reason for row in audits for reason in row['reasons'])))
        outputs.append(dict(schema_version=3, fold=number, input_sha256=hashes,
                            status='augmented_training_dataset',
                            validation_material_state_ids=sorted(validation_ids),
                            donor_material_state_ids=sorted(training_ids), donor_models=pool,
                            materials=materials, excluded_candidates=audits, summary=summary,
                            source_registry=database['source_registry']))
    return outputs

