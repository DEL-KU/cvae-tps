"""Build the full eligible expanded catalog and a fixed-duration plan; never train."""

import argparse
from collections import Counter
import json
from cvae_tps.paths import ROOT, output_directory
from cvae_tps.cvae.persistence import normalization_record, sha256, write_json
from cvae_tps.cvae.final import prepare_data

from pathlib import Path

import numpy as np


from cvae_tps.cvae.augmentation import (
    audit_candidate, coverage, load_inputs, reference_records, source_materials, source_records,
)
from cvae_tps.cvae.augmentation_targets import build_addition, prepare_targets
from cvae_tps.material_models.response_groups import FAMILIES
from cvae_tps.material_models.transfer import DEFAULT_BANDWIDTH
from cvae_tps.material_models.catalog import catalog_from_manifest


def build_catalog(root=ROOT):
    inputs, hashes = load_inputs(root)
    models = {m['model_id']: m for m in inputs['manifest']['models']}
    donors = inputs['library']['donors']
    if {d['model_id'] for d in donors} != set(models):
        raise ValueError('Donor library differs from source catalog')
    catalog = catalog_from_manifest(inputs['manifest'])
    count = inputs['settings']['protocol']['samples_per_material']
    materials = source_materials(catalog, models, count)
    records = source_records(inputs['database'])
    targets = prepare_targets(records, inputs['references'])
    by_name = {t['material']: t for t in targets}
    if len(by_name) != len(targets):
        raise ValueError('Ambiguous target state pairing')
    represented = {m['material'] for m in models.values()}
    candidates = sorted({item['record']['material'] for item in records} - represented)
    audits = []
    for name in candidates:
        evidence = [r for r in records if r['record']['material']==name]
        target = by_name.get(name)
        reasons = []
        if target:
            addition, reasons = build_addition(target, donors, count)
            if addition:
                materials.append(addition)
                continue
            evidence += reference_records(target)
        audits.append(audit_candidate(name, evidence, donors, reasons))
    identities = [m['material_state_id'] for m in materials]
    if len(set(identities)) != len(identities):
        raise ValueError('Duplicate material-state identity')
    families, intervals = [], []
    for family, name in FAMILIES.items():
        members = [m for m in materials if m['family_id']==family]
        families.append(dict(family_id=family,family=name,total_identities=len(members),
            original_identities=sum(m['population']=='original' for m in members),
            source_supported_additions=sum(m['population']=='additional' and not m['reconstructed_properties'] for m in members),
            family_guided_additions=sum(bool(m['reconstructed_properties']) for m in members)))
    for material in materials:
        samples = material['samples']
        for field in ('temperature_K','k_W_mK','cp_J_kgK','rho_kg_m3','h_J_kg'):
            if not np.isfinite(samples[field]).all():
                raise ValueError('Incomplete samples')
            if field!='h_J_kg' and np.any(np.asarray(samples[field])<=0):
                raise ValueError('Nonpositive sample')
        if len(samples['temperature_K'])!=count or not np.asarray(samples['valid_mask']).all():
            raise ValueError('Incomplete training trajectory')
        intervals.append(dict(material_id=material['model_id'],material_state_id=material['material_state_id'],
            material=material['material'],family_id=material['family_id'],population=material['population'],
            k_status='family_guided' if 'k' in material['reconstructed_properties'] else 'source_supported',
            cp_status='family_guided' if 'cp' in material['reconstructed_properties'] else 'source_supported',
            rho_status=material['property_provenance']['rho']['method'],
            minimum_temperature_K=material['temperature_range_K'][0],maximum_temperature_K=material['temperature_range_K'][1]))
    property_counts = []
    for prop in ('k','cp','rho'):
        augmented = sum(prop in m['reconstructed_properties'] for m in materials)
        property_counts.append(dict(property=prop,source_supported=len(materials)-augmented,
                                    family_guided=augmented,total=len(materials)))
    reconstructed = sum(bool(m['reconstructed_properties']) for m in materials)
    summary = dict(total_material_identities=len(materials),original_material_identities=len(catalog),
        additional_identities=len(materials)-len(catalog),
        identities_with_source_supported_k_and_cp=len(materials)-reconstructed,
        identities_with_family_guided_k_and_cp=reconstructed,families=families,property_counts=property_counts,
        thermal_trajectories=dict(source_supported=sum(r['source_supported'] for r in property_counts[:2]),
            family_guided=sum(r['family_guided'] for r in property_counts[:2]),total=2*len(materials)),
        enthalpy_trajectories=dict(derived_from_source_cp=len(materials)-reconstructed,
                                 derived_from_family_guided_cp=reconstructed,total=len(materials)),
        temperature_coverage=coverage(materials),excluded_candidate_names=len(audits),
        exclusion_reason_counts=dict(Counter(reason for a in audits for reason in a['reasons'])))
    return dict(schema_version=2,status='prepared_not_trained',input_sha256=hashes,
        samples_per_material=count,validation_material_state_ids=[],
        donor_material_state_ids=sorted(d['material_state_id'] for d in donors),donor_models=donors,
        materials=materials,intervals=intervals,excluded_candidates=audits,summary=summary,
        source_registry=inputs['database']['source_registry'],
        formulation=dict(implementation='cvae_tps.cvae.augmentation_targets and cvae_tps.material_models.transfer',
                         bandwidth_h=DEFAULT_BANDWIDTH,changed=False,augmented_materials_used_as_donors=False))


def training_plan(catalog_path, settings, summary):
    """Prepare a fresh fit from the selected validation duration, without model weights."""
    catalog = json.loads(catalog_path.read_bytes())
    norm, _ = prepare_data(catalog)
    protocol = settings['protocol']
    architecture = settings['configurations'][settings['selected']]
    digest = sha256(catalog_path)
    preprocessing = dict(**normalization_record(norm),
        fitted_material_ids=[m['model_id'] for m in catalog['materials']],
        fitted_catalog_sha256=digest,
        temperature_transform='(T - lower_bound) / (upper_bound - lower_bound)',
        property_transform='(log10(property_SI) - log_mean) / log_scale')
    steps = summary['final_duration']['median']
    if steps % protocol['record_every']:
        raise ValueError('Median step is outside the checkpoint grid')
    return dict(status='final_fixed_duration_fit', architecture=architecture, steps=int(steps),
        optimizer=protocol['optimizer'], learning_rate=protocol['learning_rate'],
        optimizer_parameters=protocol['optimizer_parameters'], record_every=protocol['record_every'],
        batch='full catalog', samples_per_material=protocol['samples_per_material'],
        jax_version=protocol['jax_version'], dtype=protocol['dtype'],
        checkpoint_selection='fixed final step; no validation set or checkpoint selection',
        catalog_file=catalog_path.name, catalog_sha256=digest,
        parameter_count=summary['parameter_count'], format='cvae-jax-npz-v1',
        seed=protocol['seeds'][0], training_seeds=protocol['seeds'], preprocessing=preprocessing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = output_directory(args.output, "cvae/preparation")
    output.mkdir(parents=True, exist_ok=True)
    catalog = build_catalog()
    write_json(output / "catalog.json", catalog)
    print(json.dumps(catalog["summary"], indent=2))


if __name__ == "__main__":
    main()

