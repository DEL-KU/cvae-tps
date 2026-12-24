"""Leakage, provenance, and feasibility checks for the fold exports."""

from copy import deepcopy
import json

import jax
import numpy as np
import pytest

from cvae_tps.cvae import augmentation as builder
from cvae_tps.cvae.augmentation_targets import BLOCKED_REFERENCES, prepare_targets
from cvae_tps.material_models.table_curves import evaluate_curve
from cvae_tps.material_models.transfer import make_family_trajectory
from cvae_tps.material_models.catalog import evaluate_material, load_catalog


@pytest.fixture(scope='module')
def folds():
    return builder.build_folds()


def test_folds_preserve_complete_sources_and_exclude_validation(folds):
    catalog = load_catalog()
    inputs, _ = builder.load_inputs(builder.ROOT)
    definitions = {m['model_id']: m for m in inputs['manifest']['models']}
    for result, split in zip(folds, inputs['settings']['protocol']['folds']):
        validation = set(result['validation_material_state_ids'])
        population = {m['material_state_id'] for m in result['materials']}
        donor_states = {m['material_state_id'] for m in result['donor_models']}
        assert len(validation) == 5 and len(donor_states) == 20
        assert not validation & (population | donor_states)
        originals = [m for m in result['materials'] if m['population'] == 'original']
        assert {m['model_id'] for m in originals} == set(split['training'])
        assert len(population) == len(result['materials'])
        assert {m['model_id'] for m in result['donor_models']} == set(split['training'])
        for audit in result['excluded_candidates']:
            assert set(audit['donor_ids']) <= set(split['training'])
        for material in originals:
            definition = definitions[material['model_id']]
            assert 'source_definition' not in material
            for prop in ('k', 'cp', 'rho'):
                assert material['property_provenance'][prop]['source'] == definition['properties'][prop]
            assert material['property_provenance']['h']['reference'] == definition['enthalpy']
            samples = material['samples']
            temperatures = samples['temperature_K']
            assert len(temperatures) == 64
            assert [temperatures[0], temperatures[-1]] == material['temperature_range_K']
            values = evaluate_material(catalog[material['model_id']], temperatures)
            for prop in ('k_W_mK', 'cp_J_kgK', 'rho_kg_m3', 'h_J_kg'):
                np.testing.assert_allclose(samples[prop], values[prop], rtol=1e-14)
                assert np.isfinite(samples[prop]).all()
            assert np.asarray(samples['valid_mask']).all()


def test_reference_completed_population_and_exclusions(folds):
    for result in folds:
        summary = result['summary']
        extra_metal = int(result['fold'] == 2)
        assert summary['additional_identities'] == 10 + extra_metal
        assert len(result['excluded_candidates']) == 33 - summary['additional_identities']
        assert summary['reconstructed_properties'] == {'k': 10 + extra_metal, 'cp': 10 + extra_metal, 'rho': 0}
        for family, increase in [('F1', 0), ('F2', 9+extra_metal), ('F3', 0), ('F4', 0), ('F5', 1)]:
            assert summary['family_after'][family] - summary['family_before'][family] == increase
        assert summary['temperature_before']['envelope_K'] == summary['temperature_after']['envelope_K']
        assert summary['temperature_before']['sum_material_interval_width_K'] < summary['temperature_after']['sum_material_interval_width_K']
        assert sum(summary['family_after'].values()) == summary['total_identities']
        excluded = {c['material']: c for c in result['excluded_candidates']}
        assert 'interval_effective_conductivity_requires_integral_model' in excluded['LI-1500 rigidized silica insulation']['reasons']
        assert 'thermal_records_not_paired_to_standard_or_deaerated_density' in excluded['GE RTV-560 silicone adhesive']['reasons']
        assert 'missing_k_anchor' in excluded['HDPE HE3493LS-H']['reasons']
        assert ('Nb-1.05 wt% Zr' in excluded) == (result['fold'] != 2)
        for candidate in result['excluded_candidates']:
            assert candidate['reasons']
            if candidate['material'] == 'Methyl-siloxane-derived SiOC':
                assert 'no_common_target_anchor_support' in candidate['reasons']
            assert not candidate['material'].startswith('ULTEM')


def test_additions_are_complete_bounded_and_traceable(folds):
    inputs, _ = builder.load_inputs(builder.ROOT)
    for fold in folds:
        donors = {d['model_id']: d for d in fold['donor_models']}
        for material in fold['materials']:
            if material['population'] != 'additional':
                continue
            key = material['material_state_id']
            assert key not in BLOCKED_REFERENCES
            lo, hi = material['temperature_range_K']
            samples = material['samples']
            assert len(samples['temperature_K']) == 64
            assert np.asarray(samples['valid_mask']).all()
            assert set(material['property_provenance']) == {'k', 'cp', 'rho', 'h'}
            for prop, field in [('k', 'k_W_mK'), ('cp', 'cp_J_kgK'), ('rho', 'rho_kg_m3'), ('h', 'h_J_kg')]:
                curve = material['properties'][prop]
                np.testing.assert_allclose(evaluate_curve(curve, samples['temperature_K']), samples[field])
                if prop != 'h':
                    assert np.min(evaluate_curve(curve, np.linspace(lo, hi, 257))) > 0
                if prop in ('k', 'cp'):
                    assert np.isnan(evaluate_curve(curve, lo-1))
                    assert np.isnan(evaluate_curve(curve, hi+1))
            cp, h = material['properties']['cp'], material['properties']['h']
            t = lo + .431*(hi-lo)
            assert float(jax.grad(lambda x: evaluate_curve(h, x))(t)) == pytest.approx(float(evaluate_curve(cp, t)))
            assert float(evaluate_curve(h, h['reference_temperature_K'])) == pytest.approx(0, abs=1e-9)
            for prop in material['reconstructed_properties']:
                provenance = material['property_provenance'][prop]
                expected_donors = {k for k, d in donors.items() if d['family_id'] == material['family_id']}
                assert set(provenance['donor_weights']) == expected_donors
                assert provenance['target_anchor']['record'] == inputs['references'][key][prop]
                curves = [donors[k]['properties'][prop] for k in provenance['donor_weights']]
                weights = list(provenance['donor_weights'].values())
                reference = provenance['target_anchor']['record']
                expected = make_family_trajectory(curves, weights, [lo, hi], reference['T'], reference['value'], cp['unit'] if prop == 'cp' else 'W/(m K)')
                assert material['properties'][prop] == expected
                assert float(evaluate_curve(expected, reference['T'])) == pytest.approx(reference['value'])
                # Hastelloy/Ti have an actual k point at 300 K in addition to their 373.15 K anchor.
                informative = key in ('hust1971_aerospace_001', 'hust1971_aerospace_004')
                assert provenance['shape_informative'] == informative
                assert 'cp' in provenance['shape_omissions']
                if not informative:
                    np.testing.assert_allclose(weights, np.full(len(weights), 1/len(weights)))


def test_ultem_retains_observations_and_does_not_bridge_transition(folds):
    inputs, _ = builder.load_inputs(builder.ROOT)
    db = inputs['database']
    by_id = {r['series_id']: r for r in db['series']}
    constants = {r['constant_id']: r for r in db['constants']}
    for grade, density in [('1000', 1270), ('9075', 1320), ('crs_5001', 1280)]:
        key = 'stegelmann2018_ultem_' + grade
        assert key not in inputs['references']
        assert sum(key in fold['validation_material_state_ids'] for fold in folds) == 1
        for fold in folds:
            indexed = {m['model_id']: m for m in fold['materials']}
            if key in fold['validation_material_state_ids']:
                assert key not in indexed and key not in fold['donor_material_state_ids']
                continue
            assert key in fold['donor_material_state_ids']
            material = indexed[key]
            assert material['population'] == 'original'
            assert material['temperature_range_K'] == [298.15, 448.15]
            assert material['reconstructed_properties'] == []
            samples = material['samples']
            props = material['property_provenance']
            rho = constants[props['rho']['source']['id']]
            assert rho['value'] == samples['rho_kg_m3'] == density
            assert rho['origin'] == 'manufacturer_reference'
            for prop, suffix, unit in [('k', '_k', 'W_mK'), ('cp', '_cp_below_transition', 'J_kgK')]:
                record = by_id[key + suffix]
                expected = np.interp(samples['temperature_K'], np.array(record['temperature_C']) + 273.15,
                                     record['values'])
                np.testing.assert_allclose(samples[prop + '_' + unit], expected, rtol=1e-14)
                assert props[prop]['source'] == {'collection': 'series', 'id': record['series_id']}


def test_new_reference_id_requires_pairing_review():
    inputs, _ = builder.load_inputs(builder.ROOT)
    inputs['references']['new_state'] = {'rho': {'value': 1000, 'T': 298.15, 'source': 'test'}}
    with pytest.raises(ValueError, match='review explicit target pairings'):
        prepare_targets(builder.source_records(inputs['database']), inputs['references'])


def test_held_out_donor_changes_do_not_affect_its_fold(monkeypatch, folds):
    inputs, hashes = builder.load_inputs(builder.ROOT)
    altered = deepcopy(inputs)
    held_out = set(altered['settings']['protocol']['folds'][0]['validation'])
    for donor in altered['library']['donors']:
        if donor['model_id'] in held_out:
            donor['all_properties_evaluable'] = False
            donor['temperature_range_K'] = [1., 2.]
            donor['properties'] = {}
    monkeypatch.setattr(builder, 'load_inputs', lambda root: (altered, hashes))
    assert builder.build_folds()[0] == folds[0]


def test_new_potential_candidate_requires_explicit_pairing():
    records = []
    for prop, unit in [('k', 'W/(m K)'), ('cp', 'J/(kg K)'), ('rho', 'kg/m3')]:
        record = dict(material='new', family_id='F1', property=prop, unit=unit,
                      value=1., temperature_C=25.)
        records.append(dict(reference=dict(collection='constants', id=prop), record=record))
    donor = dict(model_id='donor', family_id='F1', all_properties_evaluable=True,
                 temperature_range_K=[290., 400.])
    with pytest.raises(ValueError, match='explicit state-paired'):
        builder.audit_candidate('new', records, [donor])


def test_coverage_reports_gaps_and_material_interval_sum():
    result = builder.coverage([
        dict(material_state_id='a', temperature_range_K=[100., 200.]),
        dict(material_state_id='b', temperature_range_K=[150., 300.]),
        dict(material_state_id='c', temperature_range_K=[400., 500.]),
    ])
    assert result['union_intervals_K'] == [[100., 300.], [400., 500.]]
    assert result['sum_material_interval_width_K'] == 350.
