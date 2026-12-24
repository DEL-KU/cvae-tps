"""Full-catalog preprocessing, target provenance, and material-balanced reporting."""

import csv
import json

import jax
import numpy as np
import pytest

from cvae_tps.cvae.final import ROOT, prepare_data
from cvae_tps.cvae.final import property_group, summarize, target_values
from cvae_tps.cvae.final import REFERENCE
from cvae_tps.material_models.catalog import load_catalog
from workflows.cvae.prepare_final_cvae import training_plan


@pytest.fixture(scope='module')
def catalog():
    jax.config.update('jax_enable_x64',True)
    return json.loads((ROOT/'artifacts/cvae/catalog.json').read_text())


def test_training_plan_matches_paired_validation_and_checkpoint(catalog):
    directory = ROOT / 'artifacts/cvae'
    cfg = json.loads((ROOT / 'configs/cvae_expanded.json').read_bytes())
    summary = json.loads((directory / 'summary.json').read_bytes())
    pairs = {(fold, seed) for fold in range(1, 6) for seed in cfg['protocol']['seeds']}
    for filename in ('source_sensitivity.csv', 'sensitivity.csv'):
        with (directory / filename).open(newline='') as stream:
            rows = [row for row in csv.DictReader(stream)
                    if row['configuration'] == cfg['selected'] and row['split'] == 'validation'
                    and row['checkpoint'] == 'best']
        assert len(rows) == 15
        assert {(int(row['fold']), int(row['seed'])) for row in rows} == pairs
        assert all(int(row['materials']) == 5 for row in rows)
    steps = [int(row['step']) for row in rows]
    assert np.median(steps) == summary['final_duration']['median'] == 9000
    assert [row['step'] for row in summary['final_duration']['steps_by_fold_seed']] == steps
    curve = {row['step']: row['reconstruction'] for row in summary['final_duration']['mean_validation_curve']}
    assert sorted(curve) == list(range(0, 10001, 250))
    assert min(curve, key=curve.get) == 9000
    assert curve[8000] / curve[9000] == pytest.approx(1.00350634)
    plan = json.loads((directory / 'training_plan.json').read_bytes())
    with np.load(directory / 'model.pt', allow_pickle=False) as model:
        assert json.loads(str(model['__metadata__'])) == plan
    generated = training_plan(directory / 'catalog.json', cfg, summary)
    for field in ('log_mean', 'log_scale'):
        np.testing.assert_allclose(generated['preprocessing'].pop(field),
                                   plan['preprocessing'].pop(field), rtol=1e-14)
    assert generated == plan


def test_preprocessing_fits_every_full_catalog_identity(catalog):
    normalization,batch = prepare_data(catalog)
    physical = [np.concatenate([m['samples'][p] for m in catalog['materials']]) for p in ('k_W_mK','cp_J_kgK')]
    physical += [np.array([m['samples']['rho_kg_m3'] for m in catalog['materials']])]
    np.testing.assert_allclose(normalization.log_mean,[np.log10(v).mean() for v in physical],rtol=1e-14)
    np.testing.assert_allclose(normalization.log_scale,[np.log10(v).std() for v in physical],rtol=1e-14)
    assert batch['samples'].shape==(35,64,3)
    old=json.loads((ROOT/'configs/cvae_expanded.json').read_text())['normalizations']['1']
    assert not np.allclose(normalization.log_mean,old['log_mean'])


def test_density_provenance_and_enthalpy_reference_eligibility_are_distinct(catalog):
    assert sum(property_group(m,'cp')=='family_guided' for m in catalog['materials'])==10
    assert all(property_group(m,'rho')=='source_supported' for m in catalog['materials'])
    eligible=[m for m in catalog['materials'] if m['temperature_range_K'][0]<=REFERENCE<=m['temperature_range_K'][1]]
    assert len(eligible)==22
    assert sum(property_group(m,'delta_h')=='source_supported' for m in eligible)==21
    assert [m['model_id'] for m in eligible if property_group(m,'delta_h')=='family_guided']==['hay2022_refractory_004']


def test_target_evaluations_preserve_saved_cp_and_zero_enthalpy_reference(catalog):
    sources=load_catalog(database_path=ROOT/'data/properties_thermal_nonablative.json')
    for material in catalog['materials']:
        cp,h=target_values(material,np.array(material['samples']['temperature_K']),sources)
        np.testing.assert_allclose(cp,material['samples']['cp_J_kgK'],rtol=1e-13,atol=1e-10)
        if h is not None:
            _,zero=target_values(material,np.array([REFERENCE]),sources)
            assert float(zero[0])==0.
        else:
            assert material['temperature_range_K'][0]>REFERENCE


def test_summary_averages_material_rrms_instead_of_pooling_squared_errors():
    errors=[dict(seed=42,interval='full',property='k',property_group='source_supported',material_id=m,RRMS_percent=e)
            for m,e in [('A',2.),('B',8.)]]
    row=next(r for r in summarize(errors) if r['seed']==42 and r['group']=='all')
    assert row['materials']==2 and row['mean_RRMS_percent']==5.
    assert row['maximum_RRMS_percent']==8. and row['worst_material']=='B'
