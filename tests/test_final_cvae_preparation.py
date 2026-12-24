"""Full-catalog eligibility and preservation of the existing fold formulation."""

import numpy as np
import pytest

from cvae_tps.cvae.augmentation import build_folds
from workflows.cvae.prepare_final_cvae import build_catalog
from cvae_tps.material_models.manifest import load_manifest
from cvae_tps.material_models.table_curves import evaluate_curve


@pytest.fixture(scope='module')
def catalog():
    return build_catalog()


def test_full_catalog_uses_every_original_identity_without_validation_exclusions(catalog):
    assert all('source_definition' not in m for m in catalog['materials'])
    manifest = load_manifest()
    originals = {m['material_state_id'] for m in manifest['models']}
    assert len(originals) == 25
    assert catalog['summary']['additional_identities'] == 10
    assert catalog['validation_material_state_ids']==[]
    assert set(catalog['donor_material_state_ids'])==originals
    assert {m['material_state_id'] for m in catalog['materials'] if m['population']=='original'}==originals
    assert len({m['material_state_id'] for m in catalog['materials']})==35
    assert catalog['summary']['thermal_trajectories']==dict(source_supported=50,family_guided=20,total=70)
    assert [f['total_identities'] for f in catalog['summary']['families']]==[9,15,6,1,4]


def test_full_family_donors_and_anchors_preserve_common_support(catalog):
    donors = catalog['donor_models']
    for material in catalog['materials']:
        for prop in material['reconstructed_properties']:
            pool = [d for d in donors if d['family_id']==material['family_id'] and d['all_properties_evaluable']]
            provenance = material['property_provenance'][prop]
            assert set(provenance['donor_weights'])=={d['model_id'] for d in pool}
            assert material['temperature_range_K']==[
                max(d['temperature_range_K'][0] for d in pool),min(d['temperature_range_K'][1] for d in pool)]
            reference = provenance['target_anchor']['record']
            curve = material['properties'][prop]
            assert float(evaluate_curve(curve,reference['T']))==pytest.approx(reference['value'])
            assert np.isnan(evaluate_curve(curve,material['temperature_range_K'][0]-1))
            assert np.isnan(evaluate_curve(curve,material['temperature_range_K'][1]+1))
    excluded = {c['material']:c for c in catalog['excluded_candidates']}
    assert 'reference_anchor_outside_common_donor_interval' in excluded['Nb-1.05 wt% Zr']['reasons']
    assert excluded['Nb-1.05 wt% Zr']['donor_common_interval_K']==pytest.approx([298.8888888888889,450.])




