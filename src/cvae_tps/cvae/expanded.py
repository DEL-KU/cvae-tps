"""Prepare leakage-free expanded training folds using the validated augmentation."""

from copy import deepcopy
import csv

import numpy as np

from cvae_tps.paths import ROOT

from cvae_tps.cvae.augmentation import load_inputs, build_folds
from cvae_tps.cvae.dataset import sample_catalog
from cvae_tps.cvae.experiments import prepare_folds
from cvae_tps.cvae.persistence import normalization_record
from cvae_tps.cvae.training import validate_training_batch
from cvae_tps.cvae.trajectory_data import MaterialTrajectory, TrajectoryNormalization, prepare_batch
from cvae_tps.material_models.catalog import load_catalog


def prepare_expanded(settings):
    """Build folds in memory, check identity isolation, and fit each training set."""
    prepare_folds(ROOT, settings)  # Verify the original protocol and preprocessing.
    inputs, hashes = load_inputs(ROOT)
    catalog = load_catalog(database_path=ROOT / 'data/properties_thermal_nonablative.json')
    definitions = {m['model_id']: m for m in inputs['manifest']['models']}
    expanded = deepcopy(settings)
    expanded['protocol']['augmentation'] = 'frozen expanded training datasets'
    expanded['normalizations'] = {}
    fold_data = build_folds(ROOT)
    prepared = []
    for number, fold in enumerate(settings['protocol']['folds'], 1):
        data = fold_data[number - 1]
        if data['fold'] != number or data['input_sha256'] != hashes:
            raise ValueError(f'Fold {number}: stale export provenance')
        validation_states = {definitions[key]['material_state_id'] for key in fold['validation']}
        training_states = {definitions[key]['material_state_id'] for key in fold['training']}
        states = [m['material_state_id'] for m in data['materials']]
        ids = [m['model_id'] for m in data['materials']]
        if (len(states) != len(set(states)) or len(ids) != len(set(ids))
                or set(states) & validation_states
                or set(data['validation_material_state_ids']) != validation_states
                or set(data['donor_material_state_ids']) != training_states):
            raise ValueError(f'Fold {number}: duplicate or held-out training identity')
        original = sample_catalog({key: catalog[key] for key in fold['training']},
                                  settings['protocol']['samples_per_material'])
        original_by_id = {t.material_id: t for t in original}
        trajectories = []
        original_ids = []
        for material in data['materials']:
            samples = material['samples']
            trajectory = MaterialTrajectory(material['model_id'], samples['temperature_K'],
                np.column_stack((samples['k_W_mK'], samples['cp_J_kgK'])), samples['rho_kg_m3'],
                tuple(material['temperature_range_K']), samples['valid_mask'])
            if trajectory.temperature.size != settings['protocol']['samples_per_material']:
                raise ValueError('Sample count changed')
            if material['population'] == 'original':
                original_ids.append(trajectory.material_id)
                source = original_by_id[trajectory.material_id]
                for field in ('temperature', 'properties', 'density', 'bounds', 'valid_mask'):
                    np.testing.assert_array_equal(getattr(trajectory, field), getattr(source, field))
            trajectories.append(trajectory)
        if set(original_ids) != set(fold['training']):
            raise ValueError('Original training population changed')
        validation = sample_catalog({key: catalog[key] for key in fold['validation']},
                                    settings['protocol']['samples_per_material'])
        normalization = TrajectoryNormalization.fit(trajectories)
        batches = dict(training=prepare_batch(trajectories, normalization),
                       validation=prepare_batch(validation, normalization))
        for batch in batches.values():
            validate_training_batch(batch)
        expanded['protocol']['folds'][number - 1]['training'] = ids
        expanded['normalizations'][str(number)] = normalization_record(normalization)
        prepared.append((normalization, batches))
    return expanded, prepared



def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

