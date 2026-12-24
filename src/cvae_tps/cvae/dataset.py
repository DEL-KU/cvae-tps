"""Identity splitting before bounded catalog sampling or augmentation."""

import numpy as np

from .trajectory_data import sample_catalog_material


def split_catalog(catalog, *, validation_fraction=0.2, seed=42):
    """All records of one material_state_id stay in the same partition.

    Split source models first. Only the returned training catalog may be used
    as a source/donor pool for subsequent training augmentation.
    """
    if not 0 < validation_fraction < 1:
        raise ValueError('Validation fraction must be between zero and one')
    identities = {key: material.provenance['definition']['material_state_id']
                  for key, material in catalog.items()}
    groups = sorted(set(identities.values()))
    if len(groups) < 2:
        raise ValueError('Need at least two material identities for validation')
    count = min(len(groups) - 1, max(1, int(np.ceil(validation_fraction * len(groups)))))
    validation_ids = set(np.random.default_rng(seed).permutation(groups)[:count])
    training = {key: material for key, material in catalog.items() if identities[key] not in validation_ids}
    validation = {key: material for key, material in catalog.items() if identities[key] in validation_ids}
    return training, validation


def sample_catalog(catalog, sample_count=64):
    """Uniform grids within each model's support, not independent observations.

    Only source catalog curves are used in the baseline. Previously generated
    donor mixtures/transfer results are deliberately not read by this loader.
    """
    if sample_count < 2:
        raise ValueError('Use at least two samples per material')
    return [sample_catalog_material(key, material, np.linspace(*material.bounds, sample_count))
            for key, material in sorted(catalog.items())]
