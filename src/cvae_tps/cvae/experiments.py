"""One training loop for every recorded trajectory-CVAE sensitivity study."""

import jax
import numpy as np

from .cross_validation import choose_checkpoint, host_metrics, make_training_functions, material_folds
from .dataset import sample_catalog
from .persistence import matches_normalization, parameter_count, sha256, save_parameters
from .training import validate_training_batch
from .trajectory_data import TrajectoryNormalization, prepare_batch
from .trajectory_vae import TrajectoryVAE
from cvae_tps.material_models.catalog import DEFAULT_MANIFEST, load_catalog


def prepare_folds(root, settings):
    """Check source provenance and fit preprocessing on training identities only."""
    protocol = settings['protocol']
    database = root / 'data/properties_thermal_nonablative.json'
    for path, field in ((database, 'database_sha256'), (DEFAULT_MANIFEST, 'manifest_sha256')):
        if sha256(path) != protocol[field]:
            raise ValueError(f'Source data changed: {path}')
    if not jax.config.x64_enabled or jax.__version__ != protocol['jax_version']:
        raise ValueError('Reproduction requires the recorded float64 JAX runtime')
    if (protocol['activation'], protocol['optimizer'], protocol['augmentation']) != ('silu', 'Adam', 'disabled'):
        raise ValueError('Unsupported activation, optimizer, or augmentation setting')
    if protocol['optimizer_parameters'] != dict(b1=.9, b2=.999, eps=1e-8):
        raise ValueError('The recorded studies require the original Adam defaults')
    for architecture in settings['configurations'].values():
        if architecture['activation'] != 'silu' or not np.isfinite(architecture['beta']) or architecture['beta'] < 0:
            raise ValueError('Use SiLU and a finite nonnegative beta')
    if protocol['steps'] <= 0 or protocol['steps'] % protocol['record_every']:
        raise ValueError('Step budget must be a positive multiple of recording interval')
    catalog = load_catalog(database_path=database)
    if material_folds(catalog, len(protocol['folds']), protocol['split_seed']) != protocol['folds']:
        raise ValueError('Recorded material-identity folds changed')
    prepared = []
    for fold_number, fold in enumerate(protocol['folds'], 1):
        trajectories = {split: sample_catalog({key: catalog[key] for key in ids}, protocol['samples_per_material'])
                        for split, ids in fold.items()}
        normalization = TrajectoryNormalization.fit(trajectories['training'])
        if not matches_normalization(normalization, settings['normalizations'][str(fold_number)]):
            raise ValueError('Recorded training-only preprocessing changed')
        batches = {split: prepare_batch(materials, normalization) for split, materials in trajectories.items()}
        for batch in batches.values():
            validate_training_batch(batch)
        prepared.append((normalization, batches))
    return prepared


def validate_record(run, configuration, fold, seed, settings):
    """Refuse incomplete histories, mismatched settings, or a different selection."""
    protocol = settings['protocol']
    if (run['configuration'], run['fold'], run['seed']) != (configuration, fold, seed):
        raise ValueError('Cached configuration or fold/seed differs')
    expected_steps = list(range(0, protocol['steps'] + 1, protocol['record_every']))
    if [entry['step'] for entry in run['history']] != expected_steps:
        raise ValueError('Incomplete cached history')
    for name, entry in (('best', choose_checkpoint(run['history'])), ('final', run['history'][-1])):
        if run[name]['step'] != entry['step']:
            raise ValueError('Cached checkpoint selection differs')
        for split in ('training', 'validation'):
            if run[name][split]['losses'] != entry[split]['losses']:
                raise ValueError('Checkpoint losses differ from history')
            metric = run[name][split]
            if len(metric['material_errors']) != len(protocol['folds'][fold - 1][split]):
                raise ValueError('Material IDs and errors are misaligned')
            if len(metric['coordinate_kl']) != settings['configurations'][configuration]['latent_dim']:
                raise ValueError('Latent dimension differs')


def train_run(model, functions, configuration, fold, seed, prepared, settings, output):
    """Original full-batch Adam updates and random-key sequence, without retraining reuse."""
    protocol = settings['protocol']
    beta = settings['configurations'][configuration]['beta']
    normalization, batches = prepared
    initialize, get_parameters, advance, measure = functions
    initialization_key, sampling_key = jax.random.split(jax.random.key(seed))
    state = initialize(model.initialize(initialization_key))
    history, best, best_parameters = [], None, None
    best_loss = np.inf
    for step in range(0, protocol['steps'] + 1, protocol['record_every']):
        if step:
            state = advance(step - protocol['record_every'], state, batches['training'], beta, sampling_key)
        parameters = get_parameters(state)
        entry = dict(step=step)
        for split, batch in batches.items():
            entry[split] = host_metrics(measure(parameters, batch, normalization.log_scale, beta))
        history.append(dict(step=step, **{split: dict(losses=entry[split]['losses']) for split in batches}))
        loss = entry['validation']['losses']['reconstruction']
        if step > 0 and loss < best_loss:
            best_loss, best, best_parameters = loss, entry, parameters
    name = f'{configuration}_fold{fold}_seed{seed}'
    checkpoints = {}
    for checkpoint, values in (('best', best_parameters), ('final', parameters)):
        path = output / 'checkpoints' / f'{name}_{checkpoint}.npz'
        path.parent.mkdir(parents=True, exist_ok=True)
        save_parameters(path, values)
        checkpoints[checkpoint] = dict(path=path.relative_to(output).as_posix(), sha256=sha256(path))
    run = dict(configuration=configuration, fold=fold, seed=seed, parameter_count=parameter_count(parameters),
               history=history, best=best, final=entry, checkpoints=checkpoints)
    validate_record(run, configuration, fold, seed, settings)
    return run

