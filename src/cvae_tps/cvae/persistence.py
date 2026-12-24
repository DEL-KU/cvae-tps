"""JSON records and named, pickle-free model parameter arrays."""

import json
import hashlib
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np


def checkpoint_path(record, directory):
    """Resolve a local checkpoint and verify its recorded hash."""
    path = Path(directory) / record['path']
    if sha256(path) != record['sha256']:
        raise ValueError(f'Checkpoint hash changed: {path}')
    return path


def write_json(path, contents):
    path.write_text(json.dumps(contents, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def save_parameters(path, parameters):
    """Store named weight/bias arrays without pickle; architecture is in report."""
    arrays = {f'{network}_{index}_{name}': np.asarray(values)
              for network, layers in parameters.items()
              for index, layer in enumerate(layers) for name, values in layer.items()}
    np.savez_compressed(path, **arrays)


def save_model(path, parameters, metadata):
    """Save a self-contained JAX checkpoint (NPZ container, including for .pt)."""
    arrays = {f'{network}_{index}_{name}': np.asarray(values)
              for network, layers in parameters.items()
              for index, layer in enumerate(layers) for name, values in layer.items()}
    if metadata['parameter_count'] != parameter_count(parameters):
        raise ValueError('Checkpoint parameter count differs from metadata')
    with Path(path).open('wb') as stream:
        np.savez_compressed(stream, __metadata__=json.dumps(metadata, allow_nan=False), **arrays)


def load_model(path):
    """Return model, parameters, saved preprocessing, and training metadata."""
    from .trajectory_data import TrajectoryNormalization
    from .trajectory_vae import TrajectoryVAE
    with np.load(path, allow_pickle=False) as arrays:
        metadata = json.loads(str(arrays['__metadata__']))
    if metadata['format'] != 'cvae-jax-npz-v1' or metadata['dtype'] != 'float64':
        raise ValueError('Unsupported checkpoint format or precision')
    architecture = metadata['architecture']
    if architecture['activation'] != 'silu':
        raise ValueError('Unsupported checkpoint activation')
    jax.config.update('jax_enable_x64', True)
    model = TrajectoryVAE(architecture['latent_dim'], tuple(architecture['hidden_sizes']))
    parameters = load_parameters(path, model)
    if parameter_count(parameters) != metadata['parameter_count']:
        raise ValueError('Checkpoint parameter count differs from metadata')
    preprocessing = metadata['preprocessing']
    normalization = TrajectoryNormalization(tuple(preprocessing['temperature_bounds_K']),
        np.asarray(preprocessing['log_mean']), np.asarray(preprocessing['log_scale']))
    return model, parameters, normalization, metadata


def normalization_record(normalization):
    return dict(temperature_bounds_K=list(normalization.temperature_bounds),
                log_mean=normalization.log_mean.tolist(), log_scale=normalization.log_scale.tolist(),
                property_order=['k', 'cp', 'rho'])


def matches_normalization(normalization, record):
    """Allow one float64 step in log reductions across Windows and Linux."""
    actual = normalization_record(normalization)
    if actual.keys() != record.keys():
        return False
    for key in ('log_mean', 'log_scale'):
        values = np.asarray(actual.pop(key))
        expected = np.asarray(record[key])
        if values.shape != expected.shape or not np.isfinite(expected).all():
            return False
        if not np.all(np.nextafter(values, expected) == expected):
            return False
    return all(value == record[key] for key, value in actual.items())


def parameter_count(parameters):
    """Count every trainable weight and bias once."""
    return sum(array.size for array in jax.tree.leaves(parameters))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_parameters(path, model):
    """Validate checkpoint array names/shapes against the configured architecture."""
    parameters = model.initialize(jax.random.key(0))
    with np.load(path, allow_pickle=False) as arrays:
        expected = {f'{network}_{index}_{name}'
                    for network, layers in parameters.items()
                    for index, layer in enumerate(layers) for name in layer}
        if set(arrays.files) - {'__metadata__'} != expected:
            raise ValueError('Checkpoint array names differ from model')
        for network, layers in parameters.items():
            for index, layer in enumerate(layers):
                for name, value in layer.items():
                    saved = arrays[f'{network}_{index}_{name}']
                    if saved.shape != value.shape or not np.isfinite(saved).all():
                        raise ValueError('Checkpoint shape or values are invalid')
                    layer[name] = jnp.asarray(saved)
    return parameters
