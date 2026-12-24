"""Check paired CVAE sweeps, audit held-out trajectories and prepare a final fit."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import jax
import numpy as np

from cvae_tps.cvae.dataset import sample_catalog
from cvae_tps.cvae.expanded import prepare_expanded
from cvae_tps.cvae.experiments import validate_record
from cvae_tps.cvae.reporting import beta_assessment, property_changes, select_smallest, summarize_runs
from cvae_tps.cvae.final import (
    REFERENCE, enthalpy_increment, make_decoder, relative_rms_error, temperature_grids,
)
from cvae_tps.cvae.persistence import checkpoint_path, load_parameters, write_json
from cvae_tps.cvae.trajectory_data import TrajectoryNormalization, prepare_batch
from cvae_tps.cvae.trajectory_vae import TrajectoryVAE
from cvae_tps.material_models.catalog import evaluate_material, load_catalog
from cvae_tps.paths import ROOT, output_directory
from workflows.cvae.prepare_final_cvae import build_catalog, training_plan


PAIRS = {
    'ceramics': ('myers2000_aetb8', 'myers2000_aetb12'),
    'metals': ('myers2000_ti64', 'williams1992_al2219'),
    'polymers': ('hanemann2025_pekk_a', 'kurz2021_peek_plate'),
    'metal_ceramic': ('myers2000_ti64', 'myers2000_aetb12'),
    'polymer_metal': ('hanemann2025_pekk_a', 'williams1992_al2219'),
}


def caloric_errors(catalog, held_out, decode, mean, parameters):
    for key in held_out:
        material = catalog[key]
        bounds = material.bounds
        t = temperature_grids(bounds)['above_reference']
        t = t[t > REFERENCE]
        cp = lambda x: np.asarray(decode(parameters, mean[key], np.asarray(bounds), x))
        yield 'cp', key, relative_rms_error(material.heat_capacity(t), cp(t))
        if bounds[0] <= REFERENCE:
            target = material.enthalpy(t) - material.enthalpy(REFERENCE)
            yield 'delta_h', key, relative_rms_error(target, enthalpy_increment(cp, t, bounds))


def interpolation(catalog, model, parameters, norm, mean, pair):
    a, b = PAIRS[pair]
    bounds = (max(catalog[a].bounds[0], catalog[b].bounds[0]),
              min(catalog[a].bounds[1], catalog[b].bounds[1]))
    alpha = np.linspace(0., 1., 11)
    t = np.linspace(*bounds, 201)
    z = (1 - alpha[:, None]) * mean[a] + alpha[:, None] * mean[b]
    thermal, rho, _ = model.decode(parameters, z,
        norm.normalize_temperature(np.broadcast_to(t, (len(z), len(t)))),
        norm.normalize_temperature(np.broadcast_to(bounds, (len(z), 2))))
    thermal, rho = norm.inverse_properties(thermal, rho)
    return t, alpha, dict(k=np.asarray(thermal[..., 0]), cp=np.asarray(thermal[..., 1]), rho=np.asarray(rho))


def diagnose(settings, source, expanded):
    catalog = load_catalog()
    selected = settings[1]['selected']
    arch = settings[1]['configurations'][selected]
    model = TrajectoryVAE(arch['latent_dim'], tuple(arch['hidden_sizes']))
    samples = sample_catalog(catalog, settings[1]['protocol']['samples_per_material'])
    caloric, excursions = defaultdict(list), defaultdict(list)
    example = dict(pair=dict(pair='metal_ceramic'), fold=4, seed=42, curves=[])
    for i, (folder, cfg) in enumerate(zip((source, expanded), settings)):
        keys = cfg['studies']['kl']['configurations'] if i else [selected]
        for fold, split in enumerate(cfg['protocol']['folds'], 1):
            if split['validation'] != settings[0]['protocol']['folds'][fold-1]['validation']:
                raise ValueError('Source and augmented validation identities differ')
            n = cfg['normalizations'][str(fold)]
            norm = TrajectoryNormalization(tuple(n['temperature_bounds_K']),
                                           np.asarray(n['log_mean']), np.asarray(n['log_scale']))
            batch = prepare_batch(samples, norm)
            decode = make_decoder(model, norm)
            for seed in cfg['protocol']['seeds']:
                for key in keys:
                    run = json.loads((folder / f'{key}_fold{fold}_seed{seed}.json').read_bytes())
                    params = load_parameters(checkpoint_path(run['checkpoints']['best'], folder), model)
                    z, _ = model.encode(params, batch['samples'], batch['density'], batch['valid_mask'])
                    mean = dict(zip((s.material_id for s in samples), np.asarray(z)))
                    if key == selected:
                        for prop, identity, error in caloric_errors(catalog, split['validation'], decode, mean, params):
                            caloric[('expanded' if i else 'source', prop)].append((identity, error))
                    if not i:
                        continue
                    beta = cfg['configurations'][key]['beta']
                    for pair, ids in PAIRS.items():
                        t, alpha, values = interpolation(catalog, model, params, norm, mean, pair)
                        for prop, v in values.items():
                            if not np.isfinite(v).all() or np.any(v <= 0):
                                raise ValueError('Invalid interpolation')
                            low, high = np.minimum(v[0], v[-1]), np.maximum(v[0], v[-1])
                            overshoot = max(np.max((v-high)/high), np.max((low-v)/low))
                            excursions[beta, prop].append(float(100 * overshoot))
                        if (pair, fold, seed) == ('metal_ceramic', example['fold'], example['seed']):
                            endpoints = [evaluate_material(catalog[identity], t) for identity in ids]
                            example['pair'].update(material_A=ids[0], material_B=ids[1])
                            example.update(temperature_K=t.tolist(), alpha=alpha.tolist(), source=dict(
                                k=[m['k_W_mK'].tolist() for m in endpoints],
                                cp=[m['cp_J_kgK'].tolist() for m in endpoints],
                                rho=[catalog[a].density for a in ids]))
                            example['curves'].append(dict(beta=beta, **{k:v.tolist() for k,v in values.items()}))
    rows = [dict(dataset=label, metric=prop, interval='above_reference',
                 materials=len({key for key, _ in data}), material_seed_evaluations=len(data),
                 mean_RRMS_percent=float(np.mean([v for _, v in data])),
                 maximum_RRMS_percent=float(max(v for _, v in data)))
            for (label, prop), data in caloric.items()]
    kl = dict(pairs=PAIRS, definition='Largest relative excursion beyond the decoded endpoint interval at fixed temperature. 11 mixture fractions and 201 shared temperatures per path.',
              summary=[dict(property=prop, beta=beta, paths=len(values), overshooting_paths=sum(v>1e-10 for v in values),
                            mean_max_percent=float(np.mean(values)), worst_percent=max(values))
                       for (beta, prop), values in sorted(excursions.items())])
    return dict(cp_enthalpy=dict(reference_temperature_K=REFERENCE, summary=rows),
                kl_interpolation=kl, interpolation_figure=example)


def read_sweep(folder, settings):
    """Validate every fold/seed history and its paired checkpoints before aggregation."""
    runs = {}
    for path in sorted(folder.glob('dz*_fold*_seed*.json')):
        run = json.loads(path.read_bytes())
        key, fold, seed = run['configuration'], run['fold'], run['seed']
        if path.stem != f'{key}_fold{fold}_seed{seed}':
            raise ValueError(f'Mislabeled training record {path}')
        validate_record(run, key, fold, seed, settings)
        for checkpoint in run['checkpoints'].values():
            checkpoint_path(checkpoint, folder)
        runs[path.stem] = run
    stats = summarize_runs(runs, settings['protocol'])
    selected = settings['selected']
    histories = [r['history'] for r in runs.values() if r['configuration'] == selected]
    if histories:
        stats[selected]['mean_validation_curve'] = [
            dict(step=entries[0]['step'], reconstruction=float(np.mean([
                entry['validation']['losses']['reconstruction'] for entry in entries])))
            for entries in zip(*histories, strict=True)]
    return stats


def fold_seed_effects(metrics, protocol):
    """Partition the balanced fold-by-seed table of validation losses."""
    loss = np.asarray(metrics['variability']['values']['reconstruction']).reshape(
        len(protocol['folds']), len(protocol['seeds']))
    grand = loss.mean()
    residual = loss - loss.mean(axis=0, keepdims=True) - loss.mean(axis=1, keepdims=True) + grand
    ss = dict(fold=float(loss.shape[1] * ((loss.mean(axis=1)-grand)**2).sum()),
              seed=float(loss.shape[0] * ((loss.mean(axis=0)-grand)**2).sum()),
              interaction=float((residual**2).sum()))
    return dict(percent={k: 100*v/sum(ss.values()) for k, v in ss.items()},
                sums_of_squares=ss, loss_by_fold_seed=loss.tolist())


def validation_summary(source, expanded, settings):
    cfg = settings[1]
    protocol = cfg['protocol']
    selected = cfg['selected']
    arch = cfg['configurations'][selected]
    stats = [read_sweep(folder, configuration)
             for folder, configuration in zip((source, expanded), settings)]
    if set(stats[1]) != set(cfg['configurations']) or selected not in stats[0]:
        raise ValueError('Missing source baseline or incomplete expanded sweep')
    best = stats[1][selected]['best_step_distribution']
    duration = dict(runs=len(best['fold_seed_steps']), minimum=best['minimum'],
        first_quartile=best['q1'], median=best['median'], third_quartile=best['q3'],
        maximum=best['maximum'], interquartile_range=best['q3']-best['q1'],
        quantile_method='linear interpolation (NumPy method=linear)',
        steps_by_fold_seed=best['fold_seed_steps'],
        mean_validation_curve=stats[1][selected]['mean_validation_curve'])
    selection = {}
    for name, study in cfg['studies'].items():
        values = study['values']
        summaries = {str(v): stats[1][key] for v, key in zip(values, study['configurations'])}
        result = (beta_assessment(values, summaries, arch['beta']) if name == 'kl'
                  else select_smallest(values, summaries))
        selection[name] = {k: v for k, v in result.items() if not k.startswith('paired')}
    for name, value in [('latent', arch['latent_dim']), ('width', arch['hidden_sizes'][0]),
                        ('depth', len(arch['hidden_sizes']))]:
        if selection[name]['selected'] != value:
            raise ValueError(f'{name} selection changed. Review the architecture before final training.')
    effects = {f'{label}/{key}': fold_seed_effects(data['best']['validation'], protocol)
               for label, results in zip(('source', 'expanded'), stats) for key, data in results.items()}
    n = sum(len(fold['validation']) for fold in protocol['folds'])
    errors = [results[selected]['best']['validation']['errors'] for results in stats]
    return dict(parameter_count=stats[1][selected]['parameter_count'], final_duration=duration,
        selection=selection, material_fold_vs_seed=dict(
            estimator='Two-way sums of squares of best validation reconstruction losses over five folds and three seeds, within each configuration.',
            results=effects),
        original_vs_expanded=dict(configuration=selected, validation_materials=n,
            material_seed_evaluations=n*len(protocol['seeds']), metrics=property_changes(*errors)),
        validation_folds=protocol['folds'],
        validation_protocol=dict(split_seed=protocol['split_seed'], seeds=protocol['seeds'],
            record_every=protocol['record_every'], steps=protocol['steps'], architecture=arch,
            folds=len(protocol['folds']), source_models=n))


def prepare_fit(source, expanded, output):
    jax.config.update('jax_enable_x64', True)
    settings = [json.loads((folder / 'settings.json').read_bytes()) for folder in (source, expanded)]
    baseline = json.loads((ROOT / 'configs/cvae_studies.json').read_bytes())
    augmented, _ = prepare_expanded(json.loads((ROOT / 'configs/cvae_expanded.json').read_bytes()))
    for actual, expected in zip(settings, (baseline, augmented)):
        for field in ('protocol', 'normalizations', 'selected'):
            if actual[field] != expected[field]:
                raise ValueError(f'Stale or mismatched {field} in validation sweep')
        for key, arch in actual['configurations'].items():
            if arch != expected['configurations'][key]:
                raise ValueError(f'Mismatched architecture for {key}')
    summary = validation_summary(source, expanded, settings)
    summary.update(diagnose(settings, source, expanded))
    summary['conventions'] = dict(property_order=['k', 'cp', 'rho'],
        errors='RRMS percent, averaged over material errors with maximum over individual material/seed evaluations',
        validation='Five identity folds and seeds 42/43/44. Validation reconstruction selects checkpoints.',
        final=f"In-sample posterior-mean reconstruction of 35 materials at step {int(summary['final_duration']['median'])}",
        enthalpy='Increment relative to 298.15 K over supported temperatures strictly above the reference')
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'catalog.json', build_catalog())
    write_json(output / 'training_plan.json', training_plan(output / 'catalog.json', augmented, summary))
    write_json(output / 'summary.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--expanded', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    prepare_fit(args.source, args.expanded, output_directory(args.output, 'cvae/validated'))
