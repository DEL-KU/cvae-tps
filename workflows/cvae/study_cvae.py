"""Reproduce expanded sensitivities or the three fixed-duration final CVAE fits."""
import argparse
import json
from cvae_tps.paths import ROOT

from pathlib import Path


import jax
from cvae_tps.cvae.cross_validation import make_training_functions
from cvae_tps.cvae.experiments import prepare_folds, train_run
from cvae_tps.cvae.expanded import prepare_expanded, write_csv
from cvae_tps.cvae.final import train_final, verify_final
from cvae_tps.cvae.persistence import write_json
from cvae_tps.cvae.trajectory_vae import TrajectoryVAE


def sensitivity_rows(run, architecture):
    """One row per checkpoint/split, retaining the individual fold and seed."""
    rows = []
    for checkpoint in ('best', 'final'):
        for split in ('training', 'validation'):
            metric = run[checkpoint][split]
            row = dict(configuration=run['configuration'], latent_dim=architecture['latent_dim'],
                width=architecture['hidden_sizes'][0], depth=len(architecture['hidden_sizes']),
                beta=architecture['beta'], parameter_count=run['parameter_count'],
                fold=run['fold'], seed=run['seed'], checkpoint=checkpoint,
                step=run[checkpoint]['step'], split=split, materials=len(metric['material_errors']),
                **metric['losses'])
            for i, prop in enumerate(('k', 'cp', 'rho')):
                row[prop+'_mean_RRMS_percent'] = metric['mean_material_error'][i]
                row[prop+'_max_RRMS_percent'] = metric['max_material_error'][i]
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--settings', type=Path, default=ROOT/'configs/cvae_expanded.json')
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--source-only', action='store_true',
                        help='Use only the 20 source materials in each training fold')
    parser.add_argument('--verify', action='store_true', help='Verify the retained final checkpoint without writing results')
    parser.add_argument('--final', action='store_true', help='Train seeds 42/43/44 for the selected duration')
    parser.add_argument('--prepared', type=Path, default=ROOT/'artifacts/cvae')
    parser.add_argument('--study', action='append', choices=['latent', 'width', 'depth', 'kl'])
    parser.add_argument('--configuration', action='append')
    parser.add_argument('--fold', type=int, action='append')
    parser.add_argument('--seed', type=int, action='append')
    parser.add_argument('--output', type=Path, help='Empty destination for training; figure directory for --figures')
    parser.add_argument('--figures', action='store_true', help='Plot the saved sensitivity CSV without training')
    from cvae_tps.paths import output_directory

    args = parser.parse_args()
    if args.source_only and (not args.train or args.final):
        parser.error('--source-only requires cross-validation training')
    if args.verify:
        if args.train or args.figures:
            parser.error('Use --verify separately from training or plotting')
        print(json.dumps(verify_final(args.prepared), indent=2))
        return
    if not args.train and not args.figures:
        parser.print_help()
        return
    if args.train and args.figures:
        parser.error('Use --train and --figures separately')
    if args.figures:
        if args.final or args.study or args.configuration or args.fold or args.seed:
            parser.error('--figures uses the complete saved expanded sensitivity table')
        from workflows.cvae.plot_cvae_sensitivity import plot_figure, read_results
        plot_figure(read_results(args.prepared), output_directory(args.output, 'cvae/sensitivity') / 'figures')
        return
    output = output_directory(args.output, 'cvae/final' if args.final else 'cvae/sensitivity')
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error('--output must be empty; retained results are never overwritten')
    if args.final:
        if args.study or args.configuration or args.fold or args.seed:
            parser.error('--final uses the fixed architecture and all three seeds')
        train_final(args.prepared, output)
        return
    jax.config.update('jax_enable_x64', True)
    source_settings = json.loads(args.settings.read_text())
    names = args.study or list(source_settings['studies'])
    configurations = args.configuration or sorted({key for name in names
        for key in source_settings['studies'][name]['configurations']})
    if not set(configurations) <= set(source_settings['configurations']):
        parser.error('Unknown configuration')
    if args.source_only:
        settings, prepared = source_settings, prepare_folds(ROOT, source_settings)
    else:
        settings, prepared = prepare_expanded(source_settings)
    protocol = settings['protocol']
    folds = args.fold or list(range(1, len(prepared)+1))
    seeds = args.seed or protocol['seeds']
    if not set(folds) <= set(range(1, len(prepared)+1)) or not set(seeds) <= set(protocol['seeds']):
        parser.error('Fold or seed is outside the recorded protocol')
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/'settings.json', settings)
    rows = []
    for configuration in configurations:
        architecture = settings['configurations'][configuration]
        model = TrajectoryVAE(architecture['latent_dim'], tuple(architecture['hidden_sizes']))
        functions = make_training_functions(model, protocol['learning_rate'], protocol['record_every'])
        for fold in folds:
            for seed in seeds:
                run = train_run(model, functions, configuration, fold, seed, prepared[fold-1], settings, output)
                write_json(output / f'{configuration}_fold{fold}_seed{seed}.json', run)
                rows.extend(sensitivity_rows(run, architecture))
                write_csv(output/'sensitivity.csv', rows)
                print(f'Completed {configuration}, fold {fold}, seed {seed}', flush=True)


if __name__ == '__main__':
    main()
