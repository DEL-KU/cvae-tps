"""Consistent aggregation of material-grouped sensitivity experiments."""

import numpy as np

LATENT_METRICS = ('coordinate_kl', 'posterior_mean_variance', 'posterior_variance')
AGGREGATION = dict(version=2,
    losses='arithmetic mean across 15 fold/seed runs',
    material_weighted_losses='weighted by the number of materials in each split',
    property_mean='arithmetic mean of individual material RRMS across all repeats',
    property_maximum='worst individual material/repeat RRMS',
    latent_statistics='arithmetic mean of per-run coordinate statistics')


def aggregate_losses(losses, material_counts):
    """Keep the two distinct estimands explicit; primary losses weight runs equally."""
    names = ('reconstruction', 'kl', 'total')
    mean = dict(zip(names, np.mean(losses, axis=0).tolist()))
    weighted = dict(zip(names, np.average(losses, weights=material_counts, axis=0).tolist()))
    return dict(losses=mean, material_weighted_losses=weighted,
                mean_run_reconstruction=mean['reconstruction'])


def summarize_errors(rows, seeds, *, require_equal_repeats=True):
    """Equal weight per material evaluation; require equal repeats by default.

    Validation: 25 materials x 3 seeds = 75 evaluations per beta/checkpoint.
    Maximum is the worst individual material/seed, not a mean of fold maxima.
    Expanded training can opt out because additions occur in different folds.
    """
    errors = np.asarray([row['errors'] for row in rows])
    identities = sorted({row['material_id'] for row in rows})
    per_material = {}
    for identity in identities:
        values = np.array([row['errors'] for row in rows if row['material_id'] == identity])
        per_material[identity] = dict(mean=values.mean(axis=0).tolist(), maximum=values.max(axis=0).tolist(),
                                     evaluations=len(values))
    counts = {entry['evaluations'] for entry in per_material.values()}
    if require_equal_repeats and len(counts) != 1:
        raise ValueError('Material repetition counts differ; pooled means would not be material-balanced')
    per_seed = []
    for seed in seeds:
        values = np.asarray([row['errors'] for row in rows if row['seed'] == seed])
        per_seed.append(dict(seed=seed, mean=values.mean(axis=0).tolist(), maximum=values.max(axis=0).tolist()))
    worst = []
    for column in range(3):
        row = rows[int(np.argmax(errors[:, column]))]
        worst.append({key: row[key] for key in ('material_id', 'seed', 'fold', 'step')})
    return dict(mean=errors.mean(axis=0).tolist(), maximum=errors.max(axis=0).tolist(),
                seed_std=np.std([row['mean'] for row in per_seed], axis=0, ddof=1).tolist(),
                worst=worst, per_seed=per_seed, per_material=per_material,
                max_material_mean=np.max([row['mean'] for row in per_material.values()], axis=0).tolist(),
                material_evaluations=len(rows))


def summarize_configuration(selected, seeds, *, expanded_training=False):
    """Shared equal-run losses and material-balanced RRMS for every sensitivity study."""
    if len(selected) != 15:
        raise ValueError('Expected all five folds and three seeds per configuration')
    result = {}
    for checkpoint in ('best', 'final'):
        result[checkpoint] = {}
        for split in ('training', 'validation'):
            rows, stats, losses, weights = [], [], [], []
            for run in selected:
                record = run[checkpoint]
                metrics = record[split]
                ids = run['material_ids'][split]
                if len(ids) != len(metrics['material_errors']):
                    raise ValueError('Material IDs and error rows are misaligned')
                for identity, errors in zip(ids, metrics['material_errors']):
                    rows.append(dict(material_id=identity, errors=errors, fold=run['fold'],
                                     seed=run['seed'], step=record['step']))
                stats.append({key: metrics[key] for key in LATENT_METRICS})
                losses.append([metrics['losses'][key] for key in ('reconstruction', 'kl', 'total')])
                weights.append(len(ids))
            latent = {}
            order = np.argsort([-np.asarray(stat['coordinate_kl']) for stat in stats], axis=1)
            for key in LATENT_METRICS:
                values = np.asarray([stat[key] for stat in stats])
                ranked = np.take_along_axis(values, order, axis=1)
                latent[key] = dict(mean=values.mean(axis=0).tolist(), std=values.std(axis=0, ddof=1).tolist(),
                                   kl_ranked_mean=ranked.mean(axis=0).tolist(), kl_ranked_std=ranked.std(axis=0, ddof=1).tolist())
            active = np.sum(np.array([stat['posterior_mean_variance'] for stat in stats]) > .01, axis=1)
            result[checkpoint][split] = dict(
                errors=summarize_errors(rows, seeds, require_equal_repeats=not (expanded_training and split == 'training')),
                material_evaluations=rows,
                **aggregate_losses(losses, weights),
                latent=latent, mean_active_coordinates=float(active.mean()),
                active_coordinate_counts=active.tolist())
        steps = [run[checkpoint]['step'] for run in selected]
        result[checkpoint]['steps'] = dict(minimum=min(steps), mean=float(np.mean(steps)), maximum=max(steps))
    return result


def checkpoint_step_distribution(runs, budget):
    """Describe every selected step, retaining pairing and boundary selections."""
    ordered = sorted(runs, key=lambda run: (run['fold'], run['seed']))
    steps = np.array([run['best']['step'] for run in ordered])
    quantiles = dict(zip(('p10', 'q1', 'median', 'q3', 'p90'), np.percentile(steps, [10, 25, 50, 75, 90]).tolist()))
    values, counts = np.unique(steps, return_counts=True)
    return dict(minimum=int(steps.min()), mean=float(steps.mean()), maximum=int(steps.max()),
                **quantiles, at_budget=int(np.sum(steps == budget)),
                at_or_after_three_quarter_budget=int(np.sum(steps >= .75 * budget)),
                histogram={str(int(value)): int(count) for value, count in zip(values, counts)},
                fold_seed_steps=[dict(fold=run['fold'], seed=run['seed'], step=int(step)) for run, step in zip(ordered, steps)])


def run_variability(runs, checkpoint, split):
    """Keep all 15 fold/seed values; SD describes variation, not independent SE."""
    metrics = [run[checkpoint][split] for run in runs]
    values = dict(reconstruction=[metric['losses']['reconstruction'] for metric in metrics],
                  mean_error=[metric['mean_material_error'] for metric in metrics],
                  maximum_error=[metric['max_material_error'] for metric in metrics],
                  active=[int(np.sum(np.asarray(metric['posterior_mean_variance']) > .01)) for metric in metrics])
    return dict(fold_seed=[[run['fold'], run['seed']] for run in runs], values=values,
                standard_deviation={key: np.std(value, axis=0, ddof=1).tolist() for key, value in values.items()})


def summarize_runs(runs, protocol):
    """One summary per unique architecture/beta, regardless of study membership."""
    summary = {}
    for configuration in sorted({run['configuration'] for run in runs.values()}):
        selected = sorted((run for run in runs.values() if run['configuration'] == configuration),
                          key=lambda run: (run['fold'], run['seed']))
        expected = {(fold, seed) for fold in range(1, len(protocol['folds']) + 1) for seed in protocol['seeds']}
        if {(run['fold'], run['seed']) for run in selected} != expected or len(selected) != len(expected):
            raise ValueError(f'Incomplete or duplicate fold/seed pairs: {configuration}')
        selected = [{**run, 'material_ids': protocol['folds'][run['fold'] - 1]} for run in selected]
        expanded_training = protocol['augmentation'] == 'frozen expanded training datasets'
        result = summarize_configuration(selected, protocol['seeds'], expanded_training=expanded_training)
        if expanded_training:
            result['training_error_weighting'] = ('Equal weight per material/repeat evaluation; expanded '
                'identities can occur in different numbers of folds. Validation remains material-balanced.')
        counts = {run['parameter_count'] for run in selected}
        if len(counts) != 1:
            raise ValueError('Parameter counts differ within a configuration')
        result['parameter_count'] = counts.pop()
        result['best_step_distribution'] = checkpoint_step_distribution(selected, protocol['steps'])
        for checkpoint in ('best', 'final'):
            for split in ('training', 'validation'):
                metrics = result[checkpoint][split]
                # Individual evaluations already live in the canonical run records.
                del metrics['material_evaluations']
                metrics['variability'] = run_variability(selected, checkpoint, split)
                metrics['reconstruction_std'] = metrics['variability']['standard_deviation']['reconstruction']
        summary[configuration] = result
    return summary


def select_smallest(values, summaries):
    """Five-percent rule, with paired run differences for property-error review."""
    losses = {value: summaries[str(value)]['best']['validation']['losses']['reconstruction'] for value in values}
    threshold = 1.05 * min(losses.values())
    eligible = [value for value in values if losses[value] <= threshold]
    comparisons = []
    for index, smaller in enumerate(values):
        for larger in values[index + 1:]:
            left = summaries[str(smaller)]['best']['validation']['variability']
            right = summaries[str(larger)]['best']['validation']['variability']
            if left['fold_seed'] != right['fold_seed']:
                raise ValueError('Fold/seed pairing differs')
            delta = np.asarray(left['values']['reconstruction']) - np.asarray(right['values']['reconstruction'])
            errors = np.asarray(left['values']['mean_error']) - np.asarray(right['values']['mean_error'])
            comparisons.append(dict(smaller=smaller, larger=larger,
                mean_loss_reduction_percent=100. * (losses[smaller] - losses[larger]) / losses[smaller],
                paired_mean_loss_reduction=float(delta.mean()), paired_sd=float(delta.std(ddof=1)),
                improved_fold_seed_pairs=int(np.sum(delta > 0)), pairs=len(delta),
                paired_mean_RRMS_reduction=errors.mean(axis=0).tolist()))
    return dict(tolerance_percent=5., threshold=threshold, selected=min(eligible), eligible=eligible,
                minimum_validation_reconstruction=min(losses.values()), paired_comparisons=comparisons)


def property_changes(reference, candidate):
    """Review both mean and worst-repeat physical errors, with no hidden tolerance."""
    rows = []
    for column, prop in enumerate(('conductivity', 'specific_heat', 'density')):
        row = dict(property=prop)
        for statistic in ('mean', 'maximum'):
            old, new = reference[statistic][column], candidate[statistic][column]
            row.update({f'reference_{statistic}': old, f'candidate_{statistic}': new,
                        f'{statistic}_improvement_percent': None if old == 0 else 100 * (old - new) / old})
        row['mean_and_maximum_not_worse'] = (row['candidate_mean'] <= row['reference_mean']
                                            and row['candidate_maximum'] <= row['reference_maximum'])
        rows.append(row)
    return rows




def beta_assessment(values, summaries, reference):
    """Describe reconstruction minima and paired differences; no architecture rule."""
    losses = {value: summaries[str(value)]['best']['validation']['losses']['reconstruction'] for value in values}
    best = min(values, key=losses.get)
    regularized = min((value for value in values if value > 0), key=losses.get)
    base = summaries[str(reference)]['best']['validation']['variability']
    comparisons = []
    for value in values:
        candidate = summaries[str(value)]['best']['validation']['variability']
        if candidate['fold_seed'] != base['fold_seed']:
            raise ValueError('Beta fold/seed pairing differs')
        reduction = np.asarray(base['values']['reconstruction']) - candidate['values']['reconstruction']
        comparisons.append(dict(beta=value, mean_paired_reconstruction_reduction=float(reduction.mean()),
            paired_sd=float(reduction.std(ddof=1)), improved_runs=int(np.sum(reduction > 0)), runs=len(reduction)))
    return dict(method='Reconstruction minima with separate property-error and latent-statistic review; no smallest-beta rule.',
        reconstruction_minimizer=best, lowest_loss_regularized_beta=regularized,
        minimum_validation_reconstruction=losses[best], reference_beta=reference,
        reference_loss_above_minimum_percent=100 * (losses[reference] / losses[best] - 1),
        paired_vs_reference=comparisons)
