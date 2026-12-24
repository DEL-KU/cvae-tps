"""Export the sensitivity figure from saved expanded-dataset results only."""

import json
from cvae_tps.paths import ROOT

import argparse
from pathlib import Path


import numpy as np
from matplotlib.lines import Line2D
from cvae_tps.plotting import plt


STUDIES = (
    ('latent', 'Latent dimension', 'latent_dim', [2, 3, 4, 6, 8], 3),
    ('width', 'Hidden width', 'width', [16, 32, 64, 128], 32),
    ('depth', 'Network depth', 'depth', [1, 2, 3], 1),
    ('kl', 'KL weight', 'beta', [0, .0001, .001, .01], .001),
)
KL_WEIGHT_SYMBOL = r'\beta_{\mathrm{KL}}^{}'


def read_results(directory=ROOT / 'artifacts/cvae'):
    import csv
    settings = json.loads((ROOT/'configs/cvae_expanded.json').read_text())
    with (directory/'sensitivity.csv').open() as stream:
        rows = [r for r in csv.DictReader(stream) if r['checkpoint']=='best' and r['split']=='validation']
    studies = []
    for name,title,axis,values,chosen in STUDIES:
        configurations = settings['studies'][name]['configurations']
        observations = []
        for configuration in configurations:
            selected = sorted((r for r in rows if r['configuration']==configuration),
                              key=lambda r:(int(r['fold']),int(r['seed'])))
            assert len(selected)==15
            assert {(int(r['fold']),int(r['seed'])) for r in selected} == {(f,s) for f in range(1,6) for s in (42,43,44)}
            observations.append([float(r['reconstruction']) for r in selected])
        observations = np.asarray(observations)
        studies.append(dict(name=name,title=title,axis=axis,values=values,selected=chosen,
            architecture=settings['configurations'][configurations[0]], observations=observations,
            means=observations.mean(axis=1),deviations=observations.std(axis=1,ddof=1)))
    return studies


def fixed_parameters(study):
    architecture = study['architecture']
    parameters = [('latent_dim', r'd_z', architecture['latent_dim']),
                  ('depth', 'L', len(architecture['hidden_sizes'])),
                  ('width', 'w', architecture['hidden_sizes'][0]),
                  ('beta', KL_WEIGHT_SYMBOL, architecture['beta'])]
    return r',\; '.join(f'{symbol}={number(value)}' for axis, symbol, value in parameters if axis != study['axis'])


def number(value):
    return {0.0001: r'10^{-4}', 0.001: r'10^{-3}', 0.01: r'10^{-2}'}.get(value, f'{value:g}')


@plt.rc_context({
    'text.usetex': False, 'font.serif': ['cmr10'], 'mathtext.fontset': 'cm',
    'font.size': 10, 'axes.labelsize': 10, 'axes.titlesize': 11,
    'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
    'axes.edgecolor': 'black', 'axes.linewidth': .8,
    'axes.formatter.use_mathtext': True, 'axes.unicode_minus': False,
    'lines.linewidth': 1.3, 'lines.markersize': 4.5, 'pdf.fonttype': 42,
})
def plot_figure(studies, output):
    output.mkdir(parents=True, exist_ok=True)
    blue, orange, gray = '#0072B2', '#D55E00', '#696969'
    figure, axes = plt.subplots(2, 2, figsize=(7.2, 6.1), sharey=True, layout='none')
    figure.subplots_adjust(left=.105, right=.98, bottom=.095, top=.84, hspace=.57, wspace=.15)
    upper_limit = 1.12 * max(study['observations'].max() for study in studies)
    lower_limit = min(0., min((s['means'] - s['deviations']).min() for s in studies)) - .0005
    for letter, axis, study in zip('abcd', axes.flat, studies):
        values = study['values']
        categorical = study['axis'] == 'beta'
        positions = np.arange(len(values)) if categorical else np.asarray(values)
        means, deviations = study['means'], study['deviations']
        # Fixed offsets preserve fold/seed ordering and change only horizontal display positions.
        offsets = np.linspace(-.12, .12, study['observations'].shape[1])
        observation_positions = (positions[:, None] * 2. ** offsets if study['axis'] == 'width'
                                 else positions[:, None] + offsets)
        axis.scatter(observation_positions, study['observations'], s=12, color='#4c5663',
                     alpha=.42, edgecolors='none', zorder=2)
        if not categorical:
            threshold = 1.05 * min(means)
            axis.axhline(threshold, color=gray, linestyle=(0, (4, 3)), linewidth=1., zorder=1)
        axis.errorbar(positions, means, yerr=deviations, fmt='o-', color=blue,
                      ecolor=blue, elinewidth=1., capsize=3, capthick=1., zorder=3)
        index = values.index(study['selected'])
        axis.errorbar(positions[index], means[index], yerr=deviations[index], fmt='D',
                      color=orange, markeredgecolor='white', markeredgewidth=.6,
                      markersize=7, elinewidth=1.5, capsize=4, capthick=1.5, zorder=4)
        if study['axis'] == 'width':
            axis.set_xscale('log', base=2)
        axis.set_xticks(positions, [f'${number(value)}$' for value in values])
        labels = {'depth': 'Hidden layers, $L$', 'width': 'Hidden width, $w$',
                  'latent_dim': 'Latent dimension, $d_z$', 'beta': f'KL weight, ${KL_WEIGHT_SYMBOL}$'}
        axis.set_xlabel(labels[study['axis']])
        axis.set_title(f'({letter}) {study["title"]}', loc='left', pad=28)
        axis.text(0., 1.055, '$' + fixed_parameters(study) + '$',
                  transform=axis.transAxes, fontsize=9, va='bottom')
        if categorical:
            axis.text(.04, .96, 'Selection: reconstruction + interpolation\n'
                      '(not minimum reconstruction loss alone)', transform=axis.transAxes,
                      fontsize=7.5, va='top', linespacing=1.25)
        axis.set_ylim(lower_limit, upper_limit)
        axis.set_yticks(np.arange(0., upper_limit, .005))
        axis.margins(x=.14)
        axis.grid(axis='y', color='#e4e4e4', linewidth=.6, zorder=0)
        axis.spines[['top', 'right']].set_visible(False)
        axis.tick_params(direction='out', length=3)
    for axis in axes[:, 0]:
        axis.set_ylabel(r'Validation reconstruction loss, $\mathcal{L}_{\mathrm{rec}}$')
    handles = [Line2D([], [], color=blue, marker='o', label=r'Mean $\pm$ SD (15 runs)'),
               Line2D([], [], color='#4c5663', marker='o', markersize=3.5, alpha=.42,
                      markeredgewidth=0., linestyle='none', label='Individual fold/seed'),
               Line2D([], [], color=orange, marker='D', linestyle='none', label='Selected'),
               Line2D([], [], color=gray, linestyle='--', label=r'$1.05\,\times$ minimum mean (a-c)')]
    figure.legend(handles=handles, loc='upper center', bbox_to_anchor=(.52, 1.005),
                  ncol=2, frameon=False, columnspacing=2., handlelength=1.8)
    figure.savefig(output / 'architecture_sensitivity.pdf', dpi=600,
                   bbox_inches='tight', pad_inches=.04)
    plt.close(figure)


def main():
    from cvae_tps.paths import output_directory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = output_directory(args.output, "cvae/sensitivity")
    output.mkdir(parents=True, exist_ok=True)
    studies = read_results()
    plot_figure(studies, output / "figures")
    for study in studies:
        print(f'{study["title"]}: selected {study["selected"]}; '
              f'means={study["means"].tolist()}; sample SD={study["deviations"].tolist()}')
    print(f'Wrote expanded-only PDF to {output / "figures"}')


if __name__ == '__main__':
    main()
