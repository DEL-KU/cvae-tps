"""Plot the representative interpolation from the saved evaluation data."""
import argparse
import json
from cvae_tps.paths import ROOT

from pathlib import Path
import numpy as np
BETAS = [0., .0001, .001]
ALPHA = np.linspace(0., 1., 11)

def plot(output, report, arrays):
    import matplotlib
    matplotlib.use('Agg')
    from cvae_tps.plotting import plt, save_figure, PROPERTY_CMAP
    from matplotlib.lines import Line2D
    from matplotlib.colors import Normalize

    colors = plt.get_cmap(PROPERTY_CMAP)(ALPHA)
    labels = [r'$k$ [W/(m K)]', r'$c_p$ [J/(kg K)]', r'$\rho$ [kg/m$^3$]']
    def example(pair, beta):
        index = next(p['path_index'] for p in report['paths']
                     if (p['pair'], p['beta'], p['fold'], p['seed']) == (pair, beta, report['fold'], report['seed']))
        return arrays[index]
    for pair_index, pair in enumerate(report['pairs']):
        fig, axes = plt.subplots(3, 3, figsize=(11, 8), sharex='col', sharey='row')
        for column, beta in enumerate(BETAS):
            a = example(pair['pair'], beta)
            for prop in range(3):
                ax = axes[prop, column]
                for index, alpha in enumerate(ALPHA):
                    ax.plot(a['temperature_K'], a['values'][index, :, prop],
                            color=colors[index], label=f'{alpha:g}')
                ax.plot(a['temperature_K'], a['source_endpoints'][0, :, prop], 'k--', label='Source A')
                ax.plot(a['temperature_K'], a['source_endpoints'][1, :, prop], 'k:', label='Source B')
                if column == 0:
                    ax.set_ylabel(labels[prop])
                if prop == 0:
                    ax.text(.04, .96, rf'$\beta = {beta:g}$', transform=ax.transAxes, va='top')
                if prop == 2:
                    ax.set_xlabel('Temperature [K]')
                ax.grid()
        fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=PROPERTY_CMAP), ax=axes,
                     label=r'$\alpha$: decoded A $\rightarrow$ decoded B', shrink=.7)
        fig.legend(handles=[Line2D([], [], color='0.3', label='Decoded interpolation'),
                            Line2D([], [], color='k', linestyle='--', label='Source A'),
                            Line2D([], [], color='k', linestyle=':', label='Source B')],
                   loc='outside upper center', ncols=3)
        stem = 'latent_interpolation' if len(report['pairs']) == 1 else f'latent_interpolation_{pair_index + 1}'
        save_figure(fig, output / stem)
        plt.close(fig)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    from cvae_tps.paths import output_directory

    args = parser.parse_args()
    args.output = output_directory(args.output, "cvae/latent_interpolation") / "figures"
    saved = json.loads((ROOT/'artifacts/cvae/summary.json').read_text(encoding='utf-8'))['interpolation_figure']
    temperature = np.asarray(saved['temperature_K'])
    source = saved['source']
    endpoints = np.stack((source['k'],source['cp'],
        np.broadcast_to(np.asarray(source['rho'])[:,None],(2,len(temperature)))),axis=-1)
    arrays,paths = [],[]
    for index,curve in enumerate(saved['curves']):
        values = np.stack((curve['k'],curve['cp'],
            np.broadcast_to(np.asarray(curve['rho'])[:,None],(len(saved['alpha']),len(temperature)))),axis=-1)
        arrays.append(dict(temperature_K=temperature,values=values,source_endpoints=endpoints))
        paths.append(dict(pair=saved['pair']['pair'],beta=curve['beta'],fold=saved['fold'],
            seed=saved['seed'],path_index=index))
    report = dict(pairs=[saved['pair']],paths=paths,fold=saved['fold'],seed=saved['seed'])
    args.output.mkdir(parents=True, exist_ok=True)
    plot(args.output, report, arrays)
