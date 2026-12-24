"""Export a coefficient audit table from the saved donor library (no refitting)."""

from copy import deepcopy
import json
from cvae_tps.paths import ROOT

import argparse
from pathlib import Path


import jax
import numpy as np
from cvae_tps.material_models.table_curves import evaluate_curve

RESULTS = ROOT/'artifacts/materials'


def tex(text):
    replacements = {'&': r'\&', '%': r'\%', '_': r'\_', '#': r'\#'}
    return ''.join(replacements.get(c, c) for c in text)


def number(value):
    value = f'{value:.9g}'
    if 'e' in value:
        mantissa, exponent = value.split('e')
        value = mantissa + r'\times10^{' + str(int(exponent)) + '}'
    return r'\ensuremath{' + value + '}'


def vector(values):
    return r'\([' + r',\allowbreak '.join(number(v) for v in values) + r']\)'


def knots(curve):
    # Separate inline math pairs allow ordinary line wrapping between pairs.
    return ', '.join(r'\((' + number(t) + ', ' + number(y) + r')\)'
                     for t, y in zip(curve['temperature_K'], curve['values']))


def parameters(curve):
    kind = curve['kind']
    if kind in ('quadratic', 'quartic'):
        return rf'$\mathrm{{B}}_{{{curve["degree"]}}}$: ' + vector(curve['bernstein_coefficients'])
    if kind == 'shomate':
        result = r'$\mathrm{S}$: ' + vector(curve['coefficients'])
        if 'fit_temperature_range_K' in curve:
            lo, hi = curve['fit_temperature_range_K']
            result += r'\par Fit interval: ' + number(lo) + '--' + number(hi) + r'~K.'
        if curve['status'] == 'source_constant_retained':
            result += r'\par Retained source constant; no fit.'
        return result
    if kind == 'polynomial':
        return r'$\mathrm{P}_3$ (Kelvin powers): ' + vector(curve['coefficients'])
    if kind == 'piecewise_linear':
        result = r'$\mathrm{L}$: ' + knots(curve)
        if 'rejected_fit' in curve:
            result += r'\par Source interpolation retained after rejection of the Shomate fit.'
        return result
    if kind == 'diffusivity_product':
        return (r'$k=\rho c_p\alpha_{\perp}$; $\alpha_{\perp}=\mathrm{L}$ with '
                r'$(T_i,\alpha_i)$: ' + knots(curve['alpha']))
    raise ValueError(f'Unsupported table representation: {kind}')


def rounded_curve(curve):
    """Reconstruct from the printed precision for a numerical export check."""
    result = deepcopy(curve)
    for key in ('coefficients', 'bernstein_coefficients', 'temperature_K', 'values'):
        if key in result:
            result[key] = [float(f'{v:.9g}') for v in result[key]]
    for key in ('value', 'density'):
        if key in result:
            result[key] = float(f'{result[key]:.9g}')
    for key in ('cp', 'alpha'):
        if key in result:
            result[key] = rounded_curve(result[key])
    return result


def main():
    from cvae_tps.paths import output_directory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = output_directory(args.output, "materials/coefficients")
    output.mkdir(parents=True, exist_ok=True)
    jax.config.update('jax_enable_x64', True)
    library = json.loads((RESULTS/'donor_library.json').read_text(encoding='utf-8'))
    donors = library['donors']
    if len(donors) != 25 or not all(d['all_properties_evaluable'] for d in donors):
        raise ValueError('The export expects the 25 current evaluable source models')
    text = [r'''% Requires amsmath, array, booktabs and longtable.
\subsection*{Coefficients and retained source parameters}
The coefficients in Table~\ref{tab:material_coefficients} correspond to the
25 explicitly paired source models. All temperatures are in kelvin; conductivity,
heat capacity, density, diffusivity, and specific enthalpy use
$\mathrm{W/(m\,K)}$, $\mathrm{J/(kg\,K)}$, $\mathrm{kg/m^3}$,
$\mathrm{m^2/s}$, and $\mathrm{J/kg}$, respectively. Coefficient vectors are
listed in ascending index order, with nine significant digits. The listed
interval bounds evaluation; no extrapolation is supplied.

For empirical polynomial fits, $\mathrm{B}_n$ denotes
\[
 q(T)=\sum_{i=0}^{n}b_i\binom{n}{i}x^i(1-x)^{n-i},
 \qquad x=\frac{T-T_{\min}}{T_{\max}-T_{\min}}.
\]
Thus $\mathrm{B}_2$ and $\mathrm{B}_4$ are exactly the quadratic and quartic
polynomial forms in Table~\ref{tab:thermal_augmentation}, expressed in the
Bernstein basis, with $q\in\{k,c_p\}$. Coefficients have the units of $q$.
For $\mathrm{S}$, the mass-specific Shomate vector is
$(s_0,s_1,s_2,s_3,s_4)=(A/M,B/M,C/M,D/M,E/M)$ and
\[
 c_p(T)=s_0+s_1t+s_2t^2+s_3t^3+s_4/t^2,
 \qquad t=T/(1000\,\mathrm{K}).
\]
No molar mass is assigned to a mixture or composite. For $\mathrm{P}_3$,
$p(T)=\sum_{i=0}^{3}p_iT^i$ uses the retained published Kelvin coefficients;
$p_i$ has the property unit multiplied by $\mathrm{K}^{-i}$.
For $\mathrm{L}$, the listed pairs $(T_i,p_i)$ uniquely specify the
piecewise-linear rule
\[
 p(T)=p_i+\frac{p_{i+1}-p_i}{T_{i+1}-T_i}(T-T_i),
 \qquad T_i\leq T\leq T_{i+1}.
\]
Full source knot sets are retained, including points outside the evaluation
interval needed to preserve the source representation. For the carbon--carbon
entries, $\mathrm{L}$ interpolates the matched through-thickness diffusivity;
conductivity is calculated as $k=\alpha_{\perp}\rho c_p$. These conductivity
curves have no independently fitted polynomial coefficient vector.
Density is constant, and $h(T)=\int_{T_0}^{T}c_p(\theta)\,d\theta$ with
$h(T_0)=0$ for every entry; $T_0$ is listed with density.

Both empirical conductivity and heat-capacity fits are screened against source
interpolation on the evaluation interval using 5\% relative RMS and 15\%
maximum absolute relative error limits, together with positivity. Ti-6Al-4V
heat capacity uses a positive fourth-order polynomial over 33.33--1144.44~K;
the cubic fails the screen on this interval. Its quartic representation errors
are 2.16\% RMS and 9.01\% maximum.
Shomate fit intervals may exceed the paired evaluation interval and are
reported separately. Their coefficients remain candidates pending assessment
of phase applicability and predictive accuracy. Five coefficients are fitted
to only five source points for RCG and Al-2219; their near-zero fitting
residuals do not provide independent validation. The constant Nomex heat
capacity is retained without a fit. These parameterizations represent
particular source states; they do not establish family-wide applicability or
validated donor transfer.

\begingroup
\small
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.05}
\begin{longtable}{@{}>{\raggedright\arraybackslash}p{0.23\textwidth}
>{\raggedright\arraybackslash}p{0.08\textwidth}
>{\raggedright\arraybackslash}p{0.20\textwidth}
>{\raggedright\arraybackslash}p{\dimexpr0.49\textwidth-18pt\relax}@{}}
\caption{Coefficients and source parameters for the 25 paired thermal models.
Empirical conductivity fits use $\mathrm{B}_2$ or $\mathrm{B}_4$;
Ti-6Al-4V heat capacity also uses $\mathrm{B}_4$;
$\mathrm{S}$ denotes the mass-specific Shomate form, $\mathrm{P}_3$ a published
Kelvin cubic, and $\mathrm{L}$ retained interpolation knots. These are
representations of source data, not independent experimental validation.}
\label{tab:material_coefficients}\\
\toprule
Material (family) & Property & Evaluation interval (K) & Coefficients or source parameters \\
\midrule
\endfirsthead
\multicolumn{4}{l}{\tablename\ \thetable\ --- continued}\\
\toprule
Material (family) & Property & Evaluation interval (K) & Coefficients or source parameters \\
\midrule
\endhead
\midrule
\multicolumn{4}{r}{Continued on next page}\\
\endfoot
\bottomrule
\endlastfoot
''']
    max_rounding_error = 0.
    for donor in donors:
        text.append('% Model ID: '+donor['model_id']+'\n')
        material = tex(donor['material']) + ' (' + donor['family_id'] + ')'
        lo, hi = donor['temperature_range_K']
        interval = number(lo)+'--'+number(hi)
        for prop in ('k', 'cp'):
            curve = donor['properties'][prop]
            grid = np.linspace(lo, hi, 301)
            original = np.asarray(evaluate_curve(curve, grid))
            printed = np.asarray(evaluate_curve(rounded_curve(curve), grid))
            relative = np.max(np.abs(printed/original-1))
            if not np.isfinite(relative) or relative > 1e-5:
                raise ValueError(f'Insufficient printed precision: {donor["model_id"]} {prop}')
            max_rounding_error = max(max_rounding_error, float(relative))
            label = '$k$' if prop == 'k' else '$c_p$'
            # Allow page breaks between rows; repeat the material to avoid ambiguous continuations.
            text.append(' & '.join([material, label, interval, parameters(curve)]) + r' \\'+'\n')
        rho = donor['properties']['rho']['value']
        reference = donor['properties']['h']['reference_temperature_K']
        if donor['properties']['h']['reference_enthalpy_J_kg'] != 0:
            raise ValueError('Update the table convention for nonzero reference enthalpy')
        text.append(' & '.join([material, r'$\rho,h$', interval,
                    r'$\rho_{\mathrm{ref}}=$ '+number(rho)+r'; $T_0=$ '+number(reference)+r'~K; $h(T_0)=0$.'])
                    + r' \\ \addlinespace'+'\n')
    text.append('\\end{longtable}\n\\endgroup\n')
    coefficients = ''.join(text)
    (output/'material_coefficients.tex').write_text(coefficients, encoding='utf-8')
    print(f'Exported {len(donors)} materials, {3*len(donors)} property rows.')
    print(f'Maximum relative curve change from coefficient/knot rounding: {max_rounding_error:.3g}')


if __name__ == '__main__':
    main()
