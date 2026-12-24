"""Explicit table assignments and empirical polynomial exceptions."""

# Each entry is (table row, equation, citation key).
RULES = {
    'empirical_quadratic': ('Empirical quadratic conductivity', 'k = a + b*T + c*T^2', None),
    'empirical_quartic': ('Empirical quartic conductivity: Ti-6Al-4V', 'k = a + b*T + c*T^2 + d*T^3 + e*T^4', None),
    'empirical_cp_quartic': ('Empirical quartic heat capacity: Ti-6Al-4V', 'cp = a + b*T + c*T^2 + d*T^3 + e*T^4', None),
    'fibrous_k': ('F1: ceramic fibrous insulation', 'k = k_s + k_g + k_r', 'daryabeigi2013heat'),
    'unlisted_k': ('No applicable conductivity row for this coating', None, None),
    'steel_linear': ('F2: steels', 'piecewise-linear k(T), cp(T)', 'jardin2020sensitivity'),
    'cryogenic_k': ('F2: aluminium, nickel, titanium alloys', 'ln(k) = sum(a_i*ln(T)^(i+1))', 'hust1971thermal'),
    'resin_linear': ('F3: thermosetting resins and adhesives', 'k = a + b*T', 'belnoue2017Supplement'),
    'peek_cubic': ('F3: PEEK', 'p(T) = sum(a_i*T^i), i=0..3', 'kurz2021thermal'),
    'pekk_linear': ('F3: PEKK', 'piecewise-linear k(T), cp(T)', 'hanemann2025characterization'),
    'ultem_linear': ('F3: ULTEM below transition', 'piecewise-linear k(T), cp(T)', 'stegelmann2018_pei'),
    'composite_k': ('F4: polymer-matrix composites', 'direction-specific conductivity model', 'belnoue2017Supplement'),
    'carbon_k': ('F5: carbon-carbon composites', 'k_j(T) = alpha_j(T)*rho*cp(T)', 'ohlhorst1997thermal'),
    'shomate': ('All: heat capacity', 'cp = (A+B*t+C*t^2+D*t^3+E/t^2)/M; t=T/1000', 'zoelle2017enthalpy'),
    'cp_linear_fallback': ('Heat capacity: source interpolation fallback', 'piecewise-linear cp(T)', None),
    'density': ('All: density', 'rho(T) = rho_ref', 'de2013regression'),
    'enthalpy': ('All: enthalpy', 'h(T)-h(Tref) = integral(cp, Tref..T)', 'zoelle2017enthalpy'),
}

# Model ID: (conductivity rule, heat-capacity rule).
MODEL_RULES = {
    'myers2000_aetb12': ('fibrous_k', 'shomate'),
    'myers2000_aetb8': ('fibrous_k', 'shomate'),
    'myers2000_cerrachrome': ('fibrous_k', 'shomate'),
    'myers2000_li900': ('fibrous_k', 'shomate'),
    'myers2000_qfelt6_tabi': ('fibrous_k', 'shomate'),
    'myers2000_rcg': ('unlisted_k', 'shomate'),
    'myers2000_saffil': ('fibrous_k', 'shomate'),
    'myers2000_tufi': ('unlisted_k', 'shomate'),
    'williams1992_li2200': ('fibrous_k', 'shomate'),
    'jardin2020_42crmo4': ('steel_linear', 'steel_linear'),
    'jardin2020_m4': ('steel_linear', 'steel_linear'),
    'myers2000_in617': ('cryogenic_k', 'shomate'),
    'myers2000_ti64': ('cryogenic_k', 'empirical_cp_quartic'),
    'williams1992_al2024': ('cryogenic_k', 'shomate'),
    'williams1992_al2219': ('cryogenic_k', 'shomate'),
    'hanemann2025_pekk_a': ('pekk_linear', 'pekk_linear'),
    'stegelmann2018_ultem_1000': ('ultem_linear', 'ultem_linear'),
    'stegelmann2018_ultem_9075': ('ultem_linear', 'ultem_linear'),
    'stegelmann2018_ultem_crs_5001': ('ultem_linear', 'ultem_linear'),
    'kurz2021_peek_plate': ('peek_cubic', 'peek_cubic'),
    'myers2000_rtv': ('resin_linear', 'shomate'),
    'myers2000_nomex_rtv': ('composite_k', 'shomate'),
    'ohlhorst1997_boeing_rohr_t300_hybrid': ('carbon_k', 'shomate'),
    'ohlhorst1997_larc7a': ('carbon_k', 'shomate'),
    'ohlhorst1997_larc7c': ('carbon_k', 'shomate'),
}

SURROGATE_REASONS = {
    'fibrous_k': 'Component models/calibration for solid, gas and radiation transport are missing; total k alone does not identify them.',
    'unlisted_k': 'The table supplies no conductivity model applicable to this coating; dense-ceramic correlations cannot be assumed applicable.',
    'cryogenic_k': 'The cited rule is restricted to source alloys at 4–300 K; applicability to this source alloy/state and full model interval is not established.',
    'resin_linear': 'Applicability of the fixed-cure resin model to this RTV formulation and cure state is not established.',
    'composite_k': 'Constituent properties, composition and directional model inputs for the Nomex/RTV engineering entry are missing.',
}

# Provisional representation screen, not experimental validation tolerances.
REPRESENTATION_LIMITS = {'relative_rmse_percent': 5.0, 'max_absolute_relative_error_percent': 15.0}

# All other empirical conductivity assignments retain degree two.
CONDUCTIVITY_DEGREES = {'myers2000_ti64': 4}


def rule_description(rule):
    row, equation, citation = RULES[rule]
    return dict(rule_id=rule, table_row=row, formula=equation, table_citation_key=citation)
