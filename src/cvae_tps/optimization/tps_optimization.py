"""Normalized TPS design variables and cached differentiable thermal responses."""

from copy import copy
from dataclasses import dataclass
from types import SimpleNamespace

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp
import numpy as np

from ..thermal.cvae_enthalpy import CVAEDesign, CVAEEnthalpy1D
from ..thermal.enthalpy1d import Design


def intersect_support(intervals, *, role, minimum_width=0., initial_temperature=None):
    """Intersection of the encoded materials' bounded property domains."""
    intervals = np.asarray(intervals, dtype=float)
    if (intervals.ndim != 2 or not len(intervals) or intervals.shape[1] != 2
            or not np.isfinite(intervals).all() or np.any(intervals <= 0)
            or np.any(intervals[:, 0] >= intervals[:, 1])):
        raise ValueError(f"{role}: expected finite, positive, ordered property intervals")
    lower, upper = float(max(intervals[:, 0])), float(min(intervals[:, 1]))
    description = f"{role}: property-domain intersection [{lower:.4f}, {upper:.4f}] K"
    if upper <= lower:
        raise ValueError(f"{description} is empty or has zero width")
    if upper - lower < minimum_width:
        raise ValueError(f"{description} is narrower than the required {minimum_width:g} K")
    if initial_temperature is not None and not lower <= initial_temperature <= upper:
        raise ValueError(f"{description} excludes the initial temperature {initial_temperature:g} K")
    return lower, upper


class LayerVariables:
    """Retain n-1 weights per layer and use baseline-normalized thickness."""

    def __init__(self, coordinates, baseline_m, bounds_m, total_max_m=None, *, material_minimum_m=None):
        self.coordinates = tuple(np.asarray(values, dtype=float) for values in coordinates)
        self.baseline_m = np.asarray(baseline_m, dtype=float)
        bounds_m = np.asarray(bounds_m, dtype=float)
        n = len(self.coordinates)
        if (not n or self.baseline_m.shape != (n,) or bounds_m.shape != (n, 2)
                or not np.isfinite(bounds_m).all() or not np.isfinite(self.baseline_m).all()
                or np.any(bounds_m[:, 0] <= 0) or np.any(bounds_m[:, 0] >= bounds_m[:, 1])
                or np.any(self.baseline_m < bounds_m[:, 0]) or np.any(self.baseline_m > bounds_m[:, 1])):
            raise ValueError("Each layer needs positive thickness bounds and a baseline within them")
        if any(z.ndim != 2 or not z.size or not np.isfinite(z).all() for z in self.coordinates) or any(
                z.shape[1] != self.coordinates[0].shape[1] for z in self.coordinates):
            raise ValueError("Each layer needs a finite, nonempty array of catalog coordinates")
        stops = np.r_[n, n + np.cumsum([len(z) - 1 for z in self.coordinates])]
        self.weight_slices = tuple(slice(a, b) for a, b in zip(stops[:-1], stops[1:]))
        self.lower = np.r_[bounds_m[:, 0] / self.baseline_m, np.zeros(stops[-1] - n)]
        self.upper = np.r_[bounds_m[:, 1] / self.baseline_m, np.ones(stops[-1] - n)]
        rows, names, rhs = [], [], []
        for i, weights in enumerate(self.weight_slices):
            if weights.start < weights.stop:
                row = np.zeros_like(self.lower)
                row[weights] = 1.
                rows.append(row)
                names.append(f"layer_{i + 1}_weight_sum")
                rhs.append(1.)
        self.simplex_count = len(rows)
        if total_max_m is not None:
            if not np.isfinite(total_max_m) or total_max_m < sum(bounds_m[:, 0]):
                raise ValueError("Total thickness bound must accommodate the layer minima")
            rows.append(np.r_[self.baseline_m / total_max_m, np.zeros(stops[-1] - n)])
            names.append("total_thickness")
            rhs.append(1.)
        if material_minimum_m is not None:
            if len(material_minimum_m) != n:
                raise ValueError("Supply material thickness floors for each layer")
            for i, (values, z, weights) in enumerate(zip(material_minimum_m, self.coordinates, self.weight_slices)):
                floors = np.asarray(values, dtype=float)
                if (floors.shape != (len(z),) or not np.isfinite(floors).all()
                        or np.any(floors < 0.) or np.any(floors > bounds_m[i, 1])):
                    raise ValueError(f"Layer {i + 1}: invalid material thickness floor")
                # Extend the catalog bounds affinely over the existing weight simplex.
                floors = np.maximum(floors, bounds_m[i, 0]) / self.baseline_m[i]
                if np.any(floors > self.lower[i]):
                    row = np.zeros_like(self.lower)
                    row[i] = -1.
                    row[weights] = floors[:-1] - floors[-1]
                    rows.append(row)
                    rhs.append(-floors[-1])
                    names.append(f"layer_{i + 1}_material_minimum_thickness")
        self.linear_matrix = np.asarray(rows).reshape(len(rows), stops[-1])
        self.linear_rhs = np.asarray(rhs)
        self.linear_names = tuple(names)

    def weights(self, x):
        return tuple(jnp.r_[x[s], 1. - jnp.sum(x[s])] for s in self.weight_slices)

    def design(self, x):
        latent = jnp.stack([weight @ z for weight, z in zip(self.weights(x), self.coordinates)])
        return CVAEDesign(latent, x[:len(self.baseline_m)] * self.baseline_m)

    def pack(self, thickness_ratio, weights):
        weights = tuple(np.asarray(w, dtype=float) for w in weights)
        thickness_ratio = np.asarray(thickness_ratio, dtype=float)
        if (len(weights) != len(self.coordinates) or thickness_ratio.shape != self.baseline_m.shape
                or not np.isfinite(thickness_ratio).all() or np.any(thickness_ratio <= 0.)
                or any(w.shape != (len(z),) or not np.isfinite(w).all() or np.any(w < 0)
                       or not np.isclose(sum(w), 1., atol=1e-12, rtol=0.)
                       for w, z in zip(weights, self.coordinates))):
            raise ValueError("Supply a thickness ratio and a full set of convex weights for each layer")
        return np.concatenate((thickness_ratio, *(w[:-1] for w in weights)))

    def linear_constraints(self, x):
        return self.linear_matrix @ x - self.linear_rhs

    def roundoff(self, x):
        """Repair numerical noise from the MMA subproblem at box/simplex faces."""
        x = np.clip(x, self.lower, self.upper)
        for s in self.weight_slices:
            total = np.sum(x[s])
            if total > 1.:
                x[s] *= np.nextafter(1., 0.) / total
        return x


class RejectedDesign(ValueError):
    """A trial with no usable response or sensitivities."""


@dataclass
class Evaluation:
    values: np.ndarray
    jacobian: np.ndarray | None
    history: object
    layer_extrema_K: np.ndarray


class RestrictedDesign:
    """Use the full evaluator with selected design variables held fixed."""

    def __init__(self, full, start, free):
        space = full.variables
        self.full, self.start, self.free = full, np.asarray(start, dtype=float), free
        if (self.start.shape != space.lower.shape or not np.isfinite(self.start).all()
                or np.any(self.start < space.lower) or np.any(self.start > space.upper)):
            raise ValueError("The MMA start must lie within the variable bounds")
        self.variables = SimpleNamespace(
            lower=space.lower[free], upper=space.upper[free],
            roundoff=lambda x: space.roundoff(self.expand(x))[free],
            linear_names=space.linear_names, simplex_count=space.simplex_count,
        )

    def expand(self, x):
        full = self.start.copy()
        full[self.free] = x
        return full

    def evaluate(self, x, **kwargs):
        result = self.full.evaluate(self.expand(x), **kwargs)
        jacobian = None if result.jacobian is None else result.jacobian[:, self.free]
        return Evaluation(result.values, jacobian, result.history, result.layer_extrema_K)


def thermal_metrics(temperature, offsets, allowable, kappa):
    """Sampled rear KS and nodal extrema of each complete layer history."""
    rear = temperature[:, -1] / allowable - 1.
    ks = logsumexp(kappa * rear) / kappa
    layers = [temperature[:, a:b + 1] for a, b in zip(offsets[:-1], offsets[1:])]
    extrema = jnp.stack([jnp.array([jnp.min(layer), jnp.max(layer)]) for layer in layers])
    return ks, extrema


class ThermalEvaluator:
    """One cached transient per design, with lazy implicit reverse sensitivities."""

    def __init__(self, stack, variables, support_K, service_max_K, times, flux, *,
                 initial_K, emissivity, allowable_K, kappa, reserve_K, mass_scale):
        self.variables = variables
        self.stack = stack
        self.times = np.asarray(times, dtype=float)
        self.flux = np.asarray(flux, dtype=float)
        self.allowable_K, self.kappa, self.reserve_K = allowable_K, kappa, reserve_K
        self.mass_scale = mass_scale
        self.support_K = np.asarray(support_K, dtype=float)
        if (not np.isfinite([initial_K, emissivity, allowable_K, kappa, reserve_K, mass_scale]).all()
                or not 0 <= emissivity <= 1 or min(allowable_K, kappa, mass_scale) <= 0
                or not 0 <= reserve_K < allowable_K):
            raise ValueError("Invalid thermal constraint, loading, or normalization settings")
        if (self.times.ndim != 1 or len(self.times) < 2 or self.flux.shape != self.times.shape
                or not np.isfinite(self.times).all() or not np.isfinite(self.flux).all()
                or np.any(np.diff(self.times) <= 0)):
            raise ValueError("Supply strictly increasing finite times with one finite flux per time")
        self.service_max_K = np.asarray(
            [np.inf if limit is None else limit for limit in service_max_K], dtype=float)
        if (self.support_K.shape != (len(stack.materials), 2)
                or self.service_max_K.shape != (len(stack.materials),)
                or not np.isfinite(self.support_K).all()
                or np.any(self.support_K[:, 0] <= 0)
                or np.any(self.support_K[:, 0] >= self.support_K[:, 1])
                or np.any(self.support_K[:, 0] > initial_K) or np.any(self.support_K[:, 1] < initial_K)
                or any(not material.bounds[0] <= initial_K <= material.bounds[1] for material in stack.materials)
                or np.isnan(self.service_max_K).any() or np.any(self.service_max_K <= 0.)):
            raise ValueError("Initial temperature must be inside each property domain and service limits must be positive")
        service_ids = np.flatnonzero(np.isfinite(self.service_max_K))
        self.constraint_names = ("rear_KS_with_reserve",) + tuple(
            f"layer_{i + 1}_support_{endpoint}"
            for endpoint in ("lower", "upper") for i in range(len(stack.materials))
        ) + tuple(f"layer_{i + 1}_service_upper" for i in service_ids)
        self.reset_evaluations()

        initial = jnp.full(stack.mesh.num_nodes, initial_K)
        boundaries = jnp.empty((len(times), 0))
        ambient = jnp.full(len(times), initial_K)
        density = jnp.asarray([m.density for m in stack.materials]) if not isinstance(stack, CVAEEnthalpy1D) else None
        uses_prepared_design = density is None and type(stack).integrate is CVAEEnthalpy1D.integrate

        def mass(decoded):
            rho = stack._decode_density(decoded.latent) if density is None else density
            return rho @ decoded.thickness

        def prepare(x):
            decoded = variables.design(x)
            if density is None:
                return stack._prepare(decoded) if uses_prepared_design else decoded
            return Design(decoded.thickness, jnp.ones_like(density), jnp.ones_like(density))

        def prepared_mass(prepared):
            layer_mass = stack._layer_mass(prepared) if density is None else density * prepared.thickness
            return jnp.sum(layer_mass) / mass_scale

        integrate = stack._integrate_prepared if uses_prepared_design else stack.integrate

        def response(prepared, incident_flux):
            history = integrate(initial, self.times, boundaries, incident_flux, ambient, emissivity, prepared)
            ks, extrema = thermal_metrics(history.temperature, stack.offsets, allowable_K, kappa)
            thermal = jnp.concatenate((
                jnp.atleast_1d(ks + reserve_K / allowable_K),
                1. - extrema[:, 0] / self.support_K[:, 0],
                extrema[:, 1] / self.support_K[:, 1] - 1.,
                extrema[service_ids, 1] / self.service_max_K[service_ids] - 1.,
            ))
            return thermal, (history, extrema)

        self._mass = mass
        self._set_response(prepare, prepared_mass, response)

    def _set_response(self, prepare, mass, thermal):
        variables = self.variables
        basis = jnp.eye(len(self.constraint_names))

        def values(x, objective, constraints):
            return jnp.r_[objective, constraints, variables.linear_constraints(x)]

        def response(x, flux):
            prepared = prepare(x)
            constraints, aux = thermal(prepared, flux)
            return values(x, mass(prepared), constraints), aux

        self._response = jax.jit(response)

        def linearize(x, flux):
            prepared, material_pullback = jax.vjp(prepare, x)
            objective, mass_pullback = jax.vjp(mass, prepared)
            constraints, thermal_pullback, aux = jax.vjp(
                lambda design: thermal(design, flux), prepared, has_aux=True)
            return values(x, objective, constraints), aux, (material_pullback, mass_pullback, thermal_pullback)

        def gradients(pullbacks):
            material_pullback, mass_pullback, thermal_pullback = pullbacks
            constraints = jax.vmap(thermal_pullback)(basis)[0]
            objective = mass_pullback(jnp.ones(()))[0]
            cotangents = jax.tree.map(lambda obj, cons: jnp.concatenate((obj[None], cons)),
                                      objective, constraints)
            return jnp.vstack((jax.vmap(material_pullback)(cotangents)[0], variables.linear_matrix))

        def combined(x, flux):
            values, aux, pullbacks = linearize(x, flux)
            return values, aux, gradients(pullbacks)

        self._linearize = jax.jit(linearize)
        self._response_and_jacobian = jax.jit(combined)
        self._pullback = jax.jit(gradients)

    def areal_mass(self, x):
        """Evaluate physical mass independently of the thermal response."""
        return float(self._mass(self.variables.design(np.asarray(x, dtype=float))))

    def reset_evaluations(self):
        """Start a run with fresh response data and counters, reusing compiled code."""
        self._cache = {}
        self._pending = None
        self.solves = self.adjoints = 0

    def with_flux(self, flux):
        """Use another incident history on the same grid and share compiled kernels."""
        flux = np.asarray(flux, dtype=float)
        if flux.shape != self.times.shape or not np.isfinite(flux).all():
            raise ValueError("Supply one finite incident flux per time")
        evaluator = copy(self)
        evaluator.flux = flux
        evaluator.reset_evaluations()
        return evaluator

    def evaluate(self, x, *, sensitivities=False, prepare_adjoint=False):
        x = np.asarray(x, dtype=float)
        if x.shape != self.variables.lower.shape or not np.isfinite(x).all():
            raise RejectedDesign("Supply a finite design vector of the expected size")
        n = len(self.variables.baseline_m)
        if np.any(x[:n] <= 0.):
            raise RejectedDesign("Thickness must be positive")
        if np.any(x[n:] < 0.) or any(np.sum(x[s]) > 1. + 4 * np.finfo(float).eps
                                    for s in self.variables.weight_slices):
            raise RejectedDesign("Material weights must lie in the simplex")
        key = x.tobytes()
        cached = self._cache.get(key)
        if isinstance(cached, str):
            raise RejectedDesign(cached)
        try:
            if cached is None or (sensitivities and cached.jacobian is None
                                  and (self._pending is None or self._pending[0] != key)):
                self.solves += 1
                jacobian = None
                if sensitivities:
                    values, (history, extrema), jacobian = self._response_and_jacobian(x, self.flux)
                elif prepare_adjoint:
                    values, (history, extrema), pullback = self._linearize(x, self.flux)
                    self._pending = key, pullback
                else:
                    values, (history, extrema) = self._response(x, self.flux)
                values, history, extrema = jax.device_get((values, history, extrema))
                if (not all(np.isfinite(array).all() for array in history)
                        or not np.isfinite(values).all() or not all(
                            row["within_range"] for row in self.stack.audit_ranges(history.temperature))):
                    raise RejectedDesign("Nonfinite or unsupported temperature/property response")
                if jacobian is not None:
                    jacobian = np.asarray(jacobian)
                    self.adjoints += 1
                    if not np.isfinite(jacobian).all():
                        raise RejectedDesign("Nonfinite implicit sensitivities")
                cached = Evaluation(values, jacobian, history, extrema)
                self._cache[key] = cached
            if sensitivities and cached.jacobian is None:
                self.adjoints += 1
                jacobian = np.asarray(self._pullback(self._pending[1]))
                self._pending = None
                if not np.isfinite(jacobian).all():
                    raise RejectedDesign("Nonfinite implicit sensitivities")
                cached.jacobian = jacobian
            return cached
        except (jax.errors.JaxRuntimeError, RejectedDesign) as error:
            message = str(error).strip().splitlines()[-1]
            if cached is None:
                self._cache[key] = message
            self._pending = None
            raise RejectedDesign(message) from error


def check_centered_gradients(evaluator, x, *, step=2e-5, atol=2e-7, rtol=2e-4):
    """Compare normalized response derivatives using evaluable centered perturbations."""
    evaluation = evaluator.evaluate(x, sensitivities=True)
    columns = []
    for direction in np.eye(len(x)):
        plus = evaluator.evaluate(x + step * direction).values
        minus = evaluator.evaluate(x - step * direction).values
        columns.append((plus - minus) / (2 * step))
    finite_difference = np.column_stack(columns)
    passed = np.isclose(evaluation.jacobian, finite_difference, rtol=rtol, atol=atol)
    return evaluation.jacobian, finite_difference, passed
