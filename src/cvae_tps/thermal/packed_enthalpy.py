"""Banded backward Euler and implicit differentiation for 1D enthalpy stacks."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .enthalpy1d import EnthalpyHistory, net_surface_flux, STEFAN_BOLTZMANN


class Problem(NamedTuple):
    length: jax.Array
    mass: jax.Array
    bounds: jax.Array
    curves: object


def assemble(left, right):
    return jnp.pad(left, (0, 1)) + jnp.pad(right, (1, 0))


def band_solve(bands, rhs):
    return jax.lax.linalg.tridiagonal_solve(*bands, rhs[:, None])[:, 0]


class PackedEnthalpy:
    """One shared FE kernel with temperature laws supplied as differentiable data."""

    def __init__(self, shapes, weights, settings, properties, energy_capacity=None):
        self.shapes, self.weights = shapes, weights
        self.settings, self.properties = settings, properties
        self.energy_capacity = energy_capacity
        self.shape_weights = weights[:, None] * shapes
        a, b = shapes.T
        self.mass_weights = weights[:, None] * jnp.column_stack((a*a, a*b, b*b))

    def quadrature(self, temperature):
        return jnp.column_stack((temperature[:-1], temperature[1:])) @ self.shapes.T

    @staticmethod
    def admissible(t, bounds):
        return (jnp.isfinite(t).all()
                & jnp.all(jnp.minimum(t[:-1], t[1:]) >= bounds[:, 0])
                & jnp.all(jnp.maximum(t[:-1], t[1:]) <= bounds[:, 1]))

    def _terms(self, t, old_h, problem, dt, load, *, tangent=False, initial=False):
        q = self.quadrature(t)
        conductivity, slope, h, cp = self.properties(q, problem.curves)
        k = conductivity @ self.weights
        difference = t[:-1] - t[1:]
        transport = dt / problem.length
        flow = transport * k * difference
        storage = problem.mass[:, None] * ((h - old_h) @ self.shape_weights)
        heat = net_surface_flux(t[0], load.incident_flux, load.ambient, load.emissivity)
        r = assemble(storage[:, 0] + flow, storage[:, 1] - flow)
        r = (r - dt * load.source).at[0].add(-dt * heat)
        if not tangent:
            return r, storage, h, heat
        capacity = problem.mass[:, None] * (cp @ self.mass_weights)
        dflow = transport[:, None] * (difference[:, None] * (slope @ self.shape_weights)
                                      + jnp.column_stack((k, -k)))
        aa, ab = capacity[:, 0] + dflow[:, 0], capacity[:, 1] + dflow[:, 1]
        ba, bb = capacity[:, 1] - dflow[:, 0], capacity[:, 2] - dflow[:, 1]
        rad = 4 * dt * load.emissivity * STEFAN_BOLTZMANN * t[0]**3
        bands = jnp.stack((jnp.pad(ba, (1, 0)), assemble(aa, bb).at[0].add(rad),
                           jnp.pad(ab, (0, 1))))
        if self.energy_capacity is not None:
            cp = self.energy_capacity(q, problem.curves)
        energy_scale = problem.mass @ ((cp * jnp.abs(q)) @ self.weights)
        roundoff = 0.
        if initial:
            # Take absolute values before assembling, as in the reference BCOO.
            a, b = jnp.abs(t[:-1]), jnp.abs(t[1:])
            action = assemble(jnp.abs(aa)*a + jnp.abs(ab)*b, jnp.abs(ba)*a + jnp.abs(bb)*b)
            roundoff = jnp.linalg.norm(action.at[0].add(jnp.abs(rad*t[0])))
        return r, bands, energy_scale, roundoff

    def residual(self, t, previous, problem, dt, load):
        old_h = self.properties(self.quadrature(previous), problem.curves)[2]
        return self._terms(t, old_h, problem, dt, load)[0]

    def _newton(self, previous, problem, dt, load):
        old_h = self.properties(self.quadrature(previous), problem.curves)[2]

        def evaluate(t, initial=False):
            return self._terms(t, old_h, problem, dt, load, tangent=True, initial=initial)

        r, bands, energy_scale, roundoff = evaluate(previous, initial=True)
        settings = self.settings
        eps = jnp.finfo(previous.dtype).eps
        tolerance = jnp.maximum(settings["atol"] + settings["threshold"]*jnp.linalg.norm(r),
                                settings["roundoff_factor"]*eps*roundoff)

        def converged(residual, scale):
            norm = jnp.linalg.norm(residual)
            return (jnp.isfinite(norm) & (norm <= tolerance)
                    & (jnp.abs(jnp.sum(residual)) <= jnp.maximum(8*eps*scale, 1e-12)))

        def advance(state):
            t, residual, tangent, _, count, _ = state
            delta = band_solve(tangent, residual)
            if settings["line_search"]:
                norm = jnp.linalg.norm(residual)

                def trial(alpha):
                    candidate = t - alpha*delta
                    r_new, bands, scale, _ = evaluate(candidate)
                    rnorm = jnp.linalg.norm(r_new)
                    valid = self.admissible(candidate, problem.bounds) & jnp.isfinite(rnorm) & (
                        (rnorm <= (1-1e-4*alpha)*norm) | (rnorm <= tolerance))
                    return alpha, candidate, r_new, bands, scale, valid

                _, candidate, r_new, tangent, scale, valid = jax.lax.while_loop(
                    lambda row: (~row[-1]) & (row[0] > 2.**-24),
                    lambda row: trial(row[0]*.5), trial(1.))
            else:
                candidate = t - delta
                valid = self.admissible(candidate, problem.bounds)
                r_new, tangent, scale, _ = evaluate(candidate)
            return candidate, r_new, tangent, scale, count + 1, valid

        def iterate(state):
            _, residual, _, scale, count, valid = state
            return valid & (count < settings["max_iter"]) & ~converged(residual, scale)

        t, r, _, scale, _, valid = jax.lax.while_loop(
            iterate, advance, (previous, r, bands, energy_scale, 0, True))
        return t, valid & converged(r, scale)

    def march(self, initial, dt, loads, problem):
        def advance(carry, data):
            previous, valid = carry
            step, load = data
            t, okay = jax.lax.cond(valid, lambda: self._newton(previous, problem, step, load),
                                  lambda: (previous, False))
            return (t, okay), t

        initial_valid = (self.admissible(initial, problem.bounds)
                         & jnp.all(jnp.isfinite(problem.mass) & (problem.mass > 0.))
                         & jnp.all(jnp.isfinite(problem.length) & (problem.length > 0.)))
        (_, okay), tail = jax.lax.scan(advance, (initial, initial_valid), (dt, loads))
        return jnp.vstack((initial, tail)), okay

    def history(self, temperature, dt, loads, problem):
        def step(old_h, data):
            t, width, load = data
            r, storage, h, heat = self._terms(t, old_h, problem, width, load)
            source = jnp.sum(load.source)
            balance = width * (heat + source) - jnp.sum(storage)
            return h, (problem.mass @ (h @ self.weights), heat, source, balance, jnp.linalg.norm(r))

        initial = self.properties(self.quadrature(temperature[0]), problem.curves)[2]
        _, (energy, heat, source, balance, norm) = jax.lax.scan(
            step, initial, (temperature[1:], dt, loads))
        return EnthalpyHistory(temperature, jnp.r_[problem.mass @ (initial @ self.weights), energy],
                               heat, jnp.zeros_like(heat), source, balance, norm)

    def linear_data(self, field, dt, loads, problem):
        def step(t, previous, step, load):
            _, _, old_h, cp = self.properties(self.quadrature(previous), problem.curves)
            _, a, _, _ = self._terms(t, old_h, problem, step, load, tangent=True)
            aa, ab, bb = (problem.mass[:, None] * (cp @ self.mass_weights)).T
            b = -jnp.stack((jnp.pad(ab, (1, 0)), assemble(aa, bb), jnp.pad(ab, (0, 1))))
            return a, b

        return jax.vmap(step)(field[1:], field[:-1], dt, loads)


def band_product(bands, x):
    lower, diagonal, upper = bands
    return diagonal*x + lower*jnp.roll(x, 1) + upper*jnp.roll(x, -1)


def transpose_bands(bands):
    lower, diagonal, upper = bands
    return jnp.stack((jnp.roll(upper, 1), diagonal, jnp.roll(lower, -1)))


def implicit_solve(a, b, rhs):
    """Solve the block bidiagonal tangent system and its reverse-time transpose."""
    def matvec(x):
        previous = jnp.roll(x, 1, axis=0).at[0].set(0.)
        return jax.vmap(band_product)(a, x) + jax.vmap(band_product)(b, previous)

    def solve(_, right):
        def step(carry, values):
            target, diagonal, off_diagonal = values
            x = band_solve(diagonal, target - band_product(off_diagonal, carry))
            return x, x
        return jax.lax.scan(step, jnp.zeros_like(right[0]), (right, a, b))[1]

    def transpose_solve(_, r):
        current = jax.vmap(transpose_bands)(a)
        next_b = jnp.roll(b, -1, axis=0).at[-1].set(0.)
        coupling = jax.vmap(transpose_bands)(next_b)
        # A trailing zero seed gives exactly zero adjoint states. This also
        # handles an interior rear peak without changing the forward horizon.
        stop = jnp.max(jnp.where(jnp.any(r != 0, axis=-1), jnp.arange(1, len(r)+1), 0))

        def step(i, carry):
            following, output = carry
            j = stop-i-1
            dual = band_solve(current[j], r[j] - band_product(coupling[j], following))
            return dual, output.at[j].set(dual)

        return jax.lax.fori_loop(0, stop, step, (jnp.zeros_like(r[0]), jnp.zeros_like(r)))[1]

    return jax.lax.custom_linear_solve(matvec, rhs, solve, transpose_solve)


def check_convergence(okay):
    if not bool(okay):
        raise RuntimeError("Packed Newton did not converge within material ranges and energy tolerance")


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def temperatures(kernel, initial, dt, loads, problem):
    field, okay = kernel.march(initial, dt, loads, problem)
    jax.debug.callback(check_convergence, okay)
    return field


@temperatures.defjvp
def _temperature_jvp(kernel, primals, tangents):
    initial, dt, loads, problem = primals
    d_initial, d_dt, d_loads, d_problem = tangents
    field = temperatures(kernel, *primals)
    if len(dt) == 0:
        return field, d_initial[None, :]
    tail = trajectory_tangent(kernel, field, dt, loads, problem, d_initial, d_dt, d_loads, d_problem)
    return field, jnp.vstack((d_initial, tail))


def trajectory_tangent(kernel, field, dt, loads, problem, d_initial, d_dt, d_loads, d_problem):
    """Linearize at any already converged history, including cached catalog solves."""
    def residual(step, load, data):
        return jax.vmap(kernel.residual, in_axes=(0, 0, None, 0, 0))(
            field[1:], field[:-1], data, step, load)

    _, forcing = jax.jvp(residual, (dt, loads, problem), (d_dt, d_loads, d_problem))
    a, b = kernel.linear_data(field, dt, loads, problem)
    rhs = -forcing.at[0].add(band_product(b[0], d_initial))
    return implicit_solve(a, b, rhs)
