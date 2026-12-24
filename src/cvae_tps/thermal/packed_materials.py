"""Prepared polynomial and corrected decoder laws for the packed enthalpy kernel."""

from collections import defaultdict
from time import perf_counter
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .catalog_decoder import CatalogEnthalpy
from .materials import PropertyCurve, ThermalMaterial
from .packed_enthalpy import PackedEnthalpy, Problem, temperatures, trajectory_tangent


def value_and_slope(function, t):
    return jax.jvp(function, (t,), (jnp.ones_like(t),))


class ConductivityProjection:
    """Expose conductivity to the existing corrected-property projector."""

    def __init__(self, decoder):
        self.decoder, self.cp = decoder, decoder.k

    def _anchor_data(self, temperature):
        return self.decoder._anchor_data(temperature)[..., ::-1]

    def original_log_thermal(self, latent, temperature):
        return self.decoder.original_log_thermal(latent, temperature)[..., ::-1]


def conductivity_table(decoder, reference, order):
    return CatalogEnthalpy(ConductivityProjection(decoder), decoder.bounds, reference, order)


class PolynomialGrid:
    """Evaluate the original polynomial on its original panel and coordinate."""

    def __init__(self, knots, origins, scales):
        knots = [np.asarray(row) for row in knots]
        count = max(len(row)-1 for row in knots)
        self.knots = jnp.asarray([np.pad(row[1:-1], (0, count-len(row)+2), constant_values=np.inf)
                                  for row in knots])
        self.origins = jnp.asarray([np.pad(row, (0, count-len(row)), mode="edge") for row in origins])
        self.scales = jnp.asarray([np.pad(row, (0, count-len(row)), mode="edge") for row in scales])
        self.low = min(row[0] for row in knots)
        self.step = min(.5, min(np.diff(row).min() for row in knots)/2)
        bins = int(np.ceil((max(row[-1] for row in knots) - self.low)/self.step))+2
        self.lookup = None
        if bins * len(knots) <= 1_000_000:
            edges = self.low + self.step*np.arange(bins)
            self.lookup = jnp.asarray(np.stack([
                np.clip(np.searchsorted(row, edges, side="right")-1, 0, len(row)-2) for row in knots
            ]), dtype=jnp.int32)
        self.starts = jnp.asarray([np.pad(row[:-1], (0, count-len(row)+1), mode="edge") for row in knots])

    @classmethod
    def projected(cls, table):
        return cls([table.knots], [np.asarray(table.mid)], [np.asarray(table.half)])

    def evaluate(self, coefficients, grid_ids, material_ids, t, derivative_order=0):
        if self.lookup is None:
            panels = jax.vmap(lambda knots, x: jnp.searchsorted(knots, x, side="right"))(
                self.knots[grid_ids[:, 0]], t)
        else:
            bin_index = jnp.clip(jnp.floor((t-self.low)/self.step).astype(jnp.int32),
                                 0, self.lookup.shape[1]-1)
            panels = self.lookup[grid_ids, bin_index]
            panels -= (t < self.starts[grid_ids, panels]) & (panels > 0)
            panels += t >= self.knots[grid_ids, panels]
        scale = self.scales[grid_ids, panels]
        x = (t - self.origins[grid_ids, panels])/scale
        c = jnp.moveaxis(coefficients[material_ids, panels], -1, 0)
        if derivative_order:
            c = c[:-1] * jnp.arange(len(c)-1, 0, -1)[:, None, None]
        value = jnp.polyval(c, x, unroll=len(c)) / scale**derivative_order
        dc = c[:-1] * jnp.arange(len(c)-1, 0, -1)[:, None, None]
        slope = jnp.polyval(dc, x, unroll=max(len(dc), 1)) / scale**(derivative_order+1)
        return value, slope


class SourceLaws:
    """Native source polynomials, including constant, linear and PCHIP data."""

    def __init__(self, materials):
        self.rho = jnp.asarray([m.density for m in materials])
        self.bounds = jnp.asarray([m.bounds for m in materials])
        self.k, self.k_coefficients = self._pack([m.conductivity for m in materials])
        self.h, self.h_coefficients = self._pack([m.enthalpy for m in materials])

    @staticmethod
    def supports(material):
        return (type(material) is ThermalMaterial and type(material.conductivity) is PropertyCurve
                and type(material.enthalpy) is PropertyCurve)

    @staticmethod
    def _pack(curves):
        knots = [np.asarray(curve.knots) for curve in curves]
        arrays = [np.asarray(curve.coefficients).T for curve in curves]
        panels, terms = (max(lengths) for lengths in zip(*(row.shape for row in arrays)))
        coeff = [np.pad(np.pad(row, ((0, panels-len(row)), (0, 0)), mode="edge"),
                        ((0, 0), (terms-row.shape[1], 0))) for row in arrays]
        return PolynomialGrid(knots, [row[:-1] for row in knots], [np.ones(len(row)-1) for row in knots]), jnp.asarray(coeff)

    def properties(self, t, ids, k_scale=1., h_scale=1.):
        k, dk = self.k.evaluate(self.k_coefficients, ids[:, None], ids[:, None], t)
        h, cp = self.h.evaluate(self.h_coefficients, ids[:, None], ids[:, None], t)
        return k*k_scale, dk*k_scale, h*h_scale, cp*h_scale


class LayerLaw(NamedTuple):
    latent: jax.Array
    weights: jax.Array
    conductivity: jax.Array
    enthalpy: jax.Array


class PackedStack:
    """Prepare a design once and reuse it at all times and Newton iterates."""

    def __init__(self, stack, *, fixed=None, decoders=None, h_tables=None, k_tables=None, frozen=False):
        self.stack = stack
        self.layers = jnp.asarray(stack.mesh.layer_ids)
        self.counts = jnp.asarray([layer.elements for layer in stack.mesh.layers])
        self.bounds = jnp.asarray(stack.temperature_bounds)[self.layers]
        self.source = None
        self.source_design = decoders is None
        self.frozen = frozen
        if decoders is None:
            fixed = dict(enumerate(stack.materials))
        fixed = fixed or {}
        if fixed:
            indices = [i for i, layer in enumerate(np.asarray(self.layers)) if layer in fixed]
            codes = [tuple(fixed).index(np.asarray(self.layers)[i]) for i in indices]
            self.source = jnp.asarray(indices), jnp.asarray(codes), SourceLaws(tuple(fixed.values()))
            self.only_source = len(fixed) == len(stack.materials)
        projected, native = defaultdict(list), []
        if decoders is not None and not frozen:
            for i, decoder in enumerate(decoders):
                if decoder is None:
                    continue
                if k_tables is None:
                    native.append(i)
                else:
                    projected[decoder].append(i)
        self.projected = tuple(
            (*self._group(indices), PolynomialGrid.projected(k_tables[indices[0]]),
             PolynomialGrid.projected(h_tables[indices[0]])) for indices in projected.values()
        )
        self.native = tuple((i, *self._group([i]), decoders[i], h_tables[i]) for i in native)
        # Native catalog k remains a decoder call. Its historical Newton
        # energy-scale test uses native cp instead of the derivative of projected h.
        self.kernel = PackedEnthalpy(
            stack.shapes, stack.weights, stack.solver_settings["nonlinear"], self.properties,
            self._energy_capacity if self.native and not stack.projected_heat_capacity else None)

    def _group(self, indices):
        layers = np.asarray(self.layers)
        elements = np.flatnonzero(np.isin(layers, indices))
        return tuple(indices), jnp.asarray(elements), jnp.asarray([indices.index(i) for i in layers[elements]])

    def source_problem(self, design):
        length = (design.thickness/self.counts)[self.layers]
        rho = self.source[2].rho[self.layers]
        return Problem(length, rho*length, self.bounds,
                       (design.conductivity_scale[self.layers, None], design.enthalpy_scale[self.layers, None]))

    def cvae_problem(self, thickness, density, laws, frozen_thermal=None):
        length = (thickness/self.counts)[self.layers]
        return Problem(length, density[self.layers]*length, self.bounds, (laws, frozen_thermal))

    def properties(self, t, data):
        if self.source is not None:
            indices, ids, laws = self.source
            if self.only_source:
                return laws.properties(t, ids, *(data if self.source_design else ()))
        layer_laws, thermal = data
        if self.frozen:
            k, cp = thermal[self.layers].T[:, :, None]
            ones = jnp.ones_like(t)
            output = k*ones, jnp.zeros_like(t), cp*(t-self.stack.reference_temperature), cp*ones
        else:
            output = tuple(jnp.zeros_like(t) for _ in range(4))

        def insert(output, elements, values):
            return tuple(a.at[elements].set(b, indices_are_sorted=True, unique_indices=True)
                         for a, b in zip(output, values))

        if self.source is not None:
            output = insert(output, indices, laws.properties(t[indices], ids))
        for layers, elements, codes, k_grid, h_grid in self.projected:
            k = jnp.stack([layer_laws[i].conductivity for i in layers])
            h = jnp.stack([layer_laws[i].enthalpy for i in layers])
            grid_ids = jnp.zeros_like(codes[:, None])
            q = t[elements]
            output = insert(output, elements, (*k_grid.evaluate(k, grid_ids, codes[:, None], q, 1),
                                                *h_grid.evaluate(h, grid_ids, codes[:, None], q)))
        for i, _, elements, _, decoder, table in self.native:
            law = layer_laws[i]
            q = t[elements]
            k = value_and_slope(lambda x: decoder.thermal(law.latent, x, weights=law.weights)[..., 0], q)
            h = value_and_slope(lambda x: table.evaluate(law.enthalpy, x), q)
            output = insert(output, elements, (*k, *h))
        return output

    def _energy_capacity(self, t, data):
        # All non-native layers use the same heat capacity as their tangent.
        cp = self.properties(t, data)[3]
        for i, _, elements, _, decoder, _ in self.native:
            law = data[0][i]
            values = decoder.thermal(law.latent, t[elements], weights=law.weights)[..., 1]
            cp = cp.at[elements].set(values, indices_are_sorted=True, unique_indices=True)
        return cp

    def integrate(self, initial, times, flux, ambient, emissivity, design, problem):
        from .enthalpy1d import Load

        dt = jnp.diff(times)
        source = jax.vmap(lambda time: self.stack.source_load(time, design))(times[1:])
        loads = Load(source, flux[1:], ambient[1:], jnp.broadcast_to(emissivity, dt.shape))
        field = temperatures(self.kernel, initial, dt, loads, problem)
        return self.kernel.history(field, dt, loads, problem)


class SourceCatalogTransient:
    """Reuse compiled source kernels across assignments of discrete material IDs."""

    def __init__(self, materials, layer_ids, variable_layers, thickness, elements, times,
                 initial, flux, ambient, emissivity, shapes, weights, settings, *, thickness_unit=1.):
        from .enthalpy1d import Load

        self.laws = SourceLaws(materials)
        self.rho = self.laws.rho
        self.base_ids, self.variable = jnp.asarray(layer_ids), jnp.asarray(variable_layers)
        self.thickness, self.counts = jnp.asarray(thickness), jnp.asarray(elements)
        self.layers = jnp.asarray(np.repeat(np.arange(len(elements)), elements))
        self.initial = jnp.broadcast_to(jnp.asarray(initial), (len(self.layers)+1,))
        self.dt = jnp.diff(jnp.asarray(times))
        ambient = jnp.asarray(ambient)
        ambient = (ambient[1:] if ambient.shape == (len(times),)
                   else jnp.broadcast_to(ambient, self.dt.shape))
        emission = jnp.broadcast_to(jnp.asarray(emissivity), self.dt.shape)
        self.loads = Load(jnp.zeros((len(self.dt), len(self.initial))), jnp.asarray(flux)[1:],
                          ambient, emission)
        self.unit = thickness_unit
        self.kernel = PackedEnthalpy(shapes, weights, settings,
                                     lambda t, ids: self.laws.properties(t, ids))
        ids = self.base_ids[self.variable]
        design = self.thickness[self.variable]/self.unit
        started = perf_counter()
        self.forward = jax.jit(self._forward).lower(ids, design).compile()
        self.compile_forward_s = perf_counter()-started
        started = perf_counter()
        shape = jax.ShapeDtypeStruct((len(times), len(self.initial)), self.initial.dtype)
        self.adjoint = jax.jit(self._adjoint).lower(ids, design, shape).compile()
        self.compile_adjoint_s = perf_counter()-started

    def geometry(self, ids, design):
        codes = self.base_ids.at[self.variable].set(ids)[self.layers]
        thickness = self.thickness.at[self.variable].set(design*self.unit)
        length = (thickness/self.counts)[self.layers]
        return codes, length, self.rho[codes]*length

    def problem(self, ids, design):
        codes, length, mass = self.geometry(ids, design)
        return Problem(length, mass, self.laws.bounds[codes], codes)

    def _forward(self, ids, design):
        return self.kernel.march(self.initial, self.dt, self.loads, self.problem(ids, design))

    def _adjoint(self, ids, design, field):
        prepare = lambda x: self.problem(ids, x)
        problem = prepare(design)
        zero_load = jax.tree.map(jnp.zeros_like, self.loads)

        def linearize(direction):
            _, d_problem = jax.jvp(prepare, (design,), (direction,))
            return trajectory_tangent(self.kernel, field, self.dt, self.loads, problem,
                                      jnp.zeros_like(self.initial), jnp.zeros_like(self.dt), zero_load, d_problem)

        rear = field[:, -1]
        at_peak = rear == rear.max()
        seed = jnp.zeros_like(field[1:]).at[:, -1].set(at_peak[1:] / at_peak.sum())
        _, pullback = jax.vjp(linearize, jnp.zeros_like(design))
        return pullback(seed)[0]
