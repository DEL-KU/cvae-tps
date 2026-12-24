"""Phase 3: bounded enthalpy conduction, radiation, and checkpointed adjoints.

rho * d h(T)/dt = div(k(T) grad(T)) + source.
Specific enthalpy is J/kg; all boundary heat rates are W/m². Geometry uses a
fixed element topology with differentiable layer thicknesses. Only BE is used.
"""

from dataclasses import dataclass
from functools import partial
import logging
from typing import NamedTuple
import numpy as np
import jax
import jax.numpy as jnp
from jax.experimental.sparse import BCOO

from .mesher import Layer
from .thermal1d import Thermal1D
from .solver import LinearSolvers, newton_raphson_solve

logger = logging.getLogger(__name__)

STEFAN_BOLTZMANN = 5.670374419e-8  # W m^-2 K^-4


def net_surface_flux(temperature, incident, ambient, emissivity):
    """Absorbed incident heating less net thermal emission [W/m²]."""
    return incident - emissivity * STEFAN_BOLTZMANN * (temperature**4 - ambient**4)


class Design(NamedTuple):
    thickness: jax.Array
    conductivity_scale: jax.Array
    enthalpy_scale: jax.Array


class Load(NamedTuple):
    source: jax.Array
    incident_flux: jax.Array
    ambient: jax.Array
    emissivity: jax.Array


class EnthalpyHistory(NamedTuple):
    temperature: jax.Array
    stored_energy: jax.Array
    heat_in: jax.Array
    heat_out: jax.Array
    source_heat: jax.Array
    energy_balance_error: jax.Array
    residual_norm: jax.Array


@dataclass
class EnthalpyResult:
    times: jax.Array
    history: EnthalpyHistory
    range_audit: list
    backend: str = "reference"

    @property
    def temperature(self):
        return self.history.temperature


class Enthalpy1D(Thermal1D):
    """Use the Phase 2 sparse assembly and shared implicit Newton solve.

    ``materials`` contains one ThermalMaterial per layer. Emissivity is one
    scalar shared across candidates; it is an input, not a material property.
    Source is an optional volumetric heating function source(x,t) [W/m³].
    The selected backend and any capability fallback are exposed as
    ``backend`` and ``backend_reason``. Explicit packed selection requires support.
    """

    def __init__(self, materials, thicknesses, elements, *, hot_face="radiation",
                 back_face="adiabatic", solver_settings=None, source=None, checkpoint_steps=16,
                 temperature_bounds=None, backend="auto"):
        if not (len(materials) == len(thicknesses) == len(elements)) or not len(materials):
            raise ValueError("Supply one material, thickness and element count per layer")
        layers = []
        for material, length, count in zip(materials, thicknesses, elements):
            mid = sum(material.bounds) / 2
            layers.append(Layer(length, float(material.conductivity(mid)), material.density,
                                float(material.heat_capacity(mid)), count, material.name))
        design = Design(jnp.asarray(thicknesses, dtype=float), jnp.ones(len(materials)),
                        jnp.ones(len(materials)))
        self._initialize_stack(materials, layers, design, hot_face=hot_face, back_face=back_face,
                               solver_settings=solver_settings, source=source,
                               checkpoint_steps=checkpoint_steps, temperature_bounds=temperature_bounds,
                               backend=backend)

    def _initialize_stack(self, materials, layers, design, *, hot_face="radiation",
                          back_face="adiabatic", solver_settings=None, source=None,
                          checkpoint_steps=16, temperature_bounds=None, backend="auto"):
        if hot_face not in ("radiation", "prescribed"):
            raise ValueError("hot_face must be radiation or prescribed")
        if not isinstance(checkpoint_steps, int) or checkpoint_steps < 1:
            raise ValueError("checkpoint_steps must be a positive integer")
        self.materials = tuple(materials)
        native = np.asarray([m.bounds for m in self.materials])
        bounds = native if temperature_bounds is None else np.asarray(temperature_bounds, dtype=float)
        if (bounds.shape != native.shape or not np.isfinite(bounds).all()
                or np.any(bounds[:, 0] >= bounds[:, 1]) or np.any(bounds[:, 0] < native[:, 0])
                or np.any(bounds[:, 1] > native[:, 1])):
            raise ValueError("Temperature limits must lie inside each material's supported interval")
        self.temperature_bounds = bounds
        settings = {"nonlinear": {"max_iter": 30, "threshold": 1e-13, "atol": 1e-13,
                                   "roundoff_factor": 1., "line_search": True}}
        for key, value in (solver_settings or {}).items():
            settings.setdefault(key, {}).update(value)
        super().__init__(layers, back_face=back_face, solver_settings=settings)
        self.hot_face, self.source, self.checkpoint_steps = hot_face, source, checkpoint_steps
        fixed = ([0] if hot_face == "prescribed" else []) + ([self.mesh.num_nodes-1] if back_face == "prescribed" else [])
        self._set_dofs(fixed)
        self.design = design
        self.offsets = np.r_[0, np.cumsum([layer.elements for layer in layers])].astype(int)
        z, w = np.polynomial.legendre.leggauss(3)
        self.shapes = jnp.asarray(np.column_stack(((1-z)/2, (1+z)/2)))
        self.weights = jnp.asarray(w/2)
        self._select_backend(backend, (solver_settings or {}).get("linear", {}).get("solver"))

    def _select_backend(self, backend, linear_solver):
        if backend not in ("auto", "packed", "reference"):
            raise ValueError("backend must be auto, packed, or reference")
        self.backend, self.backend_reason = "reference", None
        if backend == "reference":
            return
        self.backend_reason = self._packed_limitation()
        if self.backend_reason is None and backend == "auto" and linear_solver not in (
                None, LinearSolvers.JAX_DENSE, LinearSolvers.JAX_TRIDIAGONAL, LinearSolvers.SCIPY_SPARSE):
            self.backend_reason = f"explicit linear solver {getattr(linear_solver, 'name', linear_solver)}"
        if self.backend_reason is not None:
            if backend == "packed":
                raise ValueError(f"Packed backend does not support {self.backend_reason}")
            logger.info("Using reference enthalpy backend for %s", self.backend_reason)
            return
        self._packed = self._make_packed()
        self.backend = "packed"
        logger.info("Using packed enthalpy backend")

    def _packed_geometry_limitation(self):
        if self.hot_face != "radiation" or self.back_face != "adiabatic":
            return "prescribed-temperature boundaries"
        if any(getattr(type(self), name) is not getattr(Enthalpy1D, name) for name in (
                "element_residual", "_assemble", "get_residual_and_tangent_stiffness", "lengths",
                "is_admissible", "energy_converged", "stored_energy")):
            return "custom residual, geometry, or admissibility hooks"
        return None

    def _packed_limitation(self):
        from .packed_materials import SourceLaws

        limitation = self._packed_geometry_limitation()
        if limitation is not None:
            return limitation
        if type(self)._layer_properties is not Enthalpy1D._layer_properties:
            return "custom layer property laws"
        if not all(SourceLaws.supports(m) for m in self.materials):
            return "non-polynomial source property laws"
        return None

    def _make_packed(self):
        from .packed_materials import PackedStack

        return PackedStack(self)

    def lengths(self, design):
        return design.thickness[self.mesh.layer_ids] / jnp.asarray([l.elements for l in self.mesh.layers])[self.mesh.layer_ids]

    def coordinates(self, design):
        return jnp.r_[0., jnp.cumsum(self.lengths(design))]

    def element_residual(self, temperature, previous, length, k_scale, h_scale, dt, material):
        t, old = self.shapes @ temperature, self.shapes @ previous
        storage = length * material.density * h_scale * (
            self.shapes.T @ (self.weights * (material.enthalpy(t) - material.enthalpy(old))))
        flux = k_scale * jnp.sum(self.weights * material.conductivity(t)) * (temperature[0]-temperature[1]) / length
        return storage + dt * flux * jnp.array([1., -1.])

    def _layer_properties(self, index, design):
        return self.materials[index], design.conductivity_scale[index], design.enthalpy_scale[index]

    def _assemble(self, temperature, previous, dt, design):
        lengths = self.lengths(design)
        res, jac = [], []
        for i in range(len(self.materials)):
            material, k_scale, h_scale = self._layer_properties(i, design)
            start, stop = self.offsets[i:i+2]
            conn = self.mesh.elem_nodes[start:stop]
            def element(t, old, length):
                return self.element_residual(t, old, length, k_scale, h_scale, dt, material)
            args = (temperature[conn], previous[conn], lengths[start:stop])
            res.append(jax.vmap(element)(*args))
            jac.append(jax.vmap(jax.jacfwd(element))(*args))
        residual = jnp.zeros(self.mesh.num_nodes).at[self.mesh.elem_nodes].add(jnp.concatenate(res))
        return residual, jnp.concatenate(jac)

    def get_residual_and_tangent_stiffness(self, x, previous, dt, boundary, load, design):
        temperature = self.expand(x, boundary)
        residual, jac = self._assemble(temperature, previous, dt, design)
        residual -= dt * load.source
        data, indices = jac.ravel()[self.tangent_entries], self.tangent_indices
        if self.hot_face == "radiation":
            residual = residual.at[0].add(-dt * net_surface_flux(temperature[0], load.incident_flux, load.ambient, load.emissivity))
            data = jnp.r_[data, dt * 4 * load.emissivity * STEFAN_BOLTZMANN * temperature[0]**3]
            indices = jnp.vstack((indices, jnp.array([[0, 0]])))
        return residual[self.free], BCOO((data, indices), shape=(len(self.free), len(self.free)))

    def is_admissible(self, x, previous, dt, boundary, load, design):
        temperature = self.expand(x, boundary)
        valid = jnp.all(jnp.isfinite(temperature))
        for i, (lo, hi) in enumerate(self.temperature_bounds):
            values = temperature[self.offsets[i]:self.offsets[i+1]+1]
            valid &= jnp.all((values >= lo) & (values <= hi))
        return valid

    def energy_converged(self, x, previous, dt, boundary, load, design):
        """Prevent a stiff conductive layer from loosening the energy tolerance.

        The norm(J*T) roundoff floor is needed for nodal residuals in a highly
        conductive thin backing. Its large conductance is irrelevant to global
        conservation, where internal fluxes cancel. Check the sum separately
        against the enthalpy-evaluation scale, independent of internal
        conductance. Prescribed-face reaction roundoff is included separately.
        """
        residual, _ = self.get_residual_and_tangent_stiffness(x, previous, dt, boundary, load, design)
        temperature = self.expand(x, boundary)
        scale = jnp.array(0.)
        lengths = self.lengths(design)
        for i in range(len(self.materials)):
            material, _, h_scale = self._layer_properties(i, design)
            start, stop = self.offsets[i:i+2]
            t = temperature[self.mesh.elem_nodes[start:stop]] @ self.shapes.T
            capacity = material.heat_capacity(t)
            scale += material.density*h_scale*jnp.sum(lengths[start:stop]*(capacity*jnp.abs(t) @ self.weights))
        # Prescribed-face heat is a reaction involving a temperature gradient;
        # include its evaluation error, including in zero-capacity steady solves.
        if self.hot_face == "prescribed":
            material, k_scale, _ = self._layer_properties(0, design)
            scale += dt*k_scale*material.conductivity(temperature[0])*jnp.sum(jnp.abs(temperature[:2]))/lengths[0]
        if self.back_face == "prescribed":
            material, k_scale, _ = self._layer_properties(-1, design)
            scale += dt*k_scale*material.conductivity(temperature[-1])*jnp.sum(jnp.abs(temperature[-2:]))/lengths[-1]
        tolerance = jnp.maximum(8*jnp.finfo(x.dtype).eps*scale, 1e-12)
        return jnp.abs(jnp.sum(residual)) <= tolerance

    def stored_energy(self, temperature, design):
        energy = jnp.array(0.)
        lengths = self.lengths(design)
        for i in range(len(self.materials)):
            material, _, h_scale = self._layer_properties(i, design)
            start, stop = self.offsets[i:i+2]
            t = temperature[self.mesh.elem_nodes[start:stop]] @ self.shapes.T
            energy += material.density * h_scale * jnp.sum(lengths[start:stop] * (material.enthalpy(t) @ self.weights))
        return energy

    def source_load(self, time, design):
        if self.source is None:
            return jnp.zeros(self.mesh.num_nodes)
        x = self.coordinates(design)[self.mesh.elem_nodes] @ self.shapes.T
        values = self.source(x, time)
        local = self.lengths(design)[:, None] * ((values * self.weights) @ self.shapes)
        return jnp.zeros(self.mesh.num_nodes).at[self.mesh.elem_nodes].add(local)

    @partial(jax.jit, static_argnums=0)
    def integrate(self, initial, times, boundaries, incident_flux, ambient, emissivity, design):
        """Pure JAX forward and implicit differentiation interface."""
        if self.backend == "packed":
            return self._integrate_packed(initial, times, incident_flux, ambient, emissivity, design)
        return self._integrate_reference(initial, times, boundaries, incident_flux, ambient, emissivity, design)

    def _integrate_packed(self, initial, times, incident_flux, ambient, emissivity, design):
        return self._packed.integrate(initial, times, incident_flux, ambient, emissivity,
                                      design, self._packed.source_problem(design))

    def _integrate_reference(self, initial, times, boundaries, incident_flux, ambient, emissivity, design):
        """Pure JAX interface for grad/jit. Use run() for checked production output.

        Reverse AD uses the Newton implicit rule (transpose tangent solves).
        Rematerialized blocks recompute interior steps from block checkpoints
        during the time adjoint. Returned full histories still occupy O(nodes*steps).
        """
        def step(previous, inputs):
            dt, time, boundary, flux, surroundings = inputs
            load = Load(self.source_load(time, design), flux, surroundings, emissivity)
            free = newton_raphson_solve(self, previous[self.free], previous, dt, boundary, load, design)
            temperature = self.expand(free, boundary)
            internal, _ = self._assemble(temperature, previous, dt, design)
            reaction = internal - dt * load.source
            heat_in = reaction[0] / dt if self.hot_face == "prescribed" else net_surface_flux(temperature[0], flux, surroundings, emissivity)
            heat_out = -reaction[-1] / dt if self.back_face == "prescribed" else jnp.array(0.)
            source_heat = jnp.sum(load.source)
            energy = self.stored_energy(temperature, design)
            # Sum the storage terms directly, without subtracting absolute energy.
            storage, _ = self._assemble(temperature, previous, 0., design)
            balance = dt*(heat_in - heat_out + source_heat) - jnp.sum(storage)
            residual, _ = self.get_residual_and_tangent_stiffness(free, previous, dt, boundary, load, design)
            return temperature, (temperature, energy, heat_in, heat_out, source_heat, balance, jnp.linalg.norm(residual))
        inputs = (jnp.diff(times), times[1:], boundaries[1:], incident_flux[1:], ambient[1:])
        size = self.checkpoint_steps
        blocks = (len(times)-1) // size
        blocked = jax.tree.map(lambda a: a[:blocks*size].reshape((blocks, size)+a.shape[1:]), inputs)
        def block(carry, values):
            return jax.lax.scan(step, carry, values)
        carry, grouped = jax.lax.scan(jax.checkpoint(block), initial, blocked)
        _, tail = jax.lax.scan(step, carry, jax.tree.map(lambda a: a[blocks*size:], inputs))
        outputs = jax.tree.map(lambda a, b: jnp.concatenate((a.reshape((-1,)+a.shape[2:]), b)), grouped, tail)
        temperature, energy, *other = outputs
        return EnthalpyHistory(jnp.vstack((initial, temperature)),
                               jnp.r_[self.stored_energy(initial, design), energy], *other)

    def audit_ranges(self, temperature):
        audit = []
        for i, material in enumerate(self.materials):
            values = np.asarray(temperature)[:, self.offsets[i]:self.offsets[i+1]+1]
            lo, hi = self.temperature_bounds[i]
            entry = dict(layer=i, material=material.name, supported_min_K=lo, supported_max_K=hi,
                         property_basis=material.provenance.get("basis", "unspecified"),
                         min_K=float(values.min()), max_K=float(values.max()))
            entry["within_range"] = bool(np.all(np.isfinite(values)) and values.min() >= lo and values.max() <= hi)
            audit.append(entry)
        return audit

    def _validate_design(self, design):
        for array in design:
            if np.shape(array) != (len(self.materials),) or not np.all(np.isfinite(array)) or np.any(np.asarray(array) <= 0):
                raise ValueError("Design thicknesses and property scales must be finite positive layer arrays")
        return design

    def run(self, initial_temperature, times, *, hot_temperature=None, back_temperature=None,
            incident_flux=0., ambient=298.15, emissivity=.8, design=None):
        design = self._validate_design(self.design if design is None else design)
        times = np.asarray(times, float)
        if times.ndim != 1 or len(times) < 2 or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
            raise ValueError("Supply finite, strictly increasing times")
        if not np.isfinite(emissivity) or not 0 <= emissivity <= 1:
            raise ValueError("Emissivity must lie in [0,1]")
        def history(value):
            array = np.broadcast_to([value(t) for t in times] if callable(value) else value, times.shape).astype(float)
            if not np.all(np.isfinite(array)):
                raise ValueError("Boundary histories must be finite")
            return jnp.asarray(array)
        fixed = []
        if self.hot_face == "prescribed":
            if hot_temperature is None:
                raise ValueError("Prescribed hot face needs temperature")
            fixed.append(history(hot_temperature))
        elif hot_temperature is not None:
            raise ValueError("Radiating face cannot also have a prescribed temperature")
        if self.back_face == "prescribed":
            if back_temperature is None:
                raise ValueError("Prescribed back face needs temperature")
            fixed.append(history(back_temperature))
        elif back_temperature is not None:
            raise ValueError("Adiabatic back face cannot have prescribed temperature")
        boundaries = jnp.stack(fixed, axis=1) if fixed else jnp.zeros((len(times), 0))
        initial = jnp.broadcast_to(jnp.asarray(initial_temperature, dtype=float), (self.mesh.num_nodes,))
        if not all(a["within_range"] for a in self.audit_ranges(initial[None, :])):
            raise ValueError("Initial temperatures outside measured property ranges")
        for column, node in enumerate(np.asarray(self.fixed)):
            for i, (lo, hi) in enumerate(self.temperature_bounds):
                if self.offsets[i] <= node <= self.offsets[i+1]:
                    if np.any(np.asarray(boundaries[:, column]) < lo) or np.any(np.asarray(boundaries[:, column]) > hi):
                        raise ValueError("Prescribed temperatures outside measured property ranges")
        ambient_values = history(ambient)
        if np.any(np.asarray(ambient_values) < 0):
            raise ValueError("Radiation temperatures must be in Kelvin")
        result = self.integrate(initial, jnp.asarray(times), boundaries, history(incident_flux), ambient_values,
                                jnp.asarray(emissivity), design)
        audit = self.audit_ranges(result.temperature)
        if not all(a["within_range"] for a in audit):
            raise ValueError(f"Solution outside measured ranges: {audit}")
        return EnthalpyResult(jnp.asarray(times), result, audit, self.backend)
