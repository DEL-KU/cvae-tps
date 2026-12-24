"""Linear multilayer transient conduction, with the reference FE/Newton structure.

Element residual -> vmap/jacfwd -> scatter/BCOO -> shared Newton -> lax.scan.
All quantities are per unit cross-sectional area. Positive hot-face heat enters
the stack; positive back-face heat leaves it. Boundary reactions include the
consistent boundary-node capacity, essential for discrete energy conservation.
"""

from dataclasses import dataclass
from functools import partial
import numpy as np
import jax
import jax.numpy as jnp
from jax.experimental.sparse import BCOO

from .element import Line2
from .mesher import Layer, Mesh1D
from .solver import NonlinearProblem, LinearSolvers, newton_raphson_solve


@dataclass
class ThermalResult:
    times: jax.Array
    temperature: jax.Array
    stored_energy: jax.Array
    heat_in: jax.Array
    heat_out: jax.Array
    energy_balance_error: jax.Array
    residual_norm: jax.Array


class Thermal1D(NonlinearProblem):
    """Constant-property conduction with Dirichlet hot face and insulated/fixed back.

    theta=1 is backward Euler; theta=0.5 is Crank–Nicolson. Boundary histories
    are supplied to run(), so time-varying prescribed values use the same path.
    The element residual is the extension point for Phase 3 material laws.
    """

    def __init__(self, layers, *, back_face="adiabatic", theta=1.0, solver_settings=None):
        if back_face not in ("adiabatic", "prescribed"):
            raise ValueError("back_face must be 'adiabatic' or 'prescribed'")
        if theta not in (0.5, 1.0):
            raise ValueError("theta must be 1 (BE) or 0.5 (CN)")
        settings = {
            "linear": {"solver": LinearSolvers.PETSC, "rtol": 1e-13,
                       "petsc_solver": {"ksp_type": "preonly", "pc_type": "lu"}},
            "nonlinear": {"max_iter": 8, "threshold": 1e-11, "atol": 1e-13},
        }
        for key, value in (solver_settings or {}).items():
            settings[key].update(value)
        super().__init__(settings)
        self.mesh = Mesh1D(layers)
        self.theta, self.back_face = theta, back_face
        n = self.mesh.num_nodes
        fixed = np.array([0] if back_face == "adiabatic" else [0, n - 1])
        self._set_dofs(fixed)

    def _set_dofs(self, fixed):
        """Build sparse free-DOF assembly maps, shared with the enthalpy solver."""
        n = self.mesh.num_nodes
        fixed = np.asarray(fixed, dtype=int)
        free = np.setdiff1d(np.arange(n), fixed)
        if not len(free):
            raise ValueError("Mesh must contain at least one unconstrained node")
        self.fixed, self.free = jnp.asarray(fixed), jnp.asarray(free)
        conn = np.asarray(self.mesh.elem_nodes)
        rows = np.repeat(conn, 2, axis=1).ravel()
        cols = np.tile(conn, (1, 2)).ravel()
        mapping = np.full(n, -1)
        mapping[free] = np.arange(len(free))
        mask = (mapping[rows] >= 0) & (mapping[cols] >= 0)
        self.tangent_entries = jnp.asarray(np.flatnonzero(mask))
        self.tangent_indices = jnp.asarray(np.column_stack((mapping[rows[mask]], mapping[cols[mask]])))

    def compute_elem_residual(self, temperature, previous, length, k, capacity, dt):
        mass = Line2.mass(length, capacity)
        weighted = self.theta * temperature + (1 - self.theta) * previous
        # Evaluate K*T as equal/opposite element fluxes. This avoids subtracting
        # two large k*T/h terms when absolute temperatures have a large offset.
        flux = k / length * (weighted[0] - weighted[1])
        return mass @ (temperature - previous) + dt * flux * jnp.array([1., -1.])

    def expand(self, free_temperature, boundary):
        return jnp.zeros(self.mesh.num_nodes).at[self.free].set(free_temperature).at[self.fixed].set(boundary)

    def element_arguments(self, temperature, previous, dt):
        mesh = self.mesh
        return (temperature[mesh.elem_nodes], previous[mesh.elem_nodes],
                mesh.lengths, mesh.conductivity, mesh.capacity, dt)

    def full_residual(self, temperature, previous, dt):
        elem = jax.vmap(self.compute_elem_residual, in_axes=(0, 0, 0, 0, 0, None))(
            *self.element_arguments(temperature, previous, dt))
        return jnp.zeros(self.mesh.num_nodes).at[self.mesh.elem_nodes].add(elem)

    def get_residual_and_tangent_stiffness(self, x, previous, dt, boundary):
        temperature = self.expand(x, boundary)
        residual = self.full_residual(temperature, previous, dt)[self.free]
        elem_jac = jax.vmap(jax.jacfwd(self.compute_elem_residual), in_axes=(0, 0, 0, 0, 0, None))(
            *self.element_arguments(temperature, previous, dt))
        tangent = BCOO((elem_jac.ravel()[self.tangent_entries], self.tangent_indices),
                       shape=(len(self.free), len(self.free)))
        return residual, tangent

    def energy(self, temperature):
        """Integral rho*cp*T dx [J/m²], using the same consistent FE capacity."""
        return jnp.sum(self.mesh.capacity * self.mesh.lengths *
                       jnp.mean(temperature[self.mesh.elem_nodes], axis=1))

    @partial(jax.jit, static_argnums=0)
    def _integrate(self, initial, times, boundaries):
        def step(previous, inputs):
            dt, boundary = inputs
            free = newton_raphson_solve(self, previous[self.free], previous, dt, boundary)
            temperature = self.expand(free, boundary)
            residual = self.full_residual(temperature, previous, dt)
            heat_in = residual[0] / dt
            heat_out = -residual[-1] / dt if self.back_face == "prescribed" else jnp.array(0.)
            # Directly integrate the increment to avoid cancellation of large baselines.
            delta_energy = self.energy(temperature - previous)
            balance = dt * (heat_in - heat_out) - delta_energy
            return temperature, (temperature, self.energy(temperature), heat_in,
                                 heat_out, balance, jnp.linalg.norm(residual[self.free]))
        return jax.lax.scan(step, initial, (jnp.diff(times), boundaries[1:]))[1]

    def run(self, initial_temperature, times, hot_face, back_temperature=None):
        """Integrate over strictly increasing times, including the initial time.

        Boundary data: scalar, callable(time), or one value per supplied time.
        Initial temperature is scalar or nodal. Its boundary values are retained
        as the left limit at t=0: a surface step is applied in the first solve,
        so the boundary-node energy increment is included in the first balance.
        Heat rates are step averages under the selected theta method.
        """
        times = np.asarray(times, dtype=np.float64)
        if times.ndim != 1 or len(times) < 2 or not np.all(np.isfinite(times)) or np.any(np.diff(times) <= 0):
            raise ValueError("times must contain at least two finite, increasing values")
        initial = np.broadcast_to(np.asarray(initial_temperature, dtype=np.float64), (self.mesh.num_nodes,)).copy()
        if not np.all(np.isfinite(initial)):
            raise ValueError("Initial temperatures must be finite")
        def history(value):
            data = [value(t) for t in times] if callable(value) else value
            data = np.broadcast_to(np.asarray(data, dtype=np.float64), times.shape)
            if not np.all(np.isfinite(data)):
                raise ValueError("Boundary temperatures must be finite")
            return data
        boundaries = [history(hot_face)]
        if self.back_face == "prescribed":
            if back_temperature is None:
                raise ValueError("Prescribed back face requires back_temperature")
            boundaries.append(history(back_temperature))
        elif back_temperature is not None:
            raise ValueError("Adiabatic back face does not accept a temperature")
        values = self._integrate(jnp.asarray(initial), jnp.asarray(times), jnp.asarray(np.column_stack(boundaries)))
        temperature, energy, heat_in, heat_out, balance, residual = values
        return ThermalResult(jnp.asarray(times), jnp.vstack((initial, temperature)),
                             jnp.concatenate((self.energy(jnp.asarray(initial))[None], energy)),
                             heat_in, heat_out, balance, residual)
