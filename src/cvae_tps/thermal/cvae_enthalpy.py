"""Couple the trajectory CVAE to the implicit transient enthalpy solver."""

from collections.abc import Callable
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .catalog_decoder import CatalogEnthalpy
from .enthalpy1d import Enthalpy1D
from .mesher import Layer
from .packed_materials import LayerLaw, PackedStack, SourceLaws, conductivity_table, value_and_slope


class CVAEDesign(NamedTuple):
    """One temperature-independent latent row and one thickness per layer."""

    latent: jax.Array
    thickness: jax.Array


class _CatalogDesign(NamedTuple):
    latent: jax.Array
    thickness: jax.Array
    laws: tuple
    density: jax.Array


class _FrozenDesign(NamedTuple):
    latent: jax.Array
    thickness: jax.Array
    thermal: jax.Array
    density: jax.Array


class _MaterialSupport(NamedTuple):
    name: str
    bounds: tuple[float, float]
    provenance: dict


class _DecodedMaterial(NamedTuple):
    density: jax.Array
    conductivity: Callable
    heat_capacity: Callable
    enthalpy: Callable


class CVAEEnthalpy1D(Enthalpy1D):
    """Decode SI material laws inside the residual with fixed CVAE weights.

    ``model``, ``parameters``, and ``normalization`` are the first three
    outputs of ``cvae_tps.cvae.persistence.load_model``. Supply one Kelvin support
    interval per layer, covering the common enthalpy reference temperature.
    ``run`` audits a candidate and ``integrate`` accepts a ``CVAEDesign`` for
    JAX differentiation. Both use the same fixed mesh connectivity.

    ``fixed_materials`` maps layer indices to source models and uses a None
    decoder at each fixed layer. Conductivity projection is opt-in. For a
    native conductivity law, ``projected_heat_capacity`` selects the derivative
    of projected enthalpy for the Newton energy-scale check.
    """

    def __init__(self, model, parameters, normalization, latent, bounds, thicknesses, elements,
                 *, reference_temperature=298.15, enthalpy_order=64, layer_names=None, database_decoder=None,
                 constant_properties=False, fixed_materials=None, project_conductivity=False,
                 projected_heat_capacity=False, **solver_options):
        self.model = model
        self.parameters = parameters
        self.normalization = normalization
        self.catalog_decoders = None if database_decoder is None else tuple(database_decoder)
        self.constant_properties = constant_properties
        self.fixed_materials = dict(fixed_materials or {})
        self.projected_heat_capacity = projected_heat_capacity or project_conductivity
        self.catalog_enthalpy = self.catalog_conductivity = None
        bounds = np.asarray(bounds, dtype=float)
        count = len(elements)
        if (count == 0 or bounds.shape != (count, 2) or not np.isfinite(bounds).all()
                or np.any(bounds[:, 0] <= 0) or np.any(bounds[:, 0] >= bounds[:, 1])):
            raise ValueError("Supply one positive, finite Kelvin interval per layer")
        decoded_bounds = bounds[[i not in self.fixed_materials for i in range(count)]]
        if (np.ndim(reference_temperature) != 0 or not np.isfinite(reference_temperature)
                or np.any(reference_temperature < decoded_bounds[:, 0])
                or np.any(reference_temperature > decoded_bounds[:, 1])):
            raise ValueError("The enthalpy reference must lie in every layer's supported interval")
        if not isinstance(enthalpy_order, int) or enthalpy_order < 1:
            raise ValueError("enthalpy_order must be a positive integer")
        self.reference_temperature = float(reference_temperature)
        nodes, weights = np.polynomial.legendre.leggauss(enthalpy_order)
        self.enthalpy_nodes = jnp.asarray((1 + nodes) / 2)
        self.enthalpy_weights = jnp.asarray(weights / 2)
        self.normalized_bounds = normalization.normalize_temperature(bounds)
        if self.fixed_materials and self.catalog_decoders is None:
            raise ValueError("Mixed fixed source layers require explicit catalog decoder slots")
        if project_conductivity and (self.catalog_decoders is None or constant_properties):
            raise ValueError("Conductivity projection requires temperature-dependent catalog decoders")
        if self.catalog_decoders is not None:
            if (len(self.catalog_decoders) != count
                    or set(self.fixed_materials) != {i for i, decoder in enumerate(self.catalog_decoders) if decoder is None}
                    or any(decoder is not None and tuple(interval) != decoder.bounds
                           for decoder, interval in zip(self.catalog_decoders, bounds))):
                raise ValueError("Each corrected layer needs a decoder with matching role support")
            if not constant_properties:
                tables = {decoder: CatalogEnthalpy(decoder, decoder.bounds, reference_temperature, enthalpy_order)
                          for decoder in dict.fromkeys(self.catalog_decoders) if decoder is not None}
                self.catalog_enthalpy = tuple(tables.get(decoder) for decoder in self.catalog_decoders)
                if project_conductivity:
                    k_tables = {decoder: conductivity_table(decoder, reference_temperature, enthalpy_order)
                                for decoder in tables}
                    self.catalog_conductivity = tuple(k_tables.get(decoder) for decoder in self.catalog_decoders)
                self.decoder_groups = tuple(
                    (decoder, tuple(i for i, item in enumerate(self.catalog_decoders) if item is decoder))
                    for decoder in tables)

        design = self._validate_design(CVAEDesign(latent, thicknesses))
        if layer_names is None:
            layer_names = [f"CVAE layer {index + 1}" for index in range(count)]
        if len(layer_names) != count:
            raise ValueError("Supply one name per layer")

        materials, layers = [], []
        for index, (name, length, count_elements) in enumerate(zip(layer_names, design.thickness, elements)):
            interval = tuple(bounds[index])
            latent_row = design.latent[index]
            if index in self.fixed_materials:
                material = self.fixed_materials[index]
                mid = sum(interval) / 2.
                materials.append(material)
                layers.append(Layer(float(length), float(material.conductivity(mid)), material.density,
                                    float(material.heat_capacity(mid)), count_elements, material.name))
                continue
            conductivity, heat_capacity = map(float, self._decode_thermal(index, latent_row, sum(interval) / 2))
            density = self._decode_density(latent_row, index)
            basis = "Catalog-consistent CVAE decoder" if database_decoder is not None else "CVAE decoder"
            materials.append(_MaterialSupport(name, interval, {"basis": basis}))
            layers.append(Layer(float(length), conductivity, float(density), heat_capacity,
                                count_elements, name))
        solver_options.setdefault("temperature_bounds", bounds)
        self._initialize_stack(materials, layers, design, **solver_options)

    def _packed_limitation(self):
        limitation = self._packed_geometry_limitation()
        if limitation is not None:
            return limitation
        if any(getattr(type(self), name) is not getattr(CVAEEnthalpy1D, name) for name in (
                "_layer_properties", "_decode_thermal", "_decode_density", "_prepare")):
            return "custom CVAE property laws"
        if self.catalog_decoders is None and not self.constant_properties:
            return "temperature-dependent uncorrected CVAE quadrature"
        if not all(SourceLaws.supports(m) for m in self.fixed_materials.values()):
            return "non-polynomial fixed source property laws"
        return None

    def _make_packed(self):
        return PackedStack(self, fixed=self.fixed_materials,
                           decoders=self.catalog_decoders or (None,)*len(self.materials),
                           h_tables=self.catalog_enthalpy, k_tables=self.catalog_conductivity,
                           frozen=self.constant_properties)

    def _validate_design(self, design):
        if not isinstance(design, CVAEDesign):
            raise ValueError("Supply a CVAEDesign with latent coordinates and thicknesses")
        count = len(self.normalized_bounds)
        latent = np.asarray(design.latent, dtype=float)
        thickness = np.asarray(design.thickness, dtype=float)
        if latent.shape != (count, self.model.latent_dim) or not np.isfinite(latent).all():
            raise ValueError("Supply one finite CVAE latent vector per layer")
        if thickness.shape != (count,) or not np.isfinite(thickness).all() or np.any(thickness <= 0):
            raise ValueError("Supply one finite positive thickness per layer")
        return CVAEDesign(jnp.asarray(latent), jnp.asarray(thickness))

    def _decode_thermal(self, index, latent, temperature, weights=None):
        if self.catalog_decoders is not None:
            return self.catalog_decoders[index].thermal(latent, temperature, weights=weights)
        temperature = jnp.asarray(temperature)
        query = self.normalization.normalize_temperature(temperature.reshape(1, -1))
        thermal, _ = self.model.decode_thermal(self.parameters, latent[None], query,
                                               self.normalized_bounds[index][None])
        thermal = self.normalization.inverse_thermal(thermal).reshape(temperature.shape + (2,))
        return jnp.where(jnp.isfinite(thermal) & (thermal > 0), thermal, jnp.nan)

    def _decode_density(self, latent, index=None):
        if self.catalog_decoders is not None:
            if index is not None:
                if index in self.fixed_materials:
                    return jnp.asarray(self.fixed_materials[index].density)
                return self.catalog_decoders[index].density(latent)
            return jnp.stack([self._decode_density(z, i) for i, z in enumerate(latent)])
        density = self.normalization.inverse_density(self.model.decode_density(self.parameters, latent))
        return jnp.where(jnp.isfinite(density) & (density > 0), density, jnp.nan)

    def _layer_properties(self, index, design):
        if index in self.fixed_materials:
            return self.fixed_materials[index], 1., 1.
        latent = design.latent[index]
        lower, upper = self.materials[index].bounds
        if self.constant_properties:
            if isinstance(design, _FrozenDesign):
                conductivity, heat_capacity = design.thermal[index]
                density = design.density[index]
            else:
                conductivity, heat_capacity = self._decode_thermal(index, latent, self.reference_temperature)
                density = self._decode_density(latent, index)

            def bounded(temperature, value):
                return jnp.where((temperature >= lower) & (temperature <= upper), value, jnp.nan)

            def enthalpy(temperature):
                return bounded(temperature, heat_capacity * (temperature - self.reference_temperature))

            return _DecodedMaterial(density, lambda t: bounded(t, conductivity),
                                    lambda t: bounded(t, heat_capacity), enthalpy), 1., 1.

        decoder = None if self.catalog_decoders is None else self.catalog_decoders[index]
        density = (design.density[index] if isinstance(design, _CatalogDesign)
                   else self._decode_density(latent, index))
        weights = None
        if decoder is not None:
            table = self.catalog_enthalpy[index]
            if isinstance(design, _CatalogDesign):
                weights, coefficients = design.laws[index].weights, design.laws[index].enthalpy
            else:
                weights = decoder.weights(latent)
                coefficients = table.prepare(latent, weights)

        def conductivity(temperature):
            if self.catalog_conductivity is not None:
                law = self.catalog_conductivity[index]
                coeff = (design.laws[index].conductivity if isinstance(design, _CatalogDesign)
                         else law.prepare(latent, weights))
                return value_and_slope(lambda t: law.evaluate(coeff, t), temperature)[1]
            return self._decode_thermal(index, latent, temperature, weights)[..., 0]

        def heat_capacity(temperature):
            if self.projected_heat_capacity and decoder is not None:
                return value_and_slope(enthalpy, temperature)[1]
            return self._decode_thermal(index, latent, temperature, weights)[..., 1]

        def enthalpy(temperature):
            if decoder is not None:
                return table.evaluate(coefficients, temperature)
            temperature = jnp.asarray(temperature)
            interval = temperature - self.reference_temperature
            query = self.reference_temperature + interval[..., None] * self.enthalpy_nodes
            integral = interval * (heat_capacity(query) @ self.enthalpy_weights)
            return jnp.where((temperature >= lower) & (temperature <= upper), integral, jnp.nan)

        return _DecodedMaterial(density, conductivity, heat_capacity, enthalpy), 1., 1.

    def _prepare(self, design):
        if self.constant_properties:
            thermal = jnp.stack([jnp.zeros(2) if i in self.fixed_materials else
                                 self._decode_thermal(i, latent, self.reference_temperature)
                                 for i, latent in enumerate(design.latent)])
            return _FrozenDesign(*design, thermal, self._decode_density(design.latent))
        if self.catalog_decoders is None:
            return design
        laws, density = [None]*len(design.latent), [None]*len(design.latent)
        for i, material in self.fixed_materials.items():
            density[i] = jnp.asarray(material.density)
        for decoder, indices in self.decoder_groups:
            latent = design.latent[jnp.asarray(indices)]
            weights = decoder.weights(latent)
            rho = decoder.density(latent, weights=weights)
            h = jax.vmap(self.catalog_enthalpy[indices[0]].prepare)(latent, weights)
            k = (jnp.empty((len(indices), 0)) if self.catalog_conductivity is None else
                 jax.vmap(self.catalog_conductivity[indices[0]].prepare)(latent, weights))
            for row, i in enumerate(indices):
                laws[i] = LayerLaw(latent[row], weights[row], k[row], h[row])
                density[i] = rho[row]
        return _CatalogDesign(*design, tuple(laws), jnp.stack(density))

    @partial(jax.jit, static_argnums=0)
    def integrate(self, initial, times, boundaries, incident_flux, ambient, emissivity, design):
        """Use one prepared design for the primal history and implicit derivatives."""
        return self._integrate_prepared(initial, times, boundaries, incident_flux, ambient, emissivity,
                                        self._prepare(design))

    def _integrate_prepared(self, initial, times, boundaries, incident_flux, ambient, emissivity, design):
        if self.backend == "packed":
            if isinstance(design, _FrozenDesign):
                problem = self._packed.cvae_problem(design.thickness, design.density, (), design.thermal)
            else:
                problem = self._packed.cvae_problem(design.thickness, design.density, design.laws)
            return self._packed.integrate(initial, times, incident_flux, ambient, emissivity, design, problem)
        return self._integrate_reference(initial, times, boundaries, incident_flux, ambient, emissivity, design)

    def _layer_mass(self, prepared):
        density = (self._decode_density(prepared.latent) if isinstance(prepared, CVAEDesign)
                   else prepared.density)
        return density * prepared.thickness
