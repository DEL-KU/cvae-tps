"""Interface-fitted 1D adaptation of the reference mesher's connectivity layout."""

from dataclasses import dataclass
import numpy as np
import jax.numpy as jnp


@dataclass(frozen=True)
class Layer:
    """SI units: thickness [m], k [W/(m K)], rho [kg/m³], cp [J/(kg K)]."""

    thickness: float
    conductivity: float
    density: float
    heat_capacity: float
    elements: int
    name: str = ""

    def __post_init__(self):
        values = (self.thickness, self.conductivity, self.density, self.heat_capacity)
        if not all(np.isfinite(v) and v > 0 for v in values):
            raise ValueError("Layer thickness and material properties must be finite and positive")
        if isinstance(self.elements, bool) or not isinstance(self.elements, (int, np.integer)) or self.elements < 1:
            raise ValueError("Each layer needs a positive integer element count")


class Mesh1D:
    """Shared interface nodes enforce perfect thermal contact; no lumped layers."""

    def __init__(self, layers):
        self.layers = tuple(layers)
        if not self.layers:
            raise ValueError("At least one layer is required")
        coords, materials, offset = [0.0], [], 0.0
        for i, layer in enumerate(self.layers):
            coords.extend(offset + np.linspace(0, layer.thickness, layer.elements + 1)[1:])
            materials.extend([i] * layer.elements)
            offset += layer.thickness
        self.coords = jnp.asarray(coords, dtype=jnp.float64)
        self.layer_ids = jnp.asarray(materials)
        self.num_nodes = len(coords)
        self.num_elems = len(materials)
        self.elem_nodes = jnp.asarray(np.column_stack((np.arange(self.num_elems), np.arange(1, self.num_nodes))))
        self.lengths = jnp.diff(self.coords)
        self.conductivity = jnp.asarray([self.layers[i].conductivity for i in materials])
        self.capacity = jnp.asarray([self.layers[i].density * self.layers[i].heat_capacity for i in materials])
