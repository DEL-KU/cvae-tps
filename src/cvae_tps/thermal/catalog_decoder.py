"""Role-wise Gaussian interpolation of source-supported log discrepancies."""

import jax
import jax.numpy as jnp
from jax.scipy.linalg import cho_solve
import numpy as np


class _Curves:
    """Packed source polynomials at a common temperature grid, one row per site."""

    def __init__(self, curves):
        sites = len(curves)
        segments = max(len(c.knots) - 1 for c in curves)
        degree = max(len(c.coefficients) for c in curves)
        knots = np.full((sites, segments + 1), np.inf)
        coefficients = np.zeros((sites, degree, segments))
        for i, c in enumerate(curves):
            knots[i, :len(c.knots)] = c.knots
            coefficients[i, -len(c.coefficients):, :len(c.knots) - 1] = c.coefficients
        self.knots, self.coefficients = map(jnp.asarray, (knots, coefficients))

    def __call__(self, temperatures):
        def evaluate(knots, coefficients, t):
            # Select the interior segment at both support endpoints.
            index = jnp.clip(jnp.searchsorted(knots, t, side="right") - 1,
                             0, jnp.sum(jnp.isfinite(knots)) - 2)
            dx = t - knots[index]
            value = jnp.zeros_like(t)
            for coefficient in coefficients:
                value = value * dx + coefficient[index]
            return value

        return jax.vmap(evaluate)(self.knots, self.coefficients, temperatures)


class CatalogDecoder:
    """Interpolate the log discrepancies over one role's common Kelvin interval."""

    def __init__(self, model, parameters, normalization, points, materials, *, bandwidth):
        self.model, self.parameters, self.normalization = model, parameters, normalization
        points = np.asarray(points, dtype=float)
        if (points.shape != (len(materials), model.latent_dim) or not len(points)
                or not np.isfinite(points).all() or not np.isfinite(bandwidth) or bandwidth <= 0.):
            raise ValueError("Supply one finite latent site per source material and a positive bandwidth")
        self.points = jnp.asarray(points)
        self.bandwidth = bandwidth
        self.bounds = (max(m.bounds[0] for m in materials), min(m.bounds[1] for m in materials))
        if self.bounds[0] >= self.bounds[1]:
            raise ValueError("The role has no common temperature interval")
        kernel = np.asarray(self.kernel(self.points))
        self.condition = np.linalg.cond(kernel)
        if self.condition > 1e8:
            raise ValueError(f"Ill-conditioned Gaussian collocation matrix ({self.condition:.3g})")
        self.factor = jnp.asarray(np.linalg.cholesky(kernel))
        self.k = _Curves([m.conductivity for m in materials])
        self.cp = _Curves([m.enthalpy.derivative() for m in materials])
        self.log_density = jnp.log(jnp.asarray([m.density for m in materials]))
        self.density_residuals = self.log_density - self.original_log_density(self.points)

    def kernel(self, latent):
        distance_squared = jnp.sum((latent[..., None, :] - self.points)**2, axis=-1)
        return jnp.exp(-distance_squared / (2. * self.bandwidth**2))

    def weights(self, latent):
        # Kernel symmetry gives phi(z)^T K^-1 = (K^-1 phi(z))^T.
        radial = self.kernel(latent)
        return cho_solve((self.factor, True), radial.T).T

    def original_log_density(self, latent):
        return np.log(10.) * (self.normalization.log_mean[2] + self.normalization.log_scale[2]
                              * self.model.decode_density(self.parameters, latent))

    def original_log_thermal(self, latent, temperature):
        query = self.normalization.normalize_temperature(temperature)
        bounds = jnp.broadcast_to(self.normalization.normalize_temperature(self.bounds), (len(latent), 2))
        values, _ = self.model.decode_thermal(self.parameters, latent, query, bounds)
        return np.log(10.) * (self.normalization.log_mean[:2] + self.normalization.log_scale[:2] * values)

    def density(self, latent, *, weights=None):
        weights = self.weights(latent) if weights is None else weights
        density = jnp.exp(self.original_log_density(latent) + weights @ self.density_residuals)
        return jnp.where(jnp.isfinite(density) & (density > 0.), density, jnp.nan)

    def _anchor_data(self, t):
        t = jnp.broadcast_to(t, (len(self.points), len(t)))
        k, cp = self.k(t), self.cp(t)
        log_source = jnp.log(jnp.stack((k, cp), axis=-1))
        return log_source - self.original_log_thermal(self.points, t)

    def thermal(self, latent, temperature, *, weights=None):
        t = jnp.asarray(temperature)
        supported = jnp.isfinite(t) & (t >= self.bounds[0]) & (t <= self.bounds[1])
        safe = jnp.where(supported, t, self.bounds[0]).reshape(-1)
        if weights is None:
            weights = self.weights(latent)
        data = self._anchor_data(safe)
        background = self.original_log_thermal(latent[None], safe[None])[0]
        corrected = jnp.exp(background + jnp.einsum("i,itq->tq", weights, data))
        corrected = jnp.where(jnp.isfinite(corrected) & (corrected > 0.), corrected, jnp.nan)
        return jnp.where(supported[..., None], corrected.reshape(t.shape + (2,)), jnp.nan)


class CatalogEnthalpy:
    """Integrate corrected cp on intervals separated by the source knots.

    Project cp onto local Legendre polynomials using Gauss quadrature and
    integrate those polynomials analytically. Build the resulting primitive
    once per latent design, in the JAX graph, outside the time and Newton loops.
    Polynomial source cp is integrated to roundoff at the catalog coordinates.
    """

    def __init__(self, decoder, bounds, reference, order):
        self.decoder, self.reference = decoder, reference
        lower, upper = bounds
        candidates = np.r_[np.asarray(decoder.cp.knots).ravel(),
                           np.linspace(lower, upper, int(np.ceil((upper - lower) / 50.)) + 1)]
        interior = np.unique(candidates[(candidates > lower + 1e-8) & (candidates < upper - 1e-8)
                                        & (np.abs(candidates - reference) > 1e-8)])
        interior = interior[np.r_[True, np.diff(interior) > 1e-8]] if len(interior) else interior
        knots = np.unique(np.r_[lower, interior, reference, upper])
        self.knots = jnp.asarray(knots)
        self.mid = jnp.asarray((knots[:-1] + knots[1:]) / 2.)
        self.half = jnp.asarray(np.diff(knots) / 2.)
        nodes, weights = np.polynomial.legendre.leggauss(order)
        count = min(10, order)
        legendre = np.polynomial.legendre.Legendre
        projection = np.polynomial.legendre.legvander(nodes, count - 1) * (np.arange(count) + .5)
        primitives = np.zeros((count, count + 1))
        for i in range(count):
            coefficients = legendre.basis(i).integ(lbnd=-1.).convert(kind=np.polynomial.Polynomial).coef
            primitives[i, :len(coefficients)] = coefficients
        self.integral_transform = jnp.asarray(((weights[:, None] * projection) @ primitives)[:, ::-1])
        self.query = self.mid[:, None] + self.half[:, None] * nodes
        self.data = decoder._anchor_data(self.query.ravel())[..., 1]

    def prepare(self, latent, weights):
        # Only the latent-dependent linear combination is needed at runtime.
        original = self.decoder.original_log_thermal(latent[None], self.query.reshape(1, -1))[0, :, 1]
        cp = jnp.exp(original + weights @ self.data).reshape(self.query.shape)
        coefficients = (cp @ self.integral_transform) * self.half[:, None]
        offsets = jnp.r_[0., jnp.cumsum(jnp.sum(coefficients, axis=-1))]
        reference = jnp.searchsorted(self.knots, self.reference)
        return coefficients.at[:, -1].add(offsets[:-1] - offsets[reference])

    def evaluate(self, coefficients, temperature):
        t = jnp.asarray(temperature)
        index = jnp.clip(jnp.searchsorted(self.knots, t, side="right") - 1, 0, len(self.mid) - 1)
        x = (t - self.mid[index]) / self.half[index]
        value = jnp.polyval(jnp.moveaxis(coefficients[index], -1, 0), x, unroll=len(coefficients[0]))
        return jnp.where((t >= self.knots[0]) & (t <= self.knots[-1]), value, jnp.nan)
