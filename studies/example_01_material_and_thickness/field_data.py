"""Describe the variables and projection geometry of a conditional mass field."""

import json

import numpy as np


def save_field(path, rows, evaluator, groups, layer, fixed_material, origin, basis, boundary, variables):
    """Save the samples and the information needed to interpret them."""
    path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    metadata = field_metadata(rows, evaluator, groups, layer, fixed_material, origin, basis, boundary, variables)
    path.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def field_metadata(rows, evaluator, groups, layer, fixed_material, origin, basis, boundary, variables):
    return dict(
        quantity="Minimum TPS areal mass normalized by the baseline mass",
        units="dimensionless",
        baseline_mass_kg_m2=evaluator.mass_scale,
        latent_role=("insulation", "backing")[layer],
        fixed_material=fixed_material,
        optimization_variables=variables,
        material_order=[list(group) for group in groups],
        origin=np.asarray(origin).tolist(),
        basis=np.asarray(basis).tolist(),
        hull=np.asarray(boundary).tolist(),
        feasible=[row["mass"] is not None for row in rows],
    )
