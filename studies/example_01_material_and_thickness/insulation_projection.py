"""Compute the Example 1 insulation-plane field with PEKK-A backing fixed."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import ConvexHull

from studies.example_01_material_and_thickness.backing_slice import sample_points
from studies.example_01_material_and_thickness.backing_projection import conditional_minimum
from cvae_tps.optimization.tps_design import ROOT, evaluator_factory
from .field_data import save_field


def projection(sites):
    origin = sites["myers2000_aetb8"]
    u = sites["myers2000_aetb12"] - origin
    u /= np.linalg.norm(u)
    v = sites["myers2000_li900"] - origin
    v -= (v @ u) * u
    v /= np.linalg.norm(v)
    c, s = np.cos(np.deg2rad(35)), np.sin(np.deg2rad(35))
    return origin, np.column_stack((u, v)) @ np.array([[c, s], [-s, c]])


def main(argv=None):
    from cvae_tps.paths import output_directory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Run file to write or resume")
    parser.add_argument("--subdivisions", type=int, default=0)
    args = parser.parse_args(argv)
    if args.cache is None:
        args.cache = output_directory(None, "example_01_material_and_thickness") / "insulation_projection.json"
    else:
        args.cache = output_directory(args.cache, "example_01_material_and_thickness")
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    factory, groups, sites, _ = evaluator_factory(json.loads((ROOT/"configs/tps_optimization.json").read_text()))
    evaluator = factory()
    anchors = evaluator.variables.coordinates[0]
    origin, basis = projection(sites)
    projected = (anchors-origin) @ basis
    boundary = projected[ConvexHull(projected).vertices]
    points = np.unique(np.array(sample_points(boundary, args.subdivisions)).round(12), axis=0)
    backing = (np.array(groups[1]) == "hanemann2025_pekk_a").astype(float)
    rows = json.loads(args.cache.read_text()) if args.cache.exists() else []
    print(f"Target {len(points)} samples; PEKK-A backing fixed; 32-solve optimization budget per start.", flush=True)
    for point in points:
        if any(np.linalg.norm(point-row["point"]) < 1e-10 for row in rows):
            continue
        result = conditional_minimum(evaluator, backing, anchors, projected, point, layer=0)
        row = dict(point=point.tolist(), **result)
        rows.append(row)
        save_field(args.cache, rows, evaluator, groups, 0, "hanemann2025_pekk_a",
                   origin, basis, boundary, ["thicknesses", "insulation weights giving the same projection"])
        print(json.dumps(row), flush=True)
    print(f"Elapsed {perf_counter()-started:.2f} s", flush=True)


if __name__ == "__main__":
    main()
