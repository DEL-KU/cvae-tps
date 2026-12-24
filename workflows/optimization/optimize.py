"""Optimize TPS thickness and materials or enumerate catalog designs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from cvae_tps.cvae.persistence import sha256, write_json
from cvae_tps.paths import ROOT, output_directory
from cvae_tps.optimization.tps_design import MODES, SIMULTANEOUS, enumerate_catalog, evaluator_factory, optimize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/tps_optimization.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mode", choices=MODES, default=SIMULTANEOUS)
    mode.add_argument("--enumerate-catalog", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = output_directory(args.output, "optimization/optimize")
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    checkpoint = ROOT / config["checkpoint_directory"] / "model.pt"
    metadata = dict(settings=config, settings_sha256=sha256(args.config), checkpoint_sha256=sha256(checkpoint))
    make_evaluator, groups, _, _ = evaluator_factory(config)
    options = {key: value for key, value in config["optimizer"].items() if key != "enthalpy_order"}
    if args.enumerate_catalog:
        cases = []
        for ids, result in enumerate_catalog(make_evaluator, groups, **options):
            mass = f"M/M0 = {result.iterates[-1][1][0]:.8g}, " if result.iterates else ""
            print(f"{', '.join(ids)}  {mass}{result.message}")
            cases.append(dict(materials=ids, design=np.asarray(result.x).tolist(), converged=bool(result.success),
                              termination=result.message, iterations=result.nit,
                              normalized_mass=float(result.iterates[-1][1][0]) if result.iterates else None))
        write_json(output / "optimization.json", dict(metadata, mode="enumeration", cases=cases,
                                                     wall_s=perf_counter()-started))
        return

    evaluator = make_evaluator()
    weights = [np.asarray(group) == layer["baseline_material"] for group, layer in zip(groups, config["layers"])]
    start = evaluator.variables.pack(np.ones(len(groups)), weights)
    result = optimize(evaluator, start, args.mode, **options)
    print(f"{result.message} ({result.nit} iterations)")
    normalized_mass = float(result.iterates[-1][1][0]) if result.iterates else None
    thickness = np.asarray(evaluator.variables.design(result.x).thickness) * 1000.
    weights = [np.asarray(row).tolist() for row in evaluator.variables.weights(result.x)]
    if normalized_mass is not None:
        print(f"M/M0 = {normalized_mass:.8g}")
    print("Thickness [mm]", thickness)
    print("Material weights", weights)
    write_json(output / "optimization.json", dict(
        metadata, mode=args.mode, thickness_mm=thickness.tolist(), material_weights=weights,
        materials=groups, normalized_mass=normalized_mass, converged=bool(result.success),
        termination=result.message, iterations=result.nit, backend=evaluator.stack.backend,
        history=[dict(design=x.tolist(), objective_and_constraints=y.tolist()) for x, y in result.iterates],
        wall_s=perf_counter()-started))


if __name__ == "__main__":
    main()
