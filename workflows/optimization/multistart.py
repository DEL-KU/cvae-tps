"""Execute a multi-start TPS optimization."""

import argparse
import json
from pathlib import Path

from cvae_tps.paths import ROOT, output_directory
from cvae_tps.optimization.tps_design import MATERIAL_ONLY, SIMULTANEOUS, evaluator_factory
from cvae_tps.optimization.multistart import run_multistart


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/tps_optimization.json")
    parser.add_argument("--mode", choices=(MATERIAL_ONLY, SIMULTANEOUS), default=MATERIAL_ONLY)
    parser.add_argument("--baseline-only", action="store_true", help="Run only the original catalog start")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    default_name = f"tps_{'baseline' if args.baseline_only else 'multistart'}_{args.mode.replace('-', '_')}.csv"
    output = (output_directory(args.output.parent, "optimization/multistart") / args.output.name
              if args.output else output_directory(None, "optimization/multistart") / default_name)
    output.parent.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    make_evaluator, groups, _, _ = evaluator_factory(config)
    baseline_ids = [layer["baseline_material"] for layer in config["layers"]]
    options = {key: value for key, value in config["optimizer"].items()
               if key not in ("enthalpy_order", "max_iterations")}
    run_multistart(make_evaluator, groups, baseline_ids, output, mode=args.mode,
                   baseline_only=args.baseline_only, **options)


if __name__ == "__main__":
    main()
