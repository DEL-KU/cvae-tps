"""Run one of the four TPS design examples."""

import argparse
import hashlib
from importlib import import_module
import json
from pathlib import Path
import subprocess
from time import perf_counter

from cvae_tps.paths import ARTIFACTS, ROOT, output_directory

EXAMPLES = {
    1: ("example_01_material_and_thickness", "Material and thickness", "design_summary.csv", (), ("--quick",)),
    2: ("example_02_temperature_dependence", "Temperature dependence", "selected.json", (), ("--phase", "verify")),
    3: ("example_03_layer_sequencing", "Layer sequencing", "scalability.json", ("--scalability",), ("--quick",)),
    4: ("example_04_graded_insulation", "Graded insulation", "results.json", (), ("--quick",)),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", nargs="?", type=int, choices=tuple(EXAMPLES))
    parser.add_argument("--list", action="store_true", help="List numbered design examples")
    parser.add_argument("--compare", action="store_true", help="Compare this fresh run with the retained reference")
    parser.add_argument("--quick", action="store_true", help="Run a reduced case for a workflow check")
    parser.add_argument("--output", type=Path, help="Empty destination for this run")
    args = parser.parse_args(argv)
    if args.list:
        if args.example is not None or args.compare or args.quick or args.output is not None:
            parser.error("--list is a standalone command")
        for number, (_, title, *_) in EXAMPLES.items():
            print(f"Example {number} | {title}")
        return 0
    if args.example is None:
        parser.error("Select an example number or use --list")

    task, title, filename, full, reduced = EXAMPLES[args.example]
    label = f"Example {args.example} | {title}"
    reference = ARTIFACTS / task
    output = output_directory(args.output, task)
    if output.exists() and any(output.iterdir()):
        parser.error("Use an empty output directory for a fresh run")
    print(label, flush=True)
    print(f"Run directory: {output}", flush=True)
    if args.compare:
        print(f"Reference: {reference / filename}", flush=True)
        print(f"Computed:  {output / filename}", flush=True)
        before = digest(reference / filename)
    driver = import_module(f"studies.{task}.run")
    started = perf_counter()
    failure = None
    try:
        driver.main(["--output", str(output), *(reduced if args.quick else full)])
    except (OSError, ValueError, RuntimeError, AssertionError) as error:
        if not args.compare:
            raise
        failure = f"{type(error).__name__}: {error}"
        print(failure, flush=True)
    finally:
        if args.compare and digest(reference / filename) != before:
            raise RuntimeError(f"Reference changed during execution: {reference / filename}")
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=False,
                                  text=True, capture_output=True).stdout.strip() or None
    except FileNotFoundError:
        revision = None
    output.mkdir(parents=True, exist_ok=True)
    metadata = dict(example=args.example, title=title, reduced=args.quick, revision=revision,
                    status="incomplete" if failure or args.quick else "complete", error=failure,
                    wall_s=perf_counter()-started, checkpoint_sha256=digest(ARTIFACTS / "cvae/model.pt"))
    if args.compare:
        metadata["reference_sha256"] = before
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if args.compare:
        from studies.comparison import compare

        metrics = import_module(f"studies.{task}.comparison")
        return compare(label, output, reference, filename, metrics.measurements, reduced=args.quick,
                       failure=failure, required=getattr(metrics, "REQUIRED_CASES", ()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
