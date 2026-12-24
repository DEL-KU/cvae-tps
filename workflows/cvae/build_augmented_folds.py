"""Build and save the five material-grouped augmentation folds."""

import argparse
import json
from pathlib import Path

from cvae_tps.cvae.augmentation import build_folds
from cvae_tps.cvae.persistence import write_json
from cvae_tps.paths import output_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = output_directory(args.output, "cvae/augmented_folds")
    output.mkdir(parents=True, exist_ok=True)
    for fold in build_folds():
        write_json(output / f"fold_{fold['fold']}.json", fold)
        print(json.dumps(fold["summary"]))


if __name__ == "__main__":
    main()
