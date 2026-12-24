"""Validate the source database and export its compact model index."""

import argparse
import json
from pathlib import Path

from cvae_tps.material_models.manifest import DEFAULT_DATABASE, DEFAULT_MANIFEST, build_manifest
from cvae_tps.paths import output_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = output_directory(args.output_dir, "materials/manifest")
    manifest = build_manifest(args.database.read_bytes(), args.database.name)
    output.mkdir(parents=True, exist_ok=True)
    path = output / DEFAULT_MANIFEST.name
    # The training and verification workflows hash the file bytes on both platforms.
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")
    print(f"Wrote {len(manifest['models'])} models to {path}")


if __name__ == "__main__":
    main()
