"""Compute one conditional mass field without rendering figures."""

import argparse
from importlib import import_module

VIEWS = {
    "backing-slice": "backing_slice",
    "backing-projection": "backing_projection",
    "insulation-projection": "insulation_projection",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("view", choices=VIEWS)
    args, remaining = parser.parse_known_args()
    import_module(f"{__package__}.{VIEWS[args.view]}").main(remaining)


if __name__ == "__main__":
    main()
