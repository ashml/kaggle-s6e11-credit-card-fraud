"""Build a replay ZIP from the preserved S6E11 working directory."""

import argparse
from pathlib import Path

from inputs import build_snapshot, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scope", choices=("p01", "full"), default="full")
    args = parser.parse_args()
    count = build_snapshot(args.workspace, args.output, args.scope)
    print(f"Packed {count} files into {args.output}")
    print(f"SHA-256 {sha256(args.output)}")


if __name__ == "__main__":
    main()
