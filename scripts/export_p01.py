"""Export only the P01 ensemble's own pre-zone rankings for a public replay."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import rankdata

from inputs import copy_data, sha256, unpack_snapshot
from replay import blend_p01, load_p01_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix="s6e11-public-", dir=args.output.parent) as temp:
        work = Path(temp)
        copy_data(args.data_dir, work)
        unpack_snapshot(args.snapshot, work, "p01")
        train, test, _, _ = load_p01_data(work)
        pair = blend_p01(work, train, test)
        with args.output.open("xb") as handle:
            # Twice the average rank preserves ties in an integer array.
            np.savez_compressed(handle, oof=(2 * rankdata(pair.oof)).astype("<u4"),
                                test=(2 * rankdata(pair.test)).astype("<u4"))

    print(f"SHA-256 {sha256(args.output)}")


if __name__ == "__main__":
    main()
