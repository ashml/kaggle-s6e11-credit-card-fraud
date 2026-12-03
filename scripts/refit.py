"""Refit the original standalone tree blend or the J08 meta-layer on CPU."""

import argparse
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from inputs import EVIDENCE, ROOT, copy_data, load_json, unpack_snapshot, write_json

sys.path.insert(0, str(ROOT))

J08_INPUTS = {
    "s6e11-fraud-series-artifacts": ("research/oof/goodpjw", "wide_lm_stack_nested.npy", "wide_lm_stack_test.npy"),
    "s6e11-the-0-9526-wall-who-still-adds-signal": ("research/oof/wall", "oof_wall_stack.csv", "test_wall_stack.csv"),
    "s6e11-fraud-part-3-final-blend-lb-0-953": (
        "research/final_20261130/sources/j08_dhan/oof", "18_wide_mix_oof.npy", "18_wide_mix_test.npy"
    ),
    "s6e11-fraud-wide-pooled-stack-every-bank-found": (
        "research/final_20261130/sources/j08_sameer", "oof.csv", "submission.csv"
    ),
    "s6e11-shared-token-context-splines": ("artifacts/campaign/cpu_joint_structured", "oof.parquet", "test_scores.parquet"),
}


def refit_j08(work, snapshot, output):
    from cpu_final_meta import main

    sources = [f"{folder}/{name}" for folder, *names in J08_INPUTS.values() for name in names]
    unpack_snapshot(snapshot, work / "archive", "full", names=sources)
    for slug, (folder, *names) in J08_INPUTS.items():
        destination = work / slug
        destination.mkdir()
        for name in names:
            shutil.move(work / "archive" / folder / name, destination / name)
    main(root=work, out=output)


def verify(output, run):
    actual = load_json(output / "metrics.json")
    expected = load_json(EVIDENCE / "campaign" / f"{run}.json")
    metric, tolerance = ("auc", 2e-6) if run == "cpu_final_meta" else ("pooled_auc", 2e-5)
    if actual.get("fold_sha256") != expected.get("fold_sha256"):
        raise ValueError("Training fold hash differs")
    comparison = {}
    for name, old in expected["metrics"].items():
        new = actual["metrics"][name][metric]
        comparison[name] = {"auc": new, "historical_auc": old[metric], "delta": new - old[metric]}
        print(f"{name} {new:.9f} (historical {old[metric]:.9f})")
    write_json(output / "refit_comparison.json", {"auc_tolerance": tolerance, "models": comparison})
    for name, check in comparison.items():
        np.testing.assert_allclose(check["auc"], check["historical_auc"], atol=tolerance, rtol=0, err_msg=name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("trees", "j08"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4, help="Thread count for the tree blend")
    args = parser.parse_args()
    if args.model == "j08" and args.snapshot is None:
        parser.error("j08 requires the full input snapshot")
    if args.threads < 1:
        parser.error("--threads must be positive")
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="s6e11-refit-", dir=output.parent) as folder:
        work = Path(folder)
        data = work / "playground-series-s6e11"
        data.mkdir()
        copy_data(args.data_dir, data)
        results = work / "results"
        if args.model == "j08":
            refit_j08(work, args.snapshot, results)
            run = "cpu_final_meta"
        else:
            from train import main as train

            train(data_dir=data, out=results, threads=args.threads)
            run = "own_trees"
        results.rename(output)
    verify(output, run)


if __name__ == "__main__":
    main()
