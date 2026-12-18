"""Refit the original standalone tree blend or the J08 meta-layer on CPU."""

import argparse
import hashlib
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from inputs import EVIDENCE, ROOT, copy_data, load_json, sha256, unpack_snapshot, verify as verify_input, write_json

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


def refit_j08(work, args, output):
    from cpu_final_meta import main

    if args.j08_features is not None:
        verify_input(args.j08_features, load_json(EVIDENCE / "j08_public_input.json"))
        main(root=work, out=output, meta_inputs=args.j08_features)
        return

    sources = [f"{folder}/{name}" for folder, *names in J08_INPUTS.values() for name in names]
    unpack_snapshot(args.snapshot, work / "archive", "full", names=sources)
    for slug, (folder, *names) in J08_INPUTS.items():
        destination = work / slug
        destination.mkdir()
        for name in names:
            shutil.move(work / "archive" / folder / name, destination / name)
    main(root=work, out=output, export_features=args.export_j08_features)


def export_j08_submissions(output):
    from blend import percentile

    reference = load_json(EVIDENCE / "submission_checksums.json")
    scores = pd.read_parquet(output / "test_scores.parquet")
    checks = {}
    for name in ("bce", "pairwise"):
        filename = f"late_J08_{name}.csv"
        path = output / filename
        pd.DataFrame({"id": scores.id, "is_fraud": percentile(scores[name])}).to_csv(path, index=False)
        digest = hashlib.sha256(rankdata(scores[name]).astype("<f8").tobytes()).hexdigest()
        checks[name] = {"rank_sha256": digest, "rank_match": digest == reference[filename]["rank_sha256"],
                        "csv_sha256": sha256(path), "historical_csv_sha256": reference[filename]["sha256"]}
    write_json(output / "submission_verification.json", checks)
    print(f"J08 submission ranks matched: {sum(item['rank_match'] for item in checks.values())}/2")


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
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--snapshot", type=Path)
    source.add_argument("--j08-features", type=Path, help="Release archive for training the J08 meta-layer")
    parser.add_argument("--export-j08-features", type=Path, help="Save the inputs derived from the historical snapshot")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4, help="Thread count for the tree blend")
    args = parser.parse_args()
    if args.model == "j08" and args.snapshot is None and args.j08_features is None:
        parser.error("j08 requires --snapshot or --j08-features")
    if args.model == "trees" and (args.snapshot or args.j08_features or args.export_j08_features):
        parser.error("tree training uses the competition CSVs directly")
    if args.export_j08_features is not None and args.snapshot is None:
        parser.error("--export-j08-features requires --snapshot")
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
            refit_j08(work, args, results)
            run = "cpu_final_meta"
        else:
            from train import main as train

            train(data_dir=data, out=results, threads=args.threads)
            run = "own_trees"
        results.rename(output)
    verify(output, run)
    if run == "cpu_final_meta":
        export_j08_submissions(output)


if __name__ == "__main__":
    main()
