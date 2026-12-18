"""Rebuild the archived final predictions from data and pinned upstream inputs."""

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from inputs import EVIDENCE, ROOT, copy_data, load_json, sha256, unpack_snapshot, write_json

sys.path.insert(0, str(ROOT))
from blend import TARGET, percentile
from stack_experiments import FLAGS, aligned_pair, arrays_pair, demote, risk_zones, weighted

PIPELINE = ("blend.py", "stack_experiments.py", "prepare_submission_batch.py", "final_audit_20261130.py")
P01 = "P01_open_stacks.csv"
ATOL = 1e-12


def load_p01_data(work):
    columns = ["id", "merchant_risk_score", "velocity_score", *FLAGS]
    train = pd.read_csv(work / "train.csv", usecols=[*columns, TARGET])
    test = pd.read_csv(work / "test.csv", usecols=columns)
    y = train[TARGET].to_numpy(dtype=np.int8)
    folds = np.full(len(y), -1, dtype=np.int8)
    for fold, (_, valid) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
        folds[valid] = fold
    train["fold"] = folds
    expected_fold_hash = load_json(EVIDENCE / "ensemble.json")["fold_sha256"]
    if hashlib.sha256(folds.tobytes()).hexdigest() != expected_fold_hash:
        raise ValueError("Cross-validation fold hash differs")
    return train, test, y, folds


def blend_p01(work, train, test):

    def csv_pair(folder, left, right, columns):
        directory = work / "research/oof" / folder
        return aligned_pair(pd.read_csv(directory / left), pd.read_csv(directory / right), columns, train, test)

    davut = csv_pair("wall", "oof_wall_stack.csv", "test_wall_stack.csv", ("stack_all", "stack_all"))
    sameer = csv_pair("oof_refresh/sameer", "oof.csv", "submission.csv", ("nested_winner", TARGET))
    dhan_folder = work / "research/public_refresh_20261126/dhan/predictions/oof"
    dhan_values = [np.load(dhan_folder / f"18_wide_mix_{part}.npy", allow_pickle=False) for part in ("oof", "test")]
    dhan = arrays_pair(*dhan_values, len(train), len(test))
    return weighted([pair.transformed("logit_rank") for pair in (davut, dhan, sameer)], (.5, .25, .25))


def rebuild_p01(work, scores=None):
    train, test, y, folds = load_p01_data(work)
    if scores is None:
        raw = blend_p01(work, train, test)
    else:
        expected = load_json(EVIDENCE / "public_replay.json")["sha256"]
        if sha256(scores) != expected:
            raise ValueError(f"P01 score archive checksum differs: {scores}")
        with np.load(scores, allow_pickle=False) as archive:
            raw = arrays_pair(archive["oof"], archive["test"], len(train), len(test))
    zones, counts = risk_zones(train, test, y, folds)
    result = demote(raw, zones["z1_z3"])

    out = work / "artifacts"
    out.mkdir()
    pd.DataFrame({"id": test.id, TARGET: percentile(result.test)}).to_csv(out / P01, index=False)
    pd.DataFrame({"id": train.id, TARGET: y, "fold": folds, "p01_margin": result.oof}).to_parquet(
        out / "p01_oof.parquet", index=False
    )
    expected = load_json(EVIDENCE / "submission_batch.json")["candidates"]["P01_open_stacks"]["metrics"]
    fold_auc = [roc_auc_score(y[folds == fold], result.oof[folds == fold]) for fold in range(5)]
    auc = roc_auc_score(y, result.oof)
    np.testing.assert_allclose(auc, expected["auc"], rtol=0, atol=ATOL)
    np.testing.assert_allclose(fold_auc, [item["auc"] for item in expected["folds"]], rtol=0, atol=ATOL)
    write_json(out / "p01_metrics.json", {"auc": auc, "fold_auc": fold_auc, "zones": counts})
    return auc


def compare_points(replayed, archived, metric):
    if replayed.keys() != archived.keys():
        raise ValueError(f"Different candidate sets for {metric}")
    for name, result in replayed.items():
        reference = archived[name]
        if result is None and reference is None:
            continue
        np.testing.assert_allclose(result[metric], reference[metric], atol=ATOL, rtol=0, err_msg=name)
        if "fold_auc" in reference:
            np.testing.assert_allclose(result["fold_auc"], reference["fold_auc"], atol=ATOL, rtol=0, err_msg=name)
        if "folds" in reference:
            np.testing.assert_allclose([item["auc"] for item in result["folds"]],
                                       [item["auc"] for item in reference["folds"]], atol=ATOL, rtol=0, err_msg=name)


def rebuild_full(work):
    for script in PIPELINE:
        shutil.copyfile(ROOT / script, work / script)

    def run(script, *args):
        subprocess.run([sys.executable, "-u", script, *args], cwd=work, check=True)

    run("blend.py", "--own", "artifacts/own_trees", "--neural", "artifacts/own_neural")
    run("prepare_submission_batch.py")
    run("final_audit_20261130.py")
    run("final_audit_20261130.py", "--diagnostics-dir", "artifacts/postmortem_20261201/diagnostics")

    out = work / "artifacts"
    ensemble = load_json(out / "ensemble/metrics.json")
    archived_ensemble = load_json(EVIDENCE / "ensemble.json")
    if ensemble["fold_sha256"] != archived_ensemble["fold_sha256"]:
        raise ValueError("Cross-validation fold hash differs")
    compare_points(ensemble["metrics"], archived_ensemble["metrics"], "pooled_auc")
    batch = load_json(out / "submissions_20261129/manifest.json")
    compare_points({n: x["metrics"] for n, x in batch["candidates"].items()},
                   {n: x["metrics"] for n, x in load_json(EVIDENCE / "submission_batch.json")["candidates"].items()},
                   "auc")
    final = load_json(out / "postmortem_20261201/diagnostic_oof.json")
    reference = load_json(EVIDENCE / "diagnostic_oof.json")
    compare_points(final["f42"], reference["f42"], "auc")
    heldout = load_json(out / "final_20261130/audit.json")["heldout"]
    compare_points(heldout, load_json(EVIDENCE / "final_audit.json")["heldout"], "delta")
    return final["baseline"]["P01"]


def verify_submissions(out, sample_ids, scope):
    checksums = load_json(EVIDENCE / "submission_checksums.json")
    records = {row["fileName"]: row for row in load_json(EVIDENCE / "kaggle_receipts.json")}
    scores = load_json(EVIDENCE / "scores.json")["submissions"]
    candidates = [row for row in scores if scope == "full" or row["file"] == P01]
    generated = {}
    for row in candidates:
        name = row["file"]
        record = records[name]
        if (row["submission_ref"], row["public_auc"], row["private_auc"]) != (
            record["ref"], record["publicScore"], record["privateScore"]
        ):
            raise ValueError(f"Published historical score and receipt disagree for {name}")
        path, = out.rglob(name)
        frame = pd.read_csv(path)
        if list(frame.columns) != ["id", TARGET] or not frame[TARGET].between(0, 1).all():
            raise ValueError(f"Invalid submission: {path}")
        np.testing.assert_array_equal(frame.id.to_numpy(), sample_ids)
        ranks = rankdata(frame[TARGET]).astype("<f8")
        digest = hashlib.sha256(ranks.tobytes()).hexdigest()
        if digest != checksums[name]["rank_sha256"]:
            raise ValueError(f"Submission rank hash differs: {name}")
        generated[name] = {"path": path.relative_to(out).as_posix(), "rank_sha256": digest,
                           "csv_sha256": sha256(path), "archived_csv_sha256": checksums[name]["sha256"]}
    return generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--snapshot", type=Path, help="Original historical component predictions")
    source.add_argument("--p01-scores", type=Path, help="Public pre-zone blend scores, for P01 only")
    parser.add_argument("--output", type=Path, required=True, help="New directory for verified results")
    parser.add_argument("--scope", choices=("p01", "full"), default="full")
    args = parser.parse_args()
    if args.p01_scores is not None and args.scope != "p01":
        parser.error("--p01-scores requires --scope p01")
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="s6e11-", dir=output.parent) as temp:
        work = Path(temp)
        copy_data(args.data_dir, work)
        if args.snapshot is not None:
            unpack_snapshot(args.snapshot, work, args.scope)
        auc = rebuild_full(work) if args.scope == "full" else rebuild_p01(work, args.p01_scores)
        out = work / "artifacts"
        ids = pd.read_csv(work / "sample_submission.csv", usecols=["id"]).id.to_numpy()
        verified = verify_submissions(out, ids, args.scope)
        write_json(out / "replay_report.json", {
            "scope": args.scope, "input": "pre-zone blend scores" if args.p01_scores else "historical snapshot",
            "p01_oof_auc": auc, "auc_tolerance": ATOL,
            "submission_rank_match_count": len(verified), "submissions": verified,
        })
        if args.scope == "full":
            generated = work / "generated"
            generated.mkdir()
            for name in ("ensemble", "submissions_20261129", "final_20261130",
                         "postmortem_20261201", "replay_report.json"):
                (out / name).rename(generated / name)
            out = generated
        out.rename(output)
    print(f"P01 OOF AUC {auc:.12f}; {len(verified)} submission ranks verified")
    print(output / "replay_report.json")


if __name__ == "__main__":
    main()
