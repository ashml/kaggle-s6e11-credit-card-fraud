"""Record Kaggle campaign changes and collect completed experiment artifacts."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

RUNS = {
    "C02": ("ashml/s6e11-glm-offset-bpe-ablations", "cpu_glm_v2"),
    "C03": ("ashml/s6e11-empirical-bayes-density-oof", "cpu_density"),
    "C04": ("ashml/s6e11-glm-offset-frequency-normalization", "cpu_glm_rate"),
    "L02-S": ("ashml/s6e11-compact-target-first-tpu-smoke", "tpu_smoke"),
    "L02": ("ashml/s6e11-compact-target-first-tpu", "tpu_full"),
    "M01": ("ashml/s6e11-family-meta-stack-oof", "cpu_meta"),
    "J02": ("ashml/s6e11-sparse-digit-glm-convergence", "cpu_joint_sparse_v2"),
    "J03": ("ashml/s6e11-shared-token-context-splines", "cpu_joint_structured"),
    "J04": ("ashml/s6e11-asymmetric-windows-linear-trees", "cpu_transfer_windows"),
    "J05": ("ashml/s6e11-pairwise-residual-mlp", "cpu_transfer_pairwise"),
    "J06": ("ashml/s6e11-origin-teacher-ablation", "cpu_transfer_teacher"),
    "J07": ("ashml/s6e11-fold-safe-attention-residual", "cpu_transfer_attention"),
    "J08": ("ashml/s6e11-final-pairwise-disagreement", "cpu_final_meta"),
}


def kaggle(*args):
    return subprocess.run(
        [sys.executable, "-X", "utf8", "-m", "kaggle", "-W", "kernels", *args],
        capture_output=True, encoding="utf-8", errors="replace", timeout=180 if args[0] == "output" else 55,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", nargs="*", help="Campaign run IDs, defaults to every run")
    cli.add_argument("--download", action="store_true")
    args = cli.parse_args()
    unknown = set(args.runs) - RUNS.keys()
    if unknown:
        cli.error(f"Unknown run IDs: {', '.join(sorted(unknown))}")
    event_file = Path("research/campaign_events.jsonl")
    event_file.parent.mkdir(parents=True, exist_ok=True)
    last = {}
    if event_file.is_file():
        for line in event_file.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            last[event["run"]] = {k: v for k, v in event.items() if k != "time_msk"}
    for run in args.runs or RUNS:
        slug, folder = RUNS[run]
        state = kaggle("status", slug)
        response = state.stdout + state.stderr
        match = re.search(r"KernelWorkerStatus\.([A-Z_]+)", response)
        status = match[1] if match else ("NOT_STARTED" if "404" in response or "Not Found" in response else "UNKNOWN")
        item = {"run": run, "kernel": slug, "status": status}
        if status in {"UNKNOWN", "ERROR"}:
            item["detail"] = response.strip()[:500]
        if status == "COMPLETE":
            out = Path("artifacts/campaign") / folder
            metric_path = out / "metrics.json"
            if args.download:
                if run == "L02-S":
                    files = r"(metrics\.json|fold_0\.npz)$"
                    expected = ["metrics.json", "parts/fold_0.npz"]
                else:
                    files = (r"(metrics\.json|oof\.parquet|test_scores\.parquet|"
                             r"submission_(own|diagnostic)\.csv|test_fold_[0-4]\.npz)$")
                    expected = ["metrics.json", "oof.parquet", "test_scores.parquet"]
                    if run in {"C02", "C04", "J02", "J03", "J04", "J05", "J06", "J07"}:
                        expected += [f"test_fold_{fold}.npz" for fold in range(5)]
                download = kaggle("output", slug, "-p", str(out), "-q", "--file-pattern", files, "--page-size", "80")
                if download.returncode:
                    raise RuntimeError(f"Could not collect {run}: {download.stdout}{download.stderr}")
                missing = [file for file in expected if not (out / file).is_file()]
                if missing:
                    raise FileNotFoundError(f"{run} outputs missing: {', '.join(missing)}")
            if metric_path.is_file():
                item["metrics"] = str(metric_path)
                item["metrics_sha256"] = hashlib.sha256(metric_path.read_bytes()).hexdigest()
        if last.get(run) != item:
            timestamp = datetime.now(timezone(timedelta(hours=3))).isoformat(timespec="seconds")
            with event_file.open("a", encoding="utf-8") as target:
                target.write(json.dumps({"time_msk": timestamp, **item}, ensure_ascii=False) + "\n")
        print(f"{run}: {item['status']}" + (f" · {item['metrics']}" if "metrics" in item else ""), flush=True)


if __name__ == "__main__":
    main()
