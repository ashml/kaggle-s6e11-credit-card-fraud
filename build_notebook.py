"""Package a private Kaggle experiment from the source files."""

import argparse
import ast
import json
from pathlib import Path

JOINT_RUNS = {
    "joint-sparse": ("cpu_joint_sparse_v2", "s6e11-sparse-digit-glm-convergence", "S6E11 Sparse Digit GLM Convergence", "fit_joint"),
    "joint-structured": ("cpu_joint_structured", "s6e11-shared-token-context-splines", "S6E11 Shared Token Context Splines", "fit_structured"),
}
TRANSFER_RUNS = {
    "transfer-windows": ("cpu_transfer_windows", "s6e11-asymmetric-windows-linear-trees",
                         "S6E11 Asymmetric Windows Linear Trees", "fit_windows"),
    "transfer-pairwise": ("cpu_transfer_pairwise", "s6e11-pairwise-residual-mlp",
                          "S6E11 Pairwise Residual MLP", "fit_pairwise"),
    "transfer-teacher": ("cpu_transfer_teacher", "s6e11-origin-teacher-ablation",
                         "S6E11 Origin Teacher Ablation", "fit_teacher"),
    "transfer-attention": ("cpu_transfer_attention", "s6e11-fold-safe-attention-residual",
                           "S6E11 Fold Safe Attention Residual", "fit_attention"),
}
BPE_RUNS = {**JOINT_RUNS, **TRANSFER_RUNS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("trees", "neural", "glm-v2", "glm-rate", "tpu-smoke",
                                               "tpu-full", "meta", "final-meta", "density", *BPE_RUNS))
    parser.add_argument("--extra-member", action="append", nargs=3, default=[], metavar=("NAME", "KERNEL", "COLUMN"))
    args = parser.parse_args()
    if args.extra_member and args.experiment != "meta":
        parser.error("--extra-member is available for the meta experiment")
    if args.experiment.startswith("tpu-"):
        from build_tpu import package_tpu

        package_tpu(args.experiment)
        return

    train = Path("train.py").read_text(encoding="utf-8")
    internet = args.experiment in ("glm-v2", "glm-rate", *BPE_RUNS)
    datasets, kernels = [], []
    if args.experiment in BPE_RUNS:
        folder, slug, title, runner = BPE_RUNS[args.experiment]
        path = Path("kaggle") / folder
        sources = []
        modules = ["train.py", "glm_v2.py", "cpu_features.py", "cpu_joint_glm.py"]
        runner_module, views_module, view_builder = "cpu_joint_glm", "cpu_joint_glm", "build_joint_views"
        if args.experiment in TRANSFER_RUNS:
            modules.append("cpu_transfer.py")
            runner_module = "cpu_transfer"
        if args.experiment == "transfer-pairwise":
            modules.append("neural.py")
        if args.experiment == "transfer-teacher":
            datasets = ["uditjain13/credit-card-fraud-detection-2026"]
            views_module, view_builder = "cpu_transfer", "build_source_views"
        for name in modules:
            source = Path(name).read_text(encoding="utf-8")
            ast.parse(source)
            sources.append(f"%%writefile {name}\n" + source)
        invocation = f"""from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from {runner_module} import {runner}
from {views_module} import {view_builder}
from glm_v2 import TOKENIZER_URL
from train import main

with TemporaryDirectory() as folder:
    tokenizer_path = Path(folder) / "tokenizer.json"
    with urlopen(TOKENIZER_URL, timeout=60) as response:
        tokenizer_path.write_bytes(response.read())
    views = partial({view_builder}, tokenizer_path=tokenizer_path)
    main({runner}, submit_member=None, view_builder=views)
"""
        ast.parse(invocation)
        sources.append(invocation)
    elif args.experiment == "final-meta":
        path = Path("kaggle/cpu_final_meta")
        slug = "s6e11-final-pairwise-disagreement"
        title = "S6E11 Final Pairwise Disagreement"
        datasets = ["goodpjw2008/s6e11-fraud-series-artifacts"]
        kernels = [
            "davutkursun/s6e11-the-0-9526-wall-who-still-adds-signal",
            "sameershaikh27/s6e11-fraud-wide-pooled-stack-every-bank-found",
            "dhananjayk2609/s6e11-fraud-part-3-final-blend-lb-0-953",
            "ashml/s6e11-shared-token-context-splines",
        ]
        sources = []
        for name in ("blend.py", "stack_experiments.py", "cpu_final_meta.py"):
            source = Path(name).read_text(encoding="utf-8")
            ast.parse(source)
            sources.append(f"%%writefile {name}\n" + source)
        sources.append("from cpu_final_meta import main\nmain()\n")
    elif args.experiment == "meta":
        path = Path("kaggle/cpu_meta")
        slug = "s6e11-family-meta-stack-oof"
        title = "S6E11 Family Meta Stack OOF"
        datasets = [
            "goodpjw2008/s6e11-fraud-series-artifacts", "megayak/s6e11-target-first-lm",
            "masayakawamata/s6e11-gpt2-target-first-oof",
        ]
        kernels = [
            "davutkursun/s6e11-the-0-9526-wall-who-still-adds-signal",
            "sameershaikh27/s6e11-fraud-wide-pooled-stack-every-bank-found",
            "dhananjayk2609/s6e11-fraud-part-3-final-blend-lb-0-953",
            "ashml/s6e11-digit-glm-offset-oof",
        ]
        extra = []
        for name, kernel, column in args.extra_member:
            if kernel.count("/") != 1 or not name.isidentifier() or not column.isidentifier():
                parser.error("Extra members require an identifier, an owner/slug kernel, and a column")
            kernels.append(kernel)
            extra.append((name, kernel.split("/")[1], column))
        sources = []
        for name in ("blend.py", "stack_experiments.py", "meta_stack.py"):
            source = Path(name).read_text(encoding="utf-8")
            ast.parse(source)
            sources.append(f"%%writefile {name}\n" + source)
        invocation = f"from meta_stack import main\nmain(extra_members={extra!r})\n"
        ast.parse(invocation)
        sources.append(invocation)
    elif args.experiment == "density":
        path = Path("kaggle/cpu_density")
        slug = "s6e11-empirical-bayes-density-oof"
        title = "S6E11 Empirical Bayes Density OOF"
        model = Path("generative.py").read_text(encoding="utf-8")
        sources = [
            "%%writefile train.py\n" + train,
            model + '\n\nfrom train import main\nmain(train_generative, "density_conditional")\n',
        ]
        ast.parse(sources[1])
    elif args.experiment in ("glm-v2", "glm-rate"):
        rate = args.experiment == "glm-rate"
        path = Path("kaggle") / ("cpu_glm_rate" if rate else "cpu_glm_v2")
        slug = "s6e11-glm-offset-frequency-normalization" if rate else "s6e11-glm-offset-bpe-ablations"
        title = "S6E11 GLM Offset Frequency Normalization" if rate else "S6E11 GLM Offset BPE Ablations"
        runner = "partial(train_glm_v2, normalized_support=True)" if rate else "train_glm_v2"
        member = "offset_bpe_rate" if rate else "offset_bpe"
        model = Path("glm_v2.py").read_text(encoding="utf-8")
        sources = [
            "%%writefile train.py\n" + train,
            model + f"\n\nfrom functools import partial\nfrom train import main\n"
                    f"main({runner}, {member!r}, tokenized_views)\n",
        ]
        ast.parse(sources[1])
    elif args.experiment == "neural":
        path = Path("kaggle/cpu_neural")
        slug = "s6e11-digit-residual-mlp-oof"
        title = "S6E11 Digit Residual MLP OOF"
        neural = Path("neural.py").read_text(encoding="utf-8")
        sources = [
            "%%writefile train.py\n" + train,
            neural + '\n\nfrom train import main\nmain(train_neural_models, "residual_mlp")\n',
        ]
        ast.parse(sources[1])
    else:
        path = Path("kaggle/cpu_v1")
        slug = "s6e11-digit-glm-offset-oof"
        title = "S6E11 Digit GLM Offset OOF"
        sources = [train]
    ast.parse(train)
    path.mkdir(parents=True, exist_ok=True)
    notebook = {
        "cells": [
            {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
             "source": source.splitlines(True)} for source in sources
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4, "nbformat_minor": 4,
    }
    metadata = {
        "id": f"ashml/{slug}", "title": title, "code_file": "training.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": False, "enable_internet": internet, "dataset_sources": datasets,
        "kernel_sources": list(dict.fromkeys(kernels)), "competition_sources": ["playground-series-s6e11"],
    }
    (path / "training.ipynb").write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    (path / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
