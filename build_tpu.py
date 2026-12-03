"""Create private Kaggle packages from the pinned Storyteller JAX reference."""

import ast
import hashlib
import json
from pathlib import Path

PINNED_SOURCE = Path(
    "research/sources/tpu/s6e11-gpt-2-storyteller-on-tpu-seed-2027-8-ep.ipynb"
)
PINNED_SHA256 = "076bbdc7cac4a64990bdaa6bf965f1b7032d00249298fbf8e147e43fdf7b4cf4"
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r} in the pinned reference")
    return text.replace(old, new, 1)


def package_tpu(profile):
    if profile not in ("tpu-smoke", "tpu-full"):
        raise ValueError(f"Unknown TPU profile {profile}")
    smoke = profile == "tpu-smoke"
    payload = PINNED_SOURCE.read_bytes()
    if hashlib.sha256(payload).hexdigest() != PINNED_SHA256:
        raise ValueError("Unexpected upstream notebook hash")
    original = json.loads(payload)
    lib, scoring = ["".join(original["cells"][index]["source"]) for index in (2, 3)]
    if not lib.startswith("# === LIB START") or not scoring.startswith("def auc("):
        raise ValueError("Unexpected upstream cell layout")
    lib = replace_once(lib, '[f"{c} is {v}" for v in uniq]', '[f"{c}={v}" for v in uniq]')
    lib = replace_once(lib, '[f", {c} is {v}" for v in uniq]', '[f"; {c}={v}" for v in uniq]')
    lib = replace_once(lib, 'resolve/main/{fname}', f'resolve/{GPT2_REVISION}/{{fname}}')
    source = (
        "# JAX Storyteller adapted for S6E11 from Davut Kursun and Mojjeed's public notebooks.\n"
        "# Target-first method from Chris Deotte's S6E10 write-up.\n"
        f"# Upstream notebook SHA-256 {PINNED_SHA256}.\n\n"
        + lib + "\n\n" + scoring
    )
    driver = Path("tpu_driver.py").read_text(encoding="utf-8") + f"\nmain(smoke={smoke})\n"
    ast.parse(source)
    ast.parse(driver)
    path = Path("kaggle") / profile.replace("-", "_")
    path.mkdir(parents=True, exist_ok=True)
    cells = [
        {
            "cell_type": "markdown", "metadata": {},
            "source": [
                "Private S6E11 experiment adapted from "
                "[Davut Kursun](https://www.kaggle.com/code/davutkursun/s6e11-gpt-2-storyteller-on-tpu-seed-2027-8-ep) "
                "and [Mojjeed](https://www.kaggle.com/code/mojjeed/s6e11-k9-gpt-2-storyteller-tpu). "
                "Target-first method from [Chris Deotte](https://www.kaggle.com/competitions/playground-series-s6e10/discussion/754683)."
            ],
        },
        *[
            {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
             "source": cell.splitlines(True)}
            for cell in ("%%writefile storyteller.py\n" + source, driver)
        ],
    ]
    notebook = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4, "nbformat_minor": 4,
    }
    suffix = "-smoke" if smoke else ""
    metadata = {
        "id": f"ashml/s6e11-compact-target-first-tpu{suffix}",
        "title": f"S6E11 Compact Target First TPU{' Smoke' if smoke else ''}",
        "code_file": "training.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": False, "enable_tpu": True, "enable_internet": True,
        "machine_shape": "TpuV5E8", "dataset_sources": ["uditjain13/credit-card-fraud-detection-2026"],
        "kernel_sources": [], "competition_sources": ["playground-series-s6e11"],
    }
    (path / "training.ipynb").write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    (path / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
