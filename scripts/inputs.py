"""Manage and verify the competition data and the frozen replay snapshots."""

import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
P01_FILES = (
    "research/oof/wall/oof_wall_stack.csv",
    "research/oof/wall/test_wall_stack.csv",
    "research/oof/oof_refresh/sameer/oof.csv",
    "research/oof/oof_refresh/sameer/submission.csv",
    "research/public_refresh_20261126/dhan/predictions/oof/18_wide_mix_oof.npy",
    "research/public_refresh_20261126/dhan/predictions/oof/18_wide_mix_test.npy",
)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def file_manifest():
    return load_json(EVIDENCE / "inputs.json")["files"]


def competition_paths():
    return [name for name, metadata in file_manifest().items() if metadata["role"] == "competition"]


def snapshot_paths(scope):
    if scope == "p01":
        return P01_FILES
    return [name for name, metadata in file_manifest().items() if metadata["role"] != "competition"]


def verify(path, metadata):
    if not path.is_file():
        raise FileNotFoundError(f"Missing required input: {path}")
    if path.stat().st_size != metadata["bytes"] or sha256(path) != metadata["sha256"]:
        raise ValueError(f"Checksum mismatch: {path}. Expected {metadata['sha256']}")


def copy_data(source, destination):
    manifest = file_manifest()
    for name in competition_paths():
        original = source / name
        verify(original, manifest[name])
        shutil.copyfile(original, destination / name)


def build_snapshot(source, destination, scope):
    manifest = file_manifest()
    paths = snapshot_paths(scope)
    if destination.exists():
        raise FileExistsError(f"Snapshot already exists: {destination}")
    for name in paths:
        verify(source / name, manifest[name])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="snapshot-", dir=destination.parent) as work:
        temporary = Path(work) / destination.name
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
            for name in paths:
                archive.write(source / name, name)
        os.link(temporary, destination)
    return len(paths)


def unpack_snapshot(source, destination, scope, *, names=None):
    manifest = file_manifest()
    with ZipFile(source) as archive:
        file_names = archive.namelist()
        members = set(file_names)
        if len(members) != len(file_names):
            raise ValueError("Duplicate names in snapshot")
        requested = snapshot_paths(scope) if names is None else names
        for name in requested:
            if name not in members:
                raise ValueError(f"{source.name} does not contain {name}")
            if archive.getinfo(name).file_size != manifest[name]["bytes"]:
                raise ValueError(f"Unexpected uncompressed size: {name}")
            path = destination / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as original, path.open("wb") as target:
                shutil.copyfileobj(original, target)
            verify(path, manifest[name])
