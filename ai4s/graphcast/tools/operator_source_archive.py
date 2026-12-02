"""Export or restore only the runtime files pinned by a GraphCast training policy."""

import argparse
import ctypes
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "retest-source-manifest.json"
# Limits comfortably above the four locked source trees (26 MB, largest file 183 KB).
MANIFEST_LIMIT = 2 * 1024 * 1024
FILE_LIMIT = 8 * 1024 * 1024
TREE_LIMIT = 128 * 1024 * 1024
PROFILES = {
    "c550-parent": ("c550_c03e.json", "base_manifest_sha256"),
    "c550-c03e": ("c550_c03e.json", "accepted_manifest_sha256"),
    "810e-clip-six": ("training_platform_operators.json", "source_manifest_sha256"),
    "bw1101-mm-full-store": ("bw1101_mm_full_store.json", "accepted_manifest_sha256"),
}


def policy_sha256(profile):
    filename, key = PROFILES[profile]
    policy = json.loads((ROOT / "configs/flaggems" / filename).read_text())
    if profile == "810e-clip-six":
        policy = policy["thead"]
    return policy[key]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_manifest(data, expected):
    if sha256(data) != expected:
        raise ValueError("source manifest SHA256 differs from training policy")
    records = json.loads(data)
    if not isinstance(records, dict) or not records:
        raise ValueError("empty or invalid source manifest")
    for name, digest in records.items():
        parts = name.split("/")
        if (
            name == MANIFEST
            or "\\" in name
            or ":" in name
            or "\0" in name
            or any(part in ("", ".", "..") for part in parts)
        ):
            raise ValueError(f"unsafe manifest path: {name!r}")
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"invalid source SHA256: {name}")
    return records


def verified_file(data, name, digest):
    if sha256(data) != digest:
        raise ValueError(f"source SHA256 mismatch: {name}")
    return data


def limited_read(stream, limit, name):
    data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"file exceeds source archive limit: {name}")
    return data


def new_path(path):
    path = Path(path)
    if os.path.lexists(path):
        raise FileExistsError(f"destination exists: {path}")
    return path.parent.resolve() / path.name


def write_member(archive, name, data):
    # Fixed timestamp and permissions, independent of checkout or host.
    info = zipfile.ZipInfo(name)
    info.create_system = 3
    info.external_attr = (stat.S_IFREG | 0o644) << 16
    archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)


def export_snapshot(profile, source_root, archive_path, manifest=None):
    root = Path(source_root).resolve(strict=True)
    with Path(manifest or root / MANIFEST).open("rb") as stream:
        raw = limited_read(stream, MANIFEST_LIMIT, MANIFEST)
    records = read_manifest(raw, policy_sha256(profile))
    destination = new_path(archive_path)
    if destination.is_relative_to(root):
        raise ValueError("archive destination overlaps source tree")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent) as tmp:
        with zipfile.ZipFile(tmp, "w") as archive:
            write_member(archive, MANIFEST, raw)
            total = 0
            for name, digest in sorted(records.items()):
                source = root / name
                if source.resolve(strict=True) != source or not source.is_file():
                    raise ValueError(f"expected a regular source file: {name}")
                with source.open("rb") as stream:
                    data = limited_read(stream, FILE_LIMIT, name)
                total += len(data)
                if total > TREE_LIMIT:
                    raise ValueError("source tree exceeds archive limit")
                write_member(archive, name, verified_file(data, name, digest))
        tmp.flush()
        os.link(tmp.name, destination)  # publish exclusively after the ZIP is complete
    return {"profile": profile, "manifest_sha256": sha256(raw), "source_files": len(records)}


def publish_directory(staged, destination):
    # Python's os.rename silently replaces an existing empty directory on POSIX.
    # Use an exclusive rename so another writer cannot lose its destination.
    libc = ctypes.CDLL(None, use_errno=True)
    old, new = os.fsencode(staged), os.fsencode(destination)
    if sys.platform == "darwin":
        result = libc.renamex_np(old, new, 4)  # RENAME_EXCL
    elif sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        result = libc.renameat2(-100, old, -100, new, 1)  # AT_FDCWD, RENAME_NOREPLACE
    else:
        raise OSError("atomic source import requires Linux renameat2 or macOS renamex_np")
    if result:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination))


def read_member(archive, name, limit):
    info = archive.getinfo(name)
    if (
        info.orig_filename != name
        or not stat.S_ISREG(info.external_attr >> 16)
        or info.file_size > limit
        or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
    ):
        raise ValueError(f"invalid source archive member: {name!r}")
    with archive.open(info) as stream:
        return limited_read(stream, limit, name)


def import_snapshot(profile, archive_path, destination):
    archive_path = Path(archive_path)
    if archive_path.stat().st_size > TREE_LIMIT:
        raise ValueError("source archive exceeds size limit")
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        if MANIFEST not in names or len(names) != len(set(names)):
            raise ValueError("missing source manifest or duplicate archive member")
        raw = read_member(archive, MANIFEST, MANIFEST_LIMIT)
        records = read_manifest(raw, policy_sha256(profile))
        if set(names) != set(records) | {MANIFEST}:
            raise ValueError("archive members differ from the pinned source manifest")
        if sum(info.file_size for info in archive.infolist()) > TREE_LIMIT:
            raise ValueError("source tree exceeds archive limit")
        destination = new_path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            staged = Path(tmp) / "tree"
            staged.mkdir()
            (staged / MANIFEST).write_bytes(raw)
            for name, digest in records.items():
                data = verified_file(read_member(archive, name, FILE_LIMIT), name, digest)
                target = staged / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as stream:
                    stream.write(data)
            publish_directory(staged, destination)
    return {"profile": profile, "manifest_sha256": sha256(raw), "source_files": len(records)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    export = commands.add_parser("export", help="package a SHA256-locked source tree")
    restore = commands.add_parser("import", help="restore a locked source tree to a new directory")
    for cmd in (export, restore):
        cmd.add_argument("--profile", choices=PROFILES, required=True)
        cmd.add_argument("--archive", required=True, type=Path)
    export.add_argument("--source-root", required=True, type=Path)
    export.add_argument("--manifest", type=Path, help=f"default: SOURCE_ROOT/{MANIFEST}")
    restore.add_argument("--destination", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.action == "export":
            result = export_snapshot(args.profile, args.source_root, args.archive, args.manifest)
        else:
            result = import_snapshot(args.profile, args.archive, args.destination)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
