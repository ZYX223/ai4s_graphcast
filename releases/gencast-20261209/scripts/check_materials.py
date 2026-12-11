"""Check immutable delivery files and the matching inputs before starting a container."""
import hashlib
import json
from pathlib import Path

from gencast_pipeline import delivery as d
from gencast_pipeline.platforms.bw1100.official200_runner import verify_official_sources


def digest(path, kind="sha256"):
    value = hashlib.new(kind)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def verify():
    release = json.loads((d.RELEASE / "release.json").read_text())
    for base, group in ((d.RELEASE, "source"), (d.DELIVERY, "material_indexes"),
                        (d.KERNELS, "kernel_materials"),
                        (d.REFERENCE, "reference_indexes"),
                        (d.OVERLAY.parent, "environment_overlay"),
                        (d.ENVIRONMENT, "shared_environment_indexes")):
        for name, expected in release[group].items():
            if digest(base / name) != expected:
                raise ValueError(f"SHA256 mismatch: {base / name}")
    wheel_contract = json.loads((d.SOURCE / "configs/runtime/bw1100-jax1109.json").read_text())
    site = d.ENVIRONMENT / "conda-env/lib/python3.10/site-packages"
    for package, details in wheel_contract["identity"]["packages"].items():
        metadata = site / f"{package.replace('-', '_')}-{details['version']}.dist-info/direct_url.json"
        expected = details["direct_url"]["archive_info"]["hashes"]["sha256"]
        if json.loads(metadata.read_text())["archive_info"]["hashes"]["sha256"] != expected:
            raise ValueError(f"Wheel identity mismatch: {package}")
    verify_official_sources("on")
    verify_official_sources("off")
    for workload in ("short3", "full30"):
        tag = d.REFERENCE_PATHS[workload]
        index = json.loads((d.REFERENCE / (tag + ".sha256.json")).read_text())
        for name, expected in index.items():
            if digest(d.REFERENCE / tag / name) != expected:
                raise ValueError(f"H100 reference mismatch: {tag}/{name}")
    errors = []
    files = json.loads((d.SOURCE / "gencast/model/configs/gencast/jax_official_v02_assets.json").read_text())
    for key in files["cases"]["1"]:
        record = files["objects"][key]
        relative = Path(record["relative_path"])
        if key == "era5_checkpoint":
            path = d.WEIGHTS
        elif relative.parts[0] == "stats":
            path = d.MODEL / relative
        else:
            path = d.CASE / relative
        if not path.is_file() or path.stat().st_size != record["size_bytes"] or digest(path) != release["official_assets"][record["relative_path"]]:
            errors.append(str(path))
    for name, expected in d.CONFIG["canonical_sha256"].items():
        path = d.MATERIAL_MOUNTS["canonical"][0] / name
        if not path.is_file() or digest(path) != expected:
            errors.append(str(path))
    if errors:
        raise ValueError("Missing or mismatched materials:\n" + "\n".join(errors))
