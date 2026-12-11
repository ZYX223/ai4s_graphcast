"""Host paths for the BW1100 release. All material locations follow the release when moved."""
import json
import os
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
RELEASE = SOURCE.parent
DELIVERY = RELEASE.parents[1]
CONFIG = json.loads((RELEASE / "configs/bw1100.json").read_text())
MODEL = DELIVERY / CONFIG["model"]
CASE = DELIVERY / CONFIG["case"]
WEIGHTS = MODEL / "weights.npz"

KERNELS = DELIVERY / CONFIG["kernel_materials"]
REFERENCE = DELIVERY / CONFIG["reference"]
REFERENCE_PATHS = {"short3": "inference/short3", "full30": "inference/full30",
                   "official200": "training/official200"}
ENVIRONMENT = DELIVERY / CONFIG["environment"]
OVERLAY = DELIVERY / CONFIG["overlay"]
OUTPUT = Path(os.environ.get("GENCAST_WORK", DELIVERY / CONFIG["output"])).resolve()
LOCKS = Path(CONFIG["physical_card_lock_directory"])
ENV_META = json.loads((ENVIRONMENT / "artifact-metadata.json").read_text())
IMAGE = CONFIG["image"]
if ENV_META["image"] != IMAGE:
    raise ValueError("BW1100 runtime image differs from release config")
PREFIX = str(Path(ENV_META["python"]).parents[1])

# The frozen model and H100 reference use the official checkpoint basename.
_asset_index = json.loads((SOURCE / "gencast/model/configs/gencast/jax_official_v02_assets.json").read_text())
_checkpoint_name = _asset_index["objects"]["era5_checkpoint"]["relative_path"]
MATERIAL_MOUNTS = {
    "weights": (WEIGHTS, "/assets/" + _checkpoint_name),
    "stats": (MODEL / "stats", "/assets/stats"),
    "dataset": (CASE / "dataset", "/assets/dataset"),
    "canonical": (CASE / "static-graphs/shared", "/canonical"),
}


def material_mount(role):
    host, container = MATERIAL_MOUNTS[role]
    return f"type=bind,src={host},dst={container},readonly"
