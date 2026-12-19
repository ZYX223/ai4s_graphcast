"""Hardware shared by both launchers. Importing this package requires no ML runtime."""

from contextlib import nullcontext

from . import ascend910c, ptg810e, s5000
from .common import PLATFORMS as PLATFORMS

TRAINING_DEFAULTS = {"ascend910c": ascend910c.training_defaults, "thead": ptg810e.training_defaults}
TRAINING_SETUP = {"mthreads": s5000.prepare_training}


def inference_device(platform, device, mask, requested, env):
    if platform == "thead":
        return ptg810e.inference_device(device, requested, env)
    return device, mask, {}


def inference_scope(plan, env):
    if plan.get("device_selection"):
        return ptg810e.inference_scope(plan, env)
    return nullcontext()
