"""Worker-local routing for the two measured BW1101 AddmmBackward0 weight gradients."""

from contextlib import ExitStack
from unittest.mock import patch

import torch

LENGTHS = (327660, 131072)


def matches(a, b):
    if a.ndim != 2 or a.shape[0] != 512 or a.shape[1] not in LENGTHS:
        return False
    k = a.shape[1]
    if (
        b.shape != (k, 1536)
        or a.stride() != (1, 512)
        or b.stride() != (1536, 1)
        or a.device != b.device
        or a.device.type != "cuda"
        or a.dtype != torch.float32
        or b.dtype != torch.float32
        or a.storage_offset()
        or b.storage_offset()
        or a.is_neg()
        or b.is_neg()
        or a.is_conj()
        or b.is_conj()
        or torch.is_grad_enabled()
    ):
        return False
    node = torch._C._current_autograd_node()
    return node is not None and node.name() == "AddmmBackward0"


class NativeDW:
    def __init__(self, mm):
        self.mm = mm
        self.counts = dict.fromkeys(LENGTHS, 0)
        self.stack = ExitStack()

    def install(self):
        # Capture the native boxed kernel before model-use registration replaces aten::mm.
        table = torch._C._dispatch_dump_table("aten::mm").splitlines()
        (self.registration,) = [line for line in table if line.startswith("CUDA:")]
        if "RegisterCUDA_" not in self.registration or "[kernel]" not in self.registration:
            raise RuntimeError(f"Native CUDA/HIP registration required: {self.registration}")
        native = torch.library.get_kernel(torch.ops.aten.mm.default, "CUDA")
        keys = torch._C.DispatchKeySet(torch._C.DispatchKey.CUDA)
        old_eligible, old_parent = self.mm._preround_eligible, self.mm._preround_parent_mm

        def eligible(a, b, precision, *args, **kwargs):
            if precision == "tf32" and matches(a, b):
                return False
            return old_eligible(a, b, precision, *args, **kwargs)

        def parent(a, b):
            if matches(a, b) and self.mm.float32_dot_precision(a.dtype, b.dtype, "cuda") == "tf32":
                value = native.call_boxed(keys, a, b)
                self.counts[int(a.shape[1])] += 1
                return value
            return old_parent(a, b)

        self.stack.enter_context(patch.object(self.mm, "_preround_eligible", eligible))
        self.stack.enter_context(patch.object(self.mm, "_preround_parent_mm", parent))
        return self

    def close(self):
        self.stack.close()
        return {
            "native_registration": self.registration,
            "native_calls_by_K": self.counts,
            "autograd_node": "AddmmBackward0",
            "higher_order": False,
            "restored": True,
        }
