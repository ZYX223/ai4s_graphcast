"""Reuse one frozen, closed-parameter GenCast executable across fresh rollouts.

This adapter does not change graph arithmetic. It intercepts the original
helper's returned .lower().compile() interface, validates inputs, and returns
the first executable for the second independent call to inference.main().
"""
from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
import time


EXPECTED_SOURCE_SHA256 = "4b5a52a205daedb1baa8b90434f13031f7659eed9abf6b1655fc5f199fe9f7dc"
EXPECTED_HELPER_PARAMETERS = (
    "jax_module", "apply_fn", "params", "state", "mode"
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_tree_digest(jax_module, tree):
    # Imported lazily: the cache's shape validation can be CPU tested with fake
    # objects and it never imports JAX or initializes a GPU itself.
    import numpy as np

    leaves, treedef = jax_module.tree_util.tree_flatten(tree)
    digest = hashlib.sha256(str(treedef).encode())
    for leaf in leaves:
        value = np.asarray(leaf)
        if value.dtype.hasobject:
            raise RuntimeError("Object-valued frozen parameters are unsupported")
        digest.update(repr((value.shape, value.dtype.str)).encode())
        digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def abstract_signature(jax_module, args, kwargs):
    leaves, treedef = jax_module.tree_util.tree_flatten((args, kwargs))
    abstract = []
    for leaf in leaves:
        if not hasattr(leaf, "shape") or not hasattr(leaf, "dtype"):
            raise RuntimeError(f"Unsupported dynamic leaf: {type(leaf).__name__}")
        abstract.append((tuple(leaf.shape), str(leaf.dtype),
                         bool(getattr(leaf, "weak_type", False))))
    return str(treedef), tuple(abstract)


class ReusableForwardAdapter:
    def __init__(self, original_helper, *, audit=None, on_first_compile=None):
        self.original_helper = original_helper
        self.audit = audit if audit is not None else {}
        self.audit.update(actual_lower_count=0, actual_compile_count=0,
                          executable_reuse_count=0, binding_calls=0)
        self.jax_module = None
        self.jitted = None
        self.compiled = None
        self.signature = None
        self.binding_digest = None
        self.on_first_compile = on_first_compile

    def bind(self, *, jax_module, apply_fn, params, state, mode):
        if mode != "closed":
            raise RuntimeError("Only the frozen H100 closed-parameter ABI is supported")
        identity = array_tree_digest(jax_module, (params, state))
        self.audit["binding_calls"] += 1
        if self.binding_digest is None:
            self.binding_digest = identity
            self.audit["frozen_parameter_state_sha256"] = identity
            self.jax_module = jax_module
            self.jitted, bound = self.original_helper(
                jax_module=jax_module, apply_fn=apply_fn, params=params,
                state=state, mode=mode)
            if bound:
                raise RuntimeError("Closed-parameter helper returned runtime parameters")
        elif identity != self.binding_digest:
            raise RuntimeError("Frozen checkpoint/state content changed; refusing reuse")
        return self, ()

    def lower(self, *args, **kwargs):
        signature = abstract_signature(self.jax_module, args, kwargs)
        if self.signature is None:
            self.signature = signature
        elif signature != self.signature:
            raise RuntimeError("Pytree, metadata, shape, dtype or weak-type changed")
        if self.compiled is None:
            self.audit["actual_lower_count"] += 1
            started = time.perf_counter()
            lowered = self.jitted.lower(*args, **kwargs)
            self.audit["actual_lower_seconds"] = time.perf_counter() - started
            return _CompileHandle(self, lowered)
        return _CompileHandle(self, None)


class _CompileHandle:
    def __init__(self, adapter, lowered):
        self.adapter, self.lowered = adapter, lowered

    def compile(self):
        adapter = self.adapter
        if adapter.compiled is None:
            if self.lowered is None:
                raise RuntimeError("No initial lowering available")
            adapter.audit["actual_compile_count"] += 1
            started = time.perf_counter()
            adapter.compiled = self.lowered.compile()
            adapter.audit["actual_compile_seconds"] = time.perf_counter() - started
            if adapter.on_first_compile is not None:
                adapter.on_first_compile(adapter.compiled)
        else:
            adapter.audit["executable_reuse_count"] += 1
        return adapter.compiled


def install_on_frozen_inference(inference, *, audit=None, on_first_compile=None):
    source = Path(inspect.getsourcefile(inference)).resolve()
    if sha256_file(source) != EXPECTED_SOURCE_SHA256:
        raise RuntimeError(f"Unreviewed inference source: {source}")
    helper = inference._prepare_forward_parameter_binding
    if tuple(inspect.signature(helper).parameters) != EXPECTED_HELPER_PARAMETERS:
        raise RuntimeError("Unsupported forward helper ABI")
    adapter = ReusableForwardAdapter(helper, audit=audit, on_first_compile=on_first_compile)
    inference._prepare_forward_parameter_binding = adapter.bind
    return adapter
