"""Restore the H3-proved geometry with GenCast's existing static-graph reader."""
import hashlib
import json
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from gencast.train.bw1100 import official_graph_cache_adapter as cache

META_SHA = "169d1aacaa177bfeab62eb642f18af5c8e286e8c6ec9b271975958553f2c9a66"
NPZ_SHA = "369523652ae823057e08b8e1145aacb4f77e5e153b5b5db3c0ad2b9b3b2bc412"
CPU_GATE_SHA = "f3687c2c6808e98d02bfb6074568755c0a3bb9a70327db36690e1733fcba587c"


def model_fields(model, meta):
    arrays = {meta["mesh"]["vertices"]: model._mesh.vertices,
              meta["mesh"]["faces"]: model._mesh.faces}
    arrays.update({key: getattr(model, field) for field, key in meta["properties"].items()})
    for name, spec in meta["graphs"].items():
        graph = getattr(model, "_" + name + "_graph_structure")
        arrays[spec["context"]["n_graph"]] = graph.context.n_graph
        for node_name, keys in spec["nodes"].items():
            node = graph.nodes[node_name]
            arrays[keys["n_node"]] = node.n_node
            arrays[keys["features"]] = node.features
        for keys in spec["edges"]:
            edge = graph.edge_by_name(keys["name"])
            arrays.update({keys["n_edge"]: edge.n_edge, keys["senders"]: edge.indices.senders,
                           keys["receivers"]: edge.indices.receivers, keys["features"]: edge.features})
    return arrays


def verify_fields(model, meta, gate):
    actual = model_fields(model, meta)
    expected = {leaf["key"]: leaf["golden_model"] for leaf in gate["leaves"]}
    if len(expected) != 36 or actual.keys() != expected.keys():
        raise ValueError("Geometry differs from the 36-field H3 CPU contract")
    for key, value in actual.items():
        array = np.asarray(value)
        if array.dtype.kind == "f":
            array = array.astype(np.float32, copy=False)
        array = np.ascontiguousarray(array)
        identity = dict(shape=list(array.shape), dtype=str(array.dtype),
                        sha256=hashlib.sha256(array).hexdigest())
        if identity != expected[key]:
            raise ValueError("Restored H3 model field differs: " + key)
    return len(actual)


@contextmanager
def install(denoiser, mesh, *, directory, cpu_gate_path, expected_source_manifest_sha256):
    from graphcast import typed_graph

    directory = Path(directory)
    if cache.sha(cpu_gate_path) != CPU_GATE_SHA:
        raise ValueError("Unexpected BW1100 CPU geometry evidence")
    gate = json.loads(Path(cpu_gate_path).read_text())
    if (gate.get("passed") is not True or gate.get("official_builders_used") is not True
            or gate.get("model_arrays_matched") != 36 or gate.get("graph_cache_manifest_sha256") != META_SHA
            or gate.get("graph_cache_npz_sha256") != NPZ_SHA):
        raise ValueError("Original H3 builder evidence does not match this cache")
    started = perf_counter()
    with cache.install_official_graph_cache(
        denoiser, typed_graph, mesh, directory=directory, expected_manifest_sha256=META_SHA,
        expected_npz_sha256=NPZ_SHA, expected_source_manifest_sha256=expected_source_manifest_sha256,
    ) as report:
        meta = json.loads((directory / "graph-cache.json").read_text())
        report.update(method="h3_verified_restore", model_arrays_matched=0,
                      official_builders_used=False, anchor_cpu_gate_sha256=CPU_GATE_SHA,
                      reader_sha256=cache.sha(cache.__file__), graph_cache_adapter_sha256=cache.sha(__file__),
                      cache_open_verify_seconds=perf_counter() - started, restore_verify_seconds=0.0,
                      builder_calls={name: 0 for name in meta["graphs"]})
        architecture = denoiser._DenoiserArchitecture
        restore = architecture._maybe_init
        constructor = architecture.__init__

        @wraps(constructor)
        def configure(model, denoiser_architecture_config, *args, **kwargs):
            cfg = denoiser_architecture_config
            if (cfg.mesh_size != 6 or cfg.radius_query_fraction_edge_length != 0.6
                    or cfg.sparse_transformer_config.attention_k_hop != 32):
                raise ValueError("Checkpoint mesh configuration differs from the cached H3 graph")
            constructor(model, cfg, *args, **kwargs)

        @wraps(restore)
        def checked_restore(model, inputs):
            initialized = model._initialized
            before = perf_counter()
            restore(model, inputs)
            if not initialized:
                report["model_arrays_matched"] = verify_fields(model, meta, gate)
                report["restore_verify_seconds"] += perf_counter() - before

        def unexpected_builder(name):
            def fail(*args, **kwargs):
                report["builder_calls"][name] += 1
                raise RuntimeError("A geometry builder ran on the cached path: " + name)
            return fail

        with ExitStack() as changes:
            changes.enter_context(patch.object(architecture, "__init__", configure))
            changes.enter_context(patch.object(architecture, "_maybe_init", checked_restore))
            for name in meta["graphs"]:
                changes.enter_context(patch.object(architecture, "_init_" + name + "_graph",
                                                   unexpected_builder(name)))
            yield report
