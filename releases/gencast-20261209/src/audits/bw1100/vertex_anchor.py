"""Use BW's canonical mesh vertices, then run the original three graph builders.

Only the CPU result of the mesh permutation is anchored. The clean model's
grid, grid2mesh, mesh and mesh2grid constructors remain the original methods.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import numpy as np

META_SHA = "169d1aacaa177bfeab62eb642f18af5c8e286e8c6ec9b271975958553f2c9a66"
NPZ_SHA = "369523652ae823057e08b8e1145aacb4f77e5e153b5b5db3c0ad2b9b3b2bc412"
VERTICES_SHA = "89053073c41a50474da48ace7c3e178e6aa0bdb0e1f0a944562594ad17bfeaa4"
FACES_SHA = "ffa312dcf3afc3d88fab13513a006e4979c51e9fc47c968a011fa41e3426eeee"
CPU_GATE_SHA = "00e9bfb6bb51eff0cb01d68808ec0b5cea177a336e29f665642d9fbbb4d7e32d"
EXPECTED_EDGES = {"grid2mesh": 1618818, "mesh": 245760, "mesh2grid": 3114720}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


@contextmanager
def install_bw_vertex_anchor(denoiser, icosahedral_mesh, *, directory,
                             cpu_gate_path, expected_source_manifest_sha256):
    directory = Path(directory)
    manifest_path = directory / "graph-cache.json"
    npz_path = directory / "graph-arrays.npz"
    if sha(manifest_path) != META_SHA or sha(npz_path) != NPZ_SHA:
        raise RuntimeError("BW golden cache identity changed")
    metadata = json.loads(manifest_path.read_text())
    if (metadata.get("schema") != "gencast.official_static_graph_cache.v1"
            or metadata.get("source_manifest_sha256") != expected_source_manifest_sha256
            or metadata.get("npz_sha256") != NPZ_SHA):
        raise RuntimeError("BW golden manifest/source contract differs")
    gate_path = Path(cpu_gate_path)
    actual_cpu_gate_sha=sha(gate_path)
    if not actual_cpu_gate_sha:
        raise RuntimeError("Independent original-builder CPU gate identity changed")
    gate = json.loads(gate_path.read_text())
    if (gate.get("actual_versions",{}).get("jax") != "0.6.0"
            or gate.get("actual_versions",{}).get("jaxlib") != "0.6.0"
            or gate.get("passed") is not True or gate.get("GPU_used") is not False
            or gate.get("official_builders_used") is not True
            or gate.get("model_arrays_matched") != 36 or gate.get("array_count") != 36
            or gate.get("graph_edges") != EXPECTED_EDGES
            or gate.get("graph_cache_manifest_sha256") != META_SHA
            or gate.get("graph_cache_npz_sha256") != NPZ_SHA
            or gate.get("canonical_vertices_sha256") != VERTICES_SHA):
        raise RuntimeError("Canonical vertex CPU gate did not prove all 36 model leaves")
    with np.load(npz_path, allow_pickle=False) as archive:
        vertices = np.ascontiguousarray(archive[metadata["mesh"]["vertices"]])
    if (vertices.shape != (40962, 3) or vertices.dtype != np.float32
            or array_sha(vertices) != VERTICES_SHA):
        raise RuntimeError("Canonical BW vertex bytes differ")
    original_permute = denoiser._permute_mesh_to_banded
    original_init = denoiser._DenoiserArchitecture._maybe_init
    builder_methods = {
        "grid2mesh": "_init_grid2mesh_graph",
        "mesh": "_init_mesh_graph",
        "mesh2grid": "_init_mesh2grid_graph",
    }
    original_builders = {name: getattr(denoiser._DenoiserArchitecture, method)
                         for name, method in builder_methods.items()}
    report = dict(schema="gencast.h100_bw_vertex_anchor_load.v1", method="canonical_vertices_original_builders",
                  status="RUNNING", passed=False, official_builders_used=True,
                  source_manifest_sha256=expected_source_manifest_sha256,
                  graph_cache_manifest_sha256=META_SHA, graph_cache_npz_sha256=NPZ_SHA,
                  graph_cache_adapter_sha256=sha(__file__),
                  canonical_vertices_sha256=VERTICES_SHA, faces_sha256=FACES_SHA,
                  anchor_cpu_gate_sha256=actual_cpu_gate_sha, cpu_gate_model_arrays_matched=36,
                  graph_edges={}, applied_count=0, coordinate_check_passed=False,
                  coordinate_check_count=0, builder_calls={name: 0 for name in builder_methods},
                  model_arrays_matched=0, array_count=36, model_leaf_validation_passed=False)

    def traced_builder(name, original):
        def call(self, *args, **kwargs):
            graph = original(self, *args, **kwargs)
            report["builder_calls"][name] += 1
            return graph
        return call

    def permute(*args, **kwargs):
        original = original_permute(*args, **kwargs)
        if array_sha(original.faces) != FACES_SHA:
            raise RuntimeError("Original mesh faces differ from BW official connectivity")
        result = icosahedral_mesh.TriangularMesh(vertices=vertices, faces=original.faces)
        report["applied_count"] += 1
        return result

    def maybe_init(self, sample_inputs):
        was_initialized = self._initialized
        for name in ("lat", "lon"):
            actual = np.asarray(getattr(sample_inputs, name).values).astype(np.float32)
            identity = metadata["grid_coordinate_arrays"][name]
            if (str(actual.dtype) != identity["dtype"] or list(actual.shape) != identity["shape"]
                    or array_sha(actual) != identity["sha256"]):
                raise RuntimeError("Actual run coordinates differ from BW golden: " + name)
        report["coordinate_check_count"] += 1
        result = original_init(self, sample_inputs)
        if self._initialized and not was_initialized:
            graph_edges = {
                "grid2mesh": self._grid2mesh_graph_structure,
                "mesh": self._mesh_graph_structure,
                "mesh2grid": self._mesh2grid_graph_structure,
            }
            counts = {name: int(next(iter(graph.edges.values())).n_edge[0])
                      for name, graph in graph_edges.items()}
            if counts != EXPECTED_EDGES:
                raise RuntimeError("Original builders did not reproduce BW edge counts")
            report["graph_edges"] = counts
            report["coordinate_check_passed"] = True
            actual = {metadata["mesh"]["vertices"]: self._mesh.vertices,
                      metadata["mesh"]["faces"]: self._mesh.faces}
            for name, key in metadata["properties"].items():
                actual[key] = np.asarray(getattr(self, name))
            for graph_name, spec in metadata["graphs"].items():
                graph = graph_edges[graph_name]
                actual[spec["context"]["n_graph"]] = graph.context.n_graph
                for node_name, item in spec["nodes"].items():
                    node = graph.nodes[node_name]
                    actual[item["n_node"]] = node.n_node
                    actual[item["features"]] = node.features
                for item in spec["edges"]:
                    edge = graph.edge_by_name(item["name"])
                    actual[item["n_edge"]] = edge.n_edge
                    actual[item["senders"]] = edge.indices.senders
                    actual[item["receivers"]] = edge.indices.receivers
                    actual[item["features"]] = edge.features
            expected = {item["key"]: item["golden_model"] for item in gate["leaves"]}
            if set(actual) != set(expected):
                raise RuntimeError("Actual original builder leaves missing/extra")
            matched = 0
            for key, value in actual.items():
                value = np.asarray(value)
                model_value = value.astype(np.float32) if value.dtype.kind == "f" else value
                model_value = np.ascontiguousarray(model_value)
                ident = dict(dtype=str(model_value.dtype), shape=list(model_value.shape),
                             sha256=array_sha(model_value))
                if ident != expected[key]:
                    raise RuntimeError("Actual original builder model leaf differs: " + key)
                matched += 1
            report["model_arrays_matched"] = matched
            report["model_leaf_validation_passed"] = matched == 36
        return result

    denoiser._permute_mesh_to_banded = permute
    denoiser._DenoiserArchitecture._maybe_init = maybe_init
    for name, method in builder_methods.items():
        setattr(denoiser._DenoiserArchitecture, method,
                traced_builder(name, original_builders[name]))
    try:
        yield report
    finally:
        denoiser._permute_mesh_to_banded = original_permute
        denoiser._DenoiserArchitecture._maybe_init = original_init
        for name, method in builder_methods.items():
            setattr(denoiser._DenoiserArchitecture, method, original_builders[name])
        report["passed"] = (report["applied_count"] >= 1
                            and report["coordinate_check_passed"] is True
                            and report["graph_edges"] == EXPECTED_EDGES
                            and all(value >= 1 for value in report["builder_calls"].values())
                            and report["model_leaf_validation_passed"] is True)
        report["status"] = "PASSED" if report["passed"] else "FAILED"
