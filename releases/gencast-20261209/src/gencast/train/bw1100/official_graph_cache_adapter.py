"""Install one verified BW official static graph as H100 model input geometry.

This adapter changes only the CPU construction of static mesh/grid graph data.
The original network, weights, normalizers, sampler and selected matmuls run
unchanged. All loaded arrays retain the BW producer's original dtype/order.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import numpy as np

SCHEMA = "gencast.official_static_graph_cache.v1"
PROPERTIES = ("_query_radius", "_num_mesh_nodes", "_num_grid_nodes",
              "_grid_lat", "_grid_lon", "_grid_nodes_lat", "_grid_nodes_lon",
              "_mesh_nodes_lat", "_mesh_nodes_lon")
GRAPH_NAMES = ("grid2mesh", "mesh", "mesh2grid")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_cache(directory, *, expected_manifest_sha256, expected_npz_sha256):
    """Read and verify every immutable array before touching model state."""
    directory = Path(directory)
    meta_path = directory / "graph-cache.json"
    array_path = directory / "graph-arrays.npz"
    if sha(meta_path) != expected_manifest_sha256 or sha(array_path) != expected_npz_sha256:
        raise RuntimeError("Official graph cache file SHA differs")
    metadata = json.loads(meta_path.read_text())
    if metadata.get("schema") != SCHEMA:
        raise RuntimeError("Official graph cache schema changed")
    if (metadata.get("npz_filename") != "graph-arrays.npz"
            or metadata.get("npz_sha256") != expected_npz_sha256
            or metadata.get("npz_bytes") != array_path.stat().st_size
            or metadata.get("checkpoint_name") != "GenCast 0p25deg <2019.npz"
            or metadata.get("checkpoint_geometry_config") != {
                "denoiser_architecture_config:mesh_size": 6,
                "denoiser_architecture_config:radius_query_fraction_edge_length": 0.6}):
        raise RuntimeError("Official graph cache input/NPZ contract changed")
    declared = metadata.get("arrays")
    if not isinstance(declared, dict) or not declared:
        raise RuntimeError("Graph cache array manifest missing")
    with np.load(array_path, allow_pickle=False) as archive:
        if set(archive.files) != set(declared):
            raise RuntimeError("Graph cache NPZ has missing/extra arrays")
        arrays = {}
        for key, item in declared.items():
            value = np.ascontiguousarray(archive[key])
            if (str(value.dtype) != item["dtype"] or list(value.shape) != item["shape"]
                    or hashlib.sha256(value.tobytes()).hexdigest() != item["sha256"]):
                raise RuntimeError("Graph cache array bytes changed: " + key)
            arrays[key] = value
    if set(metadata.get("properties", {})) != set(PROPERTIES):
        raise RuntimeError("Graph cache property set changed")
    if set(metadata.get("graphs", {})) != set(GRAPH_NAMES):
        raise RuntimeError("Graph cache graph set changed")
    return metadata, arrays


def _value(key, arrays):
    if key is None:
        return ()
    if not isinstance(key, str) or key not in arrays:
        raise RuntimeError("Graph cache array reference missing")
    return arrays[key]


def _graph(spec, arrays, typed_graph):
    context = spec["context"]
    nodes = {name: typed_graph.NodeSet(
        n_node=_value(item["n_node"], arrays),
        features=_value(item["features"], arrays))
        for name, item in spec["nodes"].items()}
    edges = {}
    for item in spec["edges"]:
        key = typed_graph.EdgeSetKey(item["name"], tuple(item["node_sets"]))
        edges[key] = typed_graph.EdgeSet(
            n_edge=_value(item["n_edge"], arrays),
            indices=typed_graph.EdgesIndices(
                senders=_value(item["senders"], arrays),
                receivers=_value(item["receivers"], arrays)),
            features=_value(item["features"], arrays))
    return typed_graph.TypedGraph(
        context=typed_graph.Context(n_graph=_value(context["n_graph"], arrays),
                                    features=_value(context["features"], arrays)),
        nodes=nodes, edges=edges)


@contextmanager
def install_official_graph_cache(denoiser, typed_graph, icosahedral_mesh,
                                 *, directory, expected_manifest_sha256,
                                 expected_npz_sha256, expected_source_manifest_sha256):
    """Patch only the original lazy static constructor during one model call."""
    metadata, arrays = read_cache(
        directory, expected_manifest_sha256=expected_manifest_sha256,
        expected_npz_sha256=expected_npz_sha256)
    if metadata.get("source_manifest_sha256") != expected_source_manifest_sha256:
        raise RuntimeError("Official graph cache source identity differs")
    mesh_spec = metadata["mesh"]
    mesh = icosahedral_mesh.TriangularMesh(
        vertices=_value(mesh_spec["vertices"], arrays),
        faces=_value(mesh_spec["faces"], arrays))
    graphs = {name: _graph(metadata["graphs"][name], arrays, typed_graph)
              for name in GRAPH_NAMES}
    graph_edges = {name: int(next(iter(graph.edges.values())).n_edge[0])
                   for name, graph in graphs.items()}
    if graph_edges != {"grid2mesh": 1618818, "mesh": 245760, "mesh2grid": 3114720}:
        raise RuntimeError("BW official graph edge counts differ")
    properties = {}
    for name in PROPERTIES:
        value = _value(metadata["properties"][name], arrays)
        scalar_type = metadata["scalar_types"][name]
        if scalar_type == "int":
            value = int(np.asarray(value).item())
        elif scalar_type == "scalar":
            value = np.asarray(value)[()]
        elif scalar_type != "array":
            raise RuntimeError("Unsupported cache property scalar type")
        properties[name] = value
    report = dict(schema="gencast.h100_official_graph_cache_load.v1",
                  status="RUNNING", passed=False,
                  graph_cache_manifest_sha256=expected_manifest_sha256,
                  graph_cache_npz_sha256=expected_npz_sha256,
                  graph_cache_adapter_sha256=sha(__file__),
                  source_manifest_sha256=expected_source_manifest_sha256,
                  array_count=len(arrays), arrays_verified=len(arrays),
                  graph_edges=graph_edges, graph_names=list(GRAPH_NAMES),
                  applied_count=0, coordinate_check_passed=False)
    original = denoiser._DenoiserArchitecture._maybe_init

    def maybe_init(self, sample_inputs):
        if self._initialized:
            return
        lat = np.asarray(sample_inputs.lat.values).astype(np.float32)
        lon = np.asarray(sample_inputs.lon.values).astype(np.float32)
        if (lat.shape != properties["_grid_lat"].shape
                or lon.shape != properties["_grid_lon"].shape
                or lat.tobytes() != properties["_grid_lat"].tobytes()
                or lon.tobytes() != properties["_grid_lon"].tobytes()):
            raise RuntimeError("Actual ERA5 coordinates differ from BW official graph cache")
        for name, coordinate in (("lat", lat), ("lon", lon)):
            identity = metadata["grid_coordinate_arrays"][name]
            if (str(coordinate.dtype) != identity["dtype"]
                    or list(coordinate.shape) != identity["shape"]
                    or hashlib.sha256(np.ascontiguousarray(coordinate).tobytes()).hexdigest() != identity["sha256"]):
                raise RuntimeError("Actual ERA5 coordinate hash differs: " + name)
        self._mesh = mesh
        for name, value in properties.items():
            setattr(self, name, value)
        self._grid2mesh_graph_structure = graphs["grid2mesh"]
        self._mesh_graph_structure = graphs["mesh"]
        self._mesh2grid_graph_structure = graphs["mesh2grid"]
        self._initialized = True
        report["applied_count"] += 1
        report["coordinate_check_passed"] = True

    denoiser._DenoiserArchitecture._maybe_init = maybe_init
    try:
        yield report
    finally:
        denoiser._DenoiserArchitecture._maybe_init = original
        report["passed"] = report["applied_count"] > 0 and report["coordinate_check_passed"] is True
        report["status"] = "PASSED" if report["passed"] else "FAILED"
