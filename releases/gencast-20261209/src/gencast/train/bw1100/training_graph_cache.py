"""Reuse immutable graph inputs already proved by the a1 original CPU builders.

Only CPU static geometry initialization changes. This context does not import
JAX, start devices, compile models, or change trainable model arithmetic.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import numpy as np
import official_graph_cache_adapter as cache

META_SHA = '169d1aacaa177bfeab62eb642f18af5c8e286e8c6ec9b271975958553f2c9a66'
NPZ_SHA = '369523652ae823057e08b8e1145aacb4f77e5e153b5b5db3c0ad2b9b3b2bc412'
VERTICES_SHA = '89053073c41a50474da48ace7c3e178e6aa0bdb0e1f0a944562594ad17bfeaa4'
FACES_SHA = 'ffa312dcf3afc3d88fab13513a006e4979c51e9fc47c968a011fa41e3426eeee'
EXPECTED_EDGES = {'grid2mesh': 1618818, 'mesh': 245760, 'mesh2grid': 3114720}
_ACTIVE = False


def _identity(value):
    value = np.ascontiguousarray(value)
    return dict(dtype=str(value.dtype), shape=list(value.shape),
                sha256=hashlib.sha256(value.tobytes()).hexdigest())


def _json(path):
    path = Path(path)
    return json.loads(path.read_text()), cache.sha(path)


def _validate_proofs(previous, gate, expected_source):
    for label, proof in [('a1 original-builder training trace', previous),
                         ('original-builder CPU gate', gate)]:
        if (proof.get('passed') is not True
                or proof.get('model_arrays_matched') != 36
                or proof.get('array_count') != 36
                or proof.get('graph_cache_manifest_sha256') != META_SHA
                or proof.get('graph_cache_npz_sha256') != NPZ_SHA
                or proof.get('source_manifest_sha256') != expected_source
                or proof.get('graph_edges') != EXPECTED_EDGES
                or proof.get('canonical_vertices_sha256') != VERTICES_SHA
                or proof.get('official_builders_used') is not True):
            raise RuntimeError('Invalid or mismatched geometry proof: ' + label)
    if (previous.get('model_leaf_validation_passed') is not True
            or previous.get('coordinate_check_passed') is not True
            or previous.get('applied_count', 0) < 1
            or set(previous.get('builder_calls', {})) != set(EXPECTED_EDGES)
            or any(n < 1 for n in previous['builder_calls'].values())):
        raise RuntimeError('a1 did not validate the complete original geometry')
    if (gate.get('GPU_used') is not False
            or gate.get('actual_versions', {}).get('jax') != '0.6.0'
            or gate.get('actual_versions', {}).get('jaxlib') != '0.6.0'
            or gate.get('faces_sha256') != FACES_SHA):
        raise RuntimeError('CPU geometry gate version/mesh contract differs')
    leaves = gate.get('leaves', [])
    if (len(leaves) != 36 or len({x.get('key') for x in leaves}) != 36
            or not all(x.get('passed') is True and x.get('model') == x.get('golden_model')
                       for x in leaves)):
        raise RuntimeError('CPU gate did not prove 36 unique equal model leaves')


@contextmanager
def install_training_graph_cache(denoiser, typed_graph, icosahedral_mesh, *,
                                 directory='/canonical',
                                 cpu_gate_path='/aligned/audits/fixtures/cpu-vertex-gate.json',
                                 previous_graph_path='/aligned/audits/fixtures/training-graph-identity.json',
                                 expected_source_manifest_sha256):
    """Install byte-verified cached geometry only after original-build proof.

    `previous_graph_path` must be the a1 graph-identity report from the actual
    training trace using the original G2M/Mesh/M2G builders. A fresh failed or
    partial report cannot unlock this path. All patched methods are restored.
    """
    global _ACTIVE
    if _ACTIVE:
        raise RuntimeError('Nested/concurrent training graph-cache binding')
    previous, previous_sha = _json(previous_graph_path)
    gate, gate_sha = _json(cpu_gate_path)
    _validate_proofs(previous, gate, expected_source_manifest_sha256)
    metadata, arrays = cache.read_cache(
        directory, expected_manifest_sha256=META_SHA, expected_npz_sha256=NPZ_SHA)
    if metadata.get('source_manifest_sha256') != expected_source_manifest_sha256:
        raise RuntimeError('Cached geometry source differs from proved training source')
    for leaf in gate['leaves']:
        key = leaf['key']
        if key not in arrays:
            raise RuntimeError('Cached model leaf missing: ' + key)
        value = arrays[key]
        model = value.astype(np.float32) if value.dtype.kind == 'f' else value
        if _identity(model) != leaf['golden_model']:
            raise RuntimeError('Cached model leaf differs from a1/CPU geometry: ' + key)
    spec = metadata['mesh']
    vertices, faces = arrays[spec['vertices']], arrays[spec['faces']]
    if (_identity(vertices)['sha256'] != VERTICES_SHA
            or _identity(faces)['sha256'] != FACES_SHA):
        raise RuntimeError('Cache mesh vertices/faces changed')
    anchored_mesh = icosahedral_mesh.TriangularMesh(vertices=vertices, faces=faces)
    original_permute = denoiser._permute_mesh_to_banded
    _ACTIVE = True
    report = None
    try:
        with cache.install_official_graph_cache(
                denoiser, typed_graph, icosahedral_mesh, directory=directory,
                expected_manifest_sha256=META_SHA, expected_npz_sha256=NPZ_SHA,
                expected_source_manifest_sha256=expected_source_manifest_sha256) as report:
            report.update(
                schema='gencast.training_preproved_graph_cache_load.v1',
                method='preproved_original_graph_cache_no_rebuild',
                training_graph_cache_helper_sha256=cache.sha(__file__),
                original_builder_training_proof_path=str(previous_graph_path),
                original_builder_training_proof_sha256=previous_sha,
                original_builder_CPU_proof_path=str(cpu_gate_path),
                original_builder_CPU_proof_sha256=gate_sha,
                original_builders_used_this_trace=False,
                official_builders_proved_by_a1=True,
                model_arrays_matched=36, model_leaf_validation_passed=True,
                canonical_vertices_sha256=VERTICES_SHA, faces_sha256=FACES_SHA,
                cached_array_count=len(arrays), array_count=36,
                permute_cache_calls=0, same_mesh_object_assignments=0,
                model_math_changed=False, GPU_started_by_helper=False)
            cached_init = denoiser._DenoiserArchitecture._maybe_init

            def permute(*args, **kwargs):
                report['permute_cache_calls'] += 1
                return anchored_mesh

            def maybe_init(self, *args, **kwargs):
                result = cached_init(self, *args, **kwargs)
                # Keep the identical mesh object at construction and lazy init.
                self._mesh = anchored_mesh
                report['same_mesh_object_assignments'] += 1
                return result

            denoiser._permute_mesh_to_banded = permute
            denoiser._DenoiserArchitecture._maybe_init = maybe_init
            try:
                yield report
            finally:
                denoiser._permute_mesh_to_banded = original_permute
                denoiser._DenoiserArchitecture._maybe_init = cached_init
        report['passed'] = (report['passed'] is True
                            and report['permute_cache_calls'] > 0
                            and report['same_mesh_object_assignments'] > 0)
        report['status'] = 'PASSED' if report['passed'] else 'FAILED'
        if not report['passed']:
            raise RuntimeError('Training cache did not serve actual model construction')
    finally:
        denoiser._permute_mesh_to_banded = original_permute
        _ACTIVE = False


__all__ = ['install_training_graph_cache']
