"""Matched rectangular QK backends. Both receive the same explicitly rounded tensors."""
import ctypes
import hashlib
import json
import os
from pathlib import Path

from h3_port.rectangular import BUCKETS, DEPTH, QUERY

MODE = os.environ['GENCAST_QK_IMPL']
TARGET = {'r8': 'r8_rect_qk_xf32', 'rocblas': 'rocblas_rect_qk_xf32'}[MODE]
BUILD = Path('/qk-build')
SW = 'v_mmac_f32_16x16x8_tf32'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RectangularBackend:
    platform = 'bw'
    round_inputs = True

    def __init__(self, jax, jnp, directory):
        if str(jax.config.jax_default_matmul_precision) != 'highest' or 'ROCBLAS_MATH_MODE' in os.environ:
            raise ValueError('Expected private XF32 and global highest')
        self.jax, self.jnp = jax, jnp
        self.artifacts = {}
        if MODE == 'rocblas':
            # The rollout has just registered its verified vendor library with RTLD_GLOBAL.
            path = Path(__file__).with_name('libqk_control_counter.so')
            self.library = ctypes.CDLL(str(path))
            handler = self.library.GencastRocblasQk
            self.counter = self.library.GencastRocblasQkCount
        else:
            build = json.loads((BUILD/'build.json').read_text())
            proof = json.loads((BUILD/'run-card10-Mry2vDlP/binary-isa-check.json').read_text())
            for cols, batch in BUCKETS.items():
                key = str(cols)
                receipt = build['buckets'][key]
                hsaco = BUILD / ('n' + key) / 'r8.hsaco'
                sha = digest(hsaco)
                if (receipt['matrix_isa'] != [SW] or receipt['shape'] != [batch, QUERY, cols, DEPTH]
                    or sha != proof[key]['hsaco_sha256'] or sha != receipt['hsaco_sha256']
                    or receipt['xf32_instructions'] != proof[key]['xf32_instructions_matched_in_elf_text']):
                    raise ValueError(f'Incompatible R8 binary for {cols}')
                for name, val in {'HSACO': hsaco, 'KERNEL': receipt['symbol'], 'SHARED_BYTES': receipt['shared'],
                                  'SCRATCH_ARG_COUNT': receipt['scratch']['scratch_arguments']}.items():
                    os.environ[f'GENCAST_RECT_QK_{cols}_{name}'] = str(val)
                self.artifacts[key] = sha
            path = BUILD/'r8_ffi.so'
            self.library = ctypes.CDLL(str(path))
            handler = self.library.GencastRectangularQkMatmul
            self.counter = self.library.GencastRectangularQkLaunchCount
        self.library_sha256 = digest(path)
        self.counter.restype = ctypes.c_uint64
        self.counter.argtypes = []
        jax.ffi.register_ffi_target(TARGET, jax.ffi.pycapsule(handler), platform='ROCM', api_version=1)

    def launch_count(self):
        return int(self.counter())

    def batched_matmul(self, lhs, rhs, *, round_inputs=True):
        b, m, k = lhs.shape
        n = rhs.shape[-1]
        if (not round_inputs or (b, m, k) != (BUCKETS.get(n), QUERY, DEPTH)
            or rhs.shape != (b, k, n) or lhs.dtype != self.jnp.float32 or rhs.dtype != self.jnp.float32):
            raise ValueError('Unqualified QK contraction')
        q, kt = (self.jax.lax.reduce_precision(x, 8, 10) for x in (lhs, rhs))
        output = self.jax.ShapeDtypeStruct((b, m, n), self.jnp.float32)
        return self.jax.ffi.ffi_call(TARGET, output)(q, kt)

    def metadata(self):
        return dict(platform=self.platform, algorithm=MODE + '_xf32', ffi_target=TARGET,
                    Bilateral_RNE=True, FP32_accumulation=True, hsaco_by_key_slots=self.artifacts,
                    library_sha256=self.library_sha256)
