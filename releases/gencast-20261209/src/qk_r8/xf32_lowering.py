"""Compile only a pre-rounded GenCast QK contraction through the gfx938 XF32 matrix ABI."""
import hashlib
import re

import triton
from triton._C.libtriton import ir
from triton.compiler.compiler import make_backend
from jax_plugins.xla_rocm60 import native_matrix_precision as native


def compile_prerounded_qk(ast, target, options, directory):
    backend = make_backend(target)
    parsed = backend.parse_options(dict(options))
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)
    module = ast.make_ir(target, parsed, backend.get_codegen_implementation(parsed),
                         backend.get_module_map(), context)
    module = backend.make_ttir(module, {}, parsed)
    if not module.verify():
        raise ValueError("Invalid R8 QK module")

    # Only the contraction may use the precision adapter. JAX supplies FP32
    # buffers with both operands already rounded to a 10-bit fraction.
    operations = []
    module.walk(lambda op: operations.append(op.get_name()))
    source = module.str_nodebug()
    dot_lines = [line for line in source.splitlines() if 'tt.dot ' in line]
    if (operations.count('tt.dot') != 1 or len(dot_lines) != 1 or
            'inputPrecision = tf32' not in dot_lines[0] or
            dot_lines[0].count('xf32>') != 3 or
            any(op in ('tt.reduce', 'tt.scan') for op in operations)):
        raise ValueError(f'Unqualified R8 contraction: {dot_lines}')
    (directory / 'qk-tf32.ttir').write_text(source)

    # R8's gfx938 backend selects a matrix layout via IEEE. The scoped
    # adapter replaces its matrix intrinsic before the DTK backend emits ISA.
    layout, count = re.subn(r'(tt\.dot[^\n]*inputPrecision\s*=\s*)tf32\b',
                            r'\g<1>ieee', source)
    if count != 1:
        raise ValueError('Expected exactly one explicit TF32 dot')
    layout = layout.replace('module {', 'module attributes {gencast.prerounded_xf32 = "gfx938"} {', 1)
    layout_path = directory / 'qk-prerounded.ttir'
    layout_path.write_text(layout)
    with native.native_tf32_lowering(True, target):
        built = triton.compile(str(layout_path), target=target, options=dict(options))
    llvm = built.asm['llir']
    if ('@llvm.hcu.mmac.f32.16x16x8.tf32(' not in llvm or
            '@llvm.hcu.mmac.16x16x8.f32(' in llvm):
        raise ValueError('XF32 lowering did not replace each matrix operation')
    return built
