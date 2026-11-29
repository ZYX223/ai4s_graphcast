"""Change only the LDS layout used to feed the second operand of the XF32 dot."""
import re


def specialize(obj, folder, plan, config):
    import triton
    from build_kernels import flags_for,TARGET
    from jax_plugins.xla_rocm60.native_matrix_precision import native_tf32_lowering
    ir=obj.asm['ttgir']
    layouts=set(re.findall(r'ttg.local_load .*?memdesc<[^>]*?, (#shared\d*), #[^>]+> -> .*?opIdx = 1',ir))
    if len(layouts)!=1:
        raise ValueError('Could not isolate the dot RHS shared load')
    name=layouts.pop()
    assert not re.search(r'ttg.local_load .*?memdesc<[^>]*?, '+name+r', #[^>]+> -> .*?opIdx = 0',ir)
    pat=r'(?m)^'+name+r' = #ttg.swizzled_shared<.*>$'
    changed,n=re.subn(pat,name+f' = #ttg.swizzled_shared<{{vec = {config.vec}, perPhase = {config.phase}, maxPhase = {config.max_phase}, order = [1, 0]}}>',ir)
    assert n==1 and ir!=changed
    path=folder/'dot-rhs.ttgir'
    path.write_text(changed)
    with native_tf32_lowering(True,TARGET):
        return triton.compile(str(path),target=TARGET,options=flags_for(plan))
