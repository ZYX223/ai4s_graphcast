"""Small tuning matrix for the two backward products of the mesh edge projection."""
from typing import NamedTuple
from plans import descriptors

DX, DW = descriptors(327660, 1536, 512)


class Config(NamedTuple):
    name: str
    bm: int
    bn: int
    bk: int
    group: int
    parts: int
    pre_a: bool
    pre_b: bool
    pack: bool
    pack_a: bool = False


def previous_variants(product):
    result=[]
    if product == DX:
        for bm,bn,bk in ((64,64,32),(64,128,32),(128,64,32),(128,128,32),(128,128,64)):
            for a,b,pack in ((False,True,True),(True,True,True),(False,False,False)):
                name='dx_%d_%d_%d_%d%d%d'%(bm,bn,bk,a,b,pack)
                result.append(Config(name,bm,bn,bk,8,1,a,b,pack))
    elif product == DW:
        for bm,bn,bk in ((64,64,32),(64,128,32),(128,64,32),(128,128,32)):
            for parts in (32,64,128):
                for pre in (True,False):
                    name='dw_%d_%d_%d_s%d_r%d'%(bm,bn,bk,parts,pre)
                    result.append(Config(name,bm,bn,bk,8,parts,pre,pre,False))
    return result


def physical_shapes(product, config):
    a,b=product.inputs
    return [a[::-1] if config.pack_a else a, b[::-1] if config.pack else b]

# In insertion order: frequent mesh MLP, large grid MLP, large edge projection.
CASES = {shape: descriptors(*shape) for shape in (
    (327660, 512, 512), (3114720, 512, 512), (3114720, 1536, 512),
)}


NEW_CASES = {shape: descriptors(*shape) for shape in (
    (1038240, 512, 512), (1618746, 1536, 512),
)}
CASES.update(NEW_CASES)


def cases_to_build():
    for pair in NEW_CASES.values():
        yield from pair


def needs_wide(product, parts):
    m, k, n = product[:3]
    return max(m*k, k*n, parts*m*n) >= 2**31


def measurements():
    for (m, k, n), pair in CASES.items():
        for role, product in zip(('dx', 'dw'), pair):
            yield '{}_{}_{}_{}'.format(role, m, k, n), product


def variants(product):
    if product in (DX, DW):
        return previous_variants(product)
    label = next(label for label, p in measurements() if p == product)
    if product.transpose_b:
        # Include the cost of preparing the weights and compare rounding the
        # activation before GEMM with rounding it as the kernel loads the tile.
        layouts = ((128,128,32,True,True,True), (128,128,32,False,True,True),
                   (64,128,32,True,True,True), (128,128,64,True,True,True))
        return [Config('{}_{}_{}_{}_{}{}{}'.format(label,bm,bn,bk,int(a),int(b),int(pack)),
                       bm,bn,bk,8,1,a,b,pack) for bm,bn,bk,a,b,pack in layouts]
    if product in set(cases_to_build()):
        return weight_gradient_variants(label)
    return [Config('{}_128_128_32_s{}_r{}'.format(label, parts, int(pre)),
                   128,128,32,8,parts,pre,pre,False)
            for parts in (32,64,128) for pre in (False,True)]


def weight_gradient_variants(label):
    # Keep split and precision matched when comparing the two X layouts.
    # Packing includes the full cost of materializing the activation transpose.
    result = []
    for parts in (32, 64, 128):
        for pre in (False, True):
            result.append(Config('{}_128_128_32_s{}_r{}'.format(label,parts,int(pre)),
                                 128,128,32,8,parts,pre,pre,False))
    for bm,bn,bk,group in ((128,128,64,8), (64,128,64,8), (128,64,32,8), (128,128,32,1)):
        for parts in (64,128):
            name = '{}_{}x{}x{}_g{}_s{}_rne'.format(label,bm,bn,bk,group,parts)
            result.append(Config(name,bm,bn,bk,group,parts,True,True,False))
    for parts in (64,128):
        for bk in (32,64):
            name = '{}_128x128x{}_g8_s{}_pack_x'.format(label,bk,parts)
            result.append(Config(name,128,128,bk,8,parts,True,True,False,True))
    return result


def products_for_run(name):
    if name.split('-')[2] in ('p0','p1'):
        from priority_configs import GROUPS
        return GROUPS[name.split('-')[2]]
    groups = {'mesh': (327660,512,512), 'grid': (3114720,512,512),
              'edge': (3114720,1536,512), 'nodes': (1038240,512,512),
              'edges': (1618746,1536,512)}
    return zip(('dx','dw'), CASES[groups[name.split('-')[2]]])
