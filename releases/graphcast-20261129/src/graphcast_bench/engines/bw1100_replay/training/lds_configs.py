"""RHS shared-memory bank swizzles in the FlagTree dot lowering."""
from typing import NamedTuple
from edge_configs import Config

class Layout(NamedTuple):
    swapped:bool
    interleave:bool
    warps:int
    vec:int
    phase:int
    max_phase:int

def layouts():
    for bm,bn,bk,s,z in ((128,128,32,64,4),(128,128,32,32,4),(128,256,32,32,8),(256,256,32,16,8)):
        for vec,phase,max_phase in ((4,1,4),(4,1,8),(8,1,4),(8,1,8),(4,2,4)):
            name='lds_{}x{}x{}_s{}_w{}_v{}p{}m{}'.format(bm,bn,bk,s,z,vec,phase,max_phase)
            yield Config(name,bm,bn,bk,8,s,True,True,False), Layout(False,False,z,vec,phase,max_phase)
