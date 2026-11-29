"""One-tile lookahead, tested with lower register pressure and common tile sizes."""
from typing import NamedTuple
from edge_configs import Config

class Layout(NamedTuple):
    swapped: bool
    interleave: bool
    warps: int

def layouts():
    for bm,bn,bk,warps in ((128,128,32,4),(128,128,32,8),(128,64,32,4),(64,128,32,4),(128,256,32,8)):
        for parts in (32,64):
            for interleave in (True,False):
                name='pipe_{}x{}x{}_s{}_i{}_w{}'.format(bm,bn,bk,parts,int(interleave),warps)
                yield Config(name,bm,bn,bk,8,parts,True,True,False),Layout(False,interleave,warps)
