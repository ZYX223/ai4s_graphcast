"""Physical layout of the matrices for the training FFI. All buffers are row-major."""
from typing import NamedTuple


def ceildiv(x,y):
    return (x+y-1)//y


def split_count(length):
    return min(128,ceildiv(length,2048))


class Product(NamedTuple):
    rows: int
    reduction: int
    cols: int
    transpose_a: bool
    transpose_b: bool
    parts: int

    @property
    def workspace_bytes(self):
        return 4*self.parts*self.rows*self.cols if self.parts>1 else 0

    @property
    def inputs(self):
        m,k,n=self[:3]
        return [(k,m) if self.transpose_a else (m,k),(n,k) if self.transpose_b else (k,n)]

    @property
    def tag(self):
        return '%d_%d_%d_%d_%d_%d'%self


def descriptors(m,k,n):
    return (Product(m,n,k,False,True,1), Product(k,m,n,True,False,split_count(m)))
