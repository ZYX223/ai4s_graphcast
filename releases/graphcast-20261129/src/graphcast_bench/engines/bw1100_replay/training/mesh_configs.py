"""All available dW kernels and their input precision contract in the finalist replay."""
from pipeline_configs import layouts as prefetched
from lds_configs import layouts as swizzled

def layouts():
    yield from swizzled()
    yield from prefetched()
