"""Build the H100 CPU prefetch extension using the training interpreter."""

from pathlib import Path

import numpy as np
from setuptools import Extension, setup

root = Path(__file__).resolve().parents[1] / "src"
setup(
    name="graphcast-np16-pool",
    packages=["graphcast_compat"],
    package_dir={"": str(root)},
    ext_modules=[
        Extension(
            "graphcast_compat.np16_pool",
            [str(root / "graphcast_compat/np16_pool.c")],
            include_dirs=[np.get_include()],
            extra_compile_args=["-O2", "-pthread"],
            extra_link_args=["-pthread"],
        )
    ],
)
