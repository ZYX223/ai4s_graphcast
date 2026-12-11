"""Exercise the migrated H3 shape and precision contract without a GPU."""
import unittest

from h3_port.rectangular import BUCKETS, canonical_qk


class RectangularContract(unittest.TestCase):
    def test_exact_shapes(self):
        self.assertEqual(dict(BUCKETS), {4096: 4, 7168: 120, 7680: 192, 8192: 8})

    def test_qk_contract_reshapes_heads(self):
        import numpy as np
        q = np.arange(2 * 3 * 2 * 4, dtype=np.float32).reshape(2, 3, 2, 4)
        k = np.arange(2 * 5 * 2 * 4, dtype=np.float32).reshape(2, 5, 2, 4)
        shapes = []
        def qk(a, b):
            shapes.extend((a.shape, b.shape))
            return a @ b
        actual = canonical_qk(q, k, qk)
        expected = np.einsum("bqhd,bkhd->bhqk", q, k)
        self.assertEqual(shapes, [(4, 3, 4), (4, 4, 5)])
        self.assertTrue(bool(np.array_equal(actual, expected)))
