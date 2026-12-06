import unittest
from coverage_extension import eligible, select_route
class Tensor:
 def __init__(self,dtype="torch.float32",device="cuda:0",n=17,contiguous=True,requires_grad=False):
  self.dtype=dtype;self.device=device;self.n=n;self.c=contiguous;self.requires_grad=requires_grad;self.layout="torch.strided";self.ndim=1
 def numel(self):return self.n
 def is_contiguous(self):return self.c
class Contract(unittest.TestCase):
 def test_fp32_region(self):self.assertTrue(eligible(Tensor(),False))
 def test_no_grad_only(self):self.assertFalse(eligible(Tensor(),True))
 def test_reject_requires_grad(self):self.assertFalse(eligible(Tensor(requires_grad=True),False))
 def test_dtype_fallback(self):
  for d in ["torch.float16","torch.bfloat16","torch.float64","torch.int64","torch.complex64"]:self.assertFalse(eligible(Tensor(dtype=d),False))
 def test_cpu_fallback(self):self.assertFalse(eligible(Tensor(device="cpu"),False))
 def test_empty(self):self.assertFalse(eligible(Tensor(n=0),False))
 def test_layout(self):self.assertFalse(eligible(Tensor(contiguous=False),False))
 def test_foreach(self):self.assertEqual(select_route("aten._foreach_norm.Scalar",([Tensor(),Tensor(n=4097)],2),{},False),"foreach_norm")
 def test_foreach_empty(self):self.assertIsNone(select_route("aten._foreach_norm.Scalar",([],2),{},False))
 def test_foreach_mixed(self):self.assertIsNone(select_route("aten._foreach_norm.Scalar",([Tensor(),Tensor(device="cuda:1")],2),{},False))
 def test_foreach_order(self):self.assertIsNone(select_route("aten._foreach_norm.Scalar",([Tensor()],1),{},False))
 def test_foreach_dtype(self):self.assertIsNone(select_route("aten._foreach_norm.Scalar",([Tensor()],2),{"dtype":"torch.float64"},False))
 def test_norm_dim(self):self.assertIsNone(select_route("aten.linalg_vector_norm.default",(Tensor(),2,[0]),{},False))
 def test_clamp(self):self.assertEqual(select_route("aten.clamp.default",(Tensor(),None,1),{},False),"clamp")
 def test_missing_bound(self):self.assertIsNone(select_route("aten.clamp.default",(Tensor(),),{},False))
 def test_logical(self):self.assertEqual(select_route("aten.logical_or.default",(Tensor(dtype="torch.bool"),Tensor(dtype="torch.bool")),{},False),"logical_or")
 def test_unknown(self):self.assertIsNone(select_route("aten.add.Tensor",(Tensor(),Tensor()),{},False))
if __name__=="__main__":unittest.main()
