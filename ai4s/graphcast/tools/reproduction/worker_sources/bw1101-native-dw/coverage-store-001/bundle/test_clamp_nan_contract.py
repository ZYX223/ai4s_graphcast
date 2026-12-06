import unittest,math
from coverage_extension import clamp_preserve_nan
class Gems:
 def clamp(self,x,mini=None,maxi=None):return [0. if math.isnan(v) else max(mini,min(maxi,v)) for v in x]
 def isnan(self,x):return [math.isnan(v) for v in x]
 def where_self(self,c,a,b):return [x if p else y for p,x,y in zip(c,a,b)]
class Contract(unittest.TestCase):
 def test_native_nan_propagation(self):
  x=[float("nan"),-2.,0.,2.];v=clamp_preserve_nan(Gems(),x,-1.,1.)
  self.assertTrue(math.isnan(v[0]));self.assertEqual(v[1:],[-1.,0.,1.]);self.assertTrue(math.isnan(x[0]));self.assertEqual(x[1:],[-2.,0.,2.])
if __name__=="__main__":unittest.main()
