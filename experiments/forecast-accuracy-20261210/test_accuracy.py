"""CPU regressions for percentage units, missing outputs, and a fixed ocean mask."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import xarray as xr

from compare_leads import compare_one, digest, field_error, LEVELS, populated, verify_trajectory
from compare_training import summarize


class AccuracyTests(unittest.TestCase):
    def test_zero_losses_and_denominator(self):
        r = summarize([(1,0,0),(2,2,1),(3,1,0)])
        self.assertEqual(r['within5'],1)
        self.assertEqual(r['unbounded_updates'],[3])
        self.assertIsNone(r['mean_pct'])
        self.assertAlmostEqual(summarize([(1,1.1,1),(2,10,10)])['mean_pct'],5)
        with self.assertRaises(ValueError):
            summarize([(2,1,1)])

    def test_percent_and_zero_field(self):
        np.testing.assert_allclose(field_error([1.1,2.2],[1,2]),[10,10])
        with self.assertRaises(ValueError):
            field_error([1,1],[0,0])

    def test_require_payload_for_requested_zarr_lead(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            field = root/'u'; field.mkdir()
            (field/'.zarray').write_text(json.dumps({'shape':[2,4], 'chunks':[1,4]}))
            (field/'.zattrs').write_text(json.dumps({'_ARRAY_DIMENSIONS':['time','lat']}))
            (field/'1.0').write_bytes(b'x')
            populated(root,'u',1)
            with self.assertRaises(ValueError): populated(root,'u',0)

    def test_order_and_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root/'lead-006h.nc'; p.write_bytes(b'x')
            (root/'frames.json').write_text(json.dumps([dict(hours=6,file=p.name,sha256=digest(p))]))
            verify_trajectory(root,[6])
            with self.assertRaises(ValueError): verify_trajectory(root,[6,12])
            p.write_bytes(b'y')
            with self.assertRaises(ValueError): verify_trajectory(root,[6])

    def test_ocean_mask(self):
        f='sea_surface_temperature'
        ds=xr.Dataset({f:(('lat','lon'),[[np.nan,2.,3.]])},
                      coords=dict(lat=[1],lon=[0,1,2],level=list(LEVELS),datetime=np.datetime64('2026-01-01')))
        self.assertEqual(compare_one(ds,ds,12,[f])[0]['valid_gridpoints'],2)
        candidate=ds.copy(deep=True);candidate[f].values[0,0]=1.0
        with self.assertRaises(ValueError): compare_one(candidate,ds,12,[f])


if __name__ == '__main__':
    unittest.main()
