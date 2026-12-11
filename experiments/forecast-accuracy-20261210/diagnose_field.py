"""Localize the late-lead GenCast error in the matched global field."""
import json
from pathlib import Path
import numpy as np
import xarray as xr

with xr.open_zarr('/ref',chunks=None) as ref, xr.open_zarr('/bw',chunks=None) as bw:
    pair=[d.vertical_velocity.sel(time=np.timedelta64(360,'h'),level=600,drop=True).squeeze(drop=True).transpose('lat','lon') for d in (bw,ref)]
    xr.align(*pair,join='exact')
    c,r=[a.values.astype(np.float64) for a in pair]
d=c-r
s=np.sort(np.square(d).ravel())
result=dict(valid_gridpoints=len(s),reference_rms=float(np.sqrt(np.mean(r*r))),difference_rms=float(np.sqrt(np.mean(d*d))),
            reference_mean_abs=float(np.abs(r).mean()),difference_mean_abs=float(np.abs(d).mean()),
            top_one_percent_share_of_squared_error_pct=float(100*s[-int(np.ceil(len(s)*.01)):].sum()/s.sum()))
with open('/results/vertical-600-at-360.json','x') as f:json.dump(result,f,indent=2)
print(result)
