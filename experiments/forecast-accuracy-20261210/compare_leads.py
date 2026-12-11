"""Audit one independent paired forecast. Percentages use the H100 field as denominator."""
import argparse
import csv
from contextlib import ExitStack
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
import xarray as xr

UPPER = ('geopotential', 'temperature', 'u_component_of_wind', 'v_component_of_wind',
         'specific_humidity', 'vertical_velocity')
LEVELS = (50,100,150,200,250,300,400,500,600,700,850,925,1000)
FIVE = (('geopotential',500), ('temperature',850), ('2m_temperature',0),
        ('10m_u_component_of_wind',0), ('10m_v_component_of_wind',0))


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            value.update(block)
    return value.hexdigest()


def verify_trajectory(folder, hours):
    records = json.loads((folder/'frames.json').read_text())
    if [r['hours'] for r in records] != hours:
        raise ValueError(f'Missing, duplicate or unordered leads in {folder}')
    for row in records:
        name = f"lead-{row['hours']:03d}h.nc"
        if row['file'] != name or digest(folder/name) != row['sha256']:
            raise ValueError(f'Frame checksum mismatch: {folder/name}')


def populated(root, name, time_index):
    """A staged Zarr can advertise 30 leads while physically carrying only the final chunks."""
    d = root/name
    cfg = json.loads((d/'.zarray').read_text())
    axes = json.loads((d/'.zattrs').read_text())['_ARRAY_DIMENSIONS']
    indices = [range((n+c-1)//c) for n,c in zip(cfg['shape'],cfg['chunks'])]
    if 'time' in axes:
        axis = axes.index('time')
        indices[axis] = [time_index//cfg['chunks'][axis]]
    for key in product(*indices):
        path = d/cfg.get('dimension_separator','.').join(map(str,key))
        if not path.is_file():
            raise ValueError(f'Missing physical Zarr chunk {path}')


def field_error(cand, ref):
    c, r = np.asarray(cand, dtype='float64'), np.asarray(ref, dtype='float64')
    if c.shape != r.shape or not (np.isfinite(c).all() and np.isfinite(r).all()):
        raise ValueError('Shape mismatch or non-finite forecast')
    denom = np.abs(r).sum()
    if not denom:
        raise ValueError('Zero reference field')
    diff = c-r
    return (float(100*np.abs(diff).sum()/denom),
            float(100*np.sqrt(np.square(diff).sum()/np.square(r).sum())))


def compare_one(cand, ref, hour, fields):
    for key in ('lat','lon','level','datetime'):
        if key not in ref.coords or key not in cand.coords or not np.array_equal(cand[key],ref[key]):
            raise ValueError(f'Different or missing {key} at +{hour}h')
    if tuple(ref.level.values) != LEVELS:
        raise ValueError('Wrong pressure levels')
    rows = []
    for field in fields:
        a, b = cand[field], ref[field]
        if a.attrs.get('units') != b.attrs.get('units'):
            raise ValueError(f'Different units for {field}')
        dims = ('level','lat','lon') if field in UPPER else ('lat','lon')
        def array(value):
            for dim in set(value.dims) - set(dims):
                if dim not in ('time','batch','sample') or value.sizes[dim] != 1:
                    raise ValueError(f'Unexpected {field} dimension {dim}')
                value = value.isel({dim:0})
            return value.transpose(*dims).values
        ac, ar = array(a), array(b)
        if field == 'sea_surface_temperature':
            # GenCast masks sea-surface temperature over land. Compare ocean cells
            # only after verifying the two full-grid masks agree exactly.
            mask = np.isnan(ar)
            if not np.array_equal(mask, np.isnan(ac)) or mask.all():
                raise ValueError(f'Different or empty ocean mask at +{hour}h')
            ac, ar = ac[~mask], ar[~mask]
        for k, level in enumerate(LEVELS if field in UPPER else (0,)):
            mae,l2 = field_error(ac[k], ar[k]) if level else field_error(ac,ar)
            rows.append(dict(hour=hour,field=field,level=level,valid_gridpoints=(ar[k] if level else ar).size,relative_mae_pct=mae,relative_l2_pct=l2))
    return rows


def run(model, ref_root, cand_root, out, selected=None):
    hours = list(range(6,241,6)) if model=='graphcast' else list(range(12,361,12))
    contract = hours if selected is None else selected
    if any(h not in hours for h in contract) or len(set(contract)) != len(contract) or not contract:
        raise ValueError('Invalid requested leads')
    fields = UPPER + ('2m_temperature','10m_u_component_of_wind','10m_v_component_of_wind','mean_sea_level_pressure',
                      'total_precipitation_6hr' if model=='graphcast' else 'total_precipitation_12hr')
    leads, details = [], []
    out.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stores:
        roots = (cand_root,ref_root)
        if model == 'gencast':
            ds = [stores.enter_context(xr.open_zarr(p,consolidated=True,chunks=None)) for p in roots]
            for d in ds:
                if not np.array_equal(d.time.values,np.array(hours,dtype='timedelta64[h]')):
                    raise ValueError('Expected complete 30-lead axis')
            if all('sea_surface_temperature' in d.data_vars for d in ds):
                fields += ('sea_surface_temperature',)
        if model == 'graphcast' and selected is None:
            for root in roots:
                verify_trajectory(root,hours)
        for h in contract:
            with ExitStack() as frames:
                if model == 'graphcast':
                    pair = [frames.enter_context(xr.open_dataset(p if p.is_file() else p/f'lead-{h:03d}h.nc',decode_timedelta=True)) for p in roots]
                    if any(not np.array_equal(d.time.values,[np.timedelta64(h,'h')]) for d in pair):
                        raise ValueError(f'Wrong forecast time +{h}h')
                else:
                    idx = hours.index(h)
                    for p in roots:
                        for name in fields + ('lat','lon','level','datetime','time'):
                            populated(p,name,idx)
                    pair = [d.isel(time=slice(idx,idx+1)) for d in ds]
                rows = compare_one(*pair,h,fields)
            details.extend(rows)
            values = {(r['field'],r['level']):r['relative_mae_pct'] for r in rows}
            overall = np.mean([v for (_,z),v in values.items() if z])
            z500 = values[FIVE[0]]
            worst = max(rows,key=lambda r:r['relative_l2_pct'])
            leads.append(dict(hour=h,overall_pct=overall,z500_pct=z500,five_field_mae_pct=np.mean([values[k] for k in FIVE]),
                              worst_l2_pct=worst['relative_l2_pct'],worst_field=worst['field'],worst_level=worst['level'],
                              field_l2_under5=sum(r['relative_l2_pct']<5 for r in rows),fields=len(rows),
                              internal_pass=bool(overall<5 and z500<5),stage_pass=bool(overall<=10 and z500<=10)))
            print(f'+{h}h processed',flush=True)
    for name,rows in [('fields',details),('leads',leads)]:
        with (out/(name+'.csv')).open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result = dict(model=model,leads=leads,expected=hours,all_leads_present=set(contract)==set(hours),
                  candidate=str(cand_root),reference=str(ref_root),count_internal_pass=sum(x['internal_pass'] for x in leads),
                  count_stage_pass=sum(x['stage_pass'] for x in leads),max_overall=max(leads,key=lambda r:r['overall_pct']),
                  max_z500=max(leads,key=lambda r:r['z500_pct']),max_l2=max(leads,key=lambda r:r['worst_l2_pct']),
                  fields_sha256=digest(out/'fields.csv'))
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


def main(argv=None, model=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if model is None:
        parser.add_argument('model', choices=['graphcast', 'gencast'])
    for key in ('reference', 'candidate', 'output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--hours', nargs='+', type=int, help='Explicit subset for diagnostics only')
    args = parser.parse_args(argv)
    result = run(model or args.model, args.reference, args.candidate, args.output, args.hours)
    return 0 if result['count_internal_pass'] == len(result['leads']) else 1


if __name__ == '__main__':
    raise SystemExit(main())
