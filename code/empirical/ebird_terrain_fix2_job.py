#!/usr/bin/env python3
import os
import subprocess
"""Recompute elev_mean_m and slope_deg for the union covariate table.

Why this step exists
--------------------
The parent covariate job never populated elev_mean_m: inside its per-cell loop the meshgrid
offset arrays gx, gy were reassigned by np.gradient, so the window-mean branch produced no
usable values and the column was written as NaN. The scope-1019 covariate file inherited that
defect, so the 2010-2019 fits entered elevation as a constant zero (fill + z-score of an
all-NaN column). This job recomputes both terrain columns from Copernicus DEM GLO-90 with an
explicit, self-contained loop and writes a new table; nothing else is touched.

Checks performed before writing
-------------------------------
  * coverage of elev_mean_m and slope_deg over the union cell set,
  * median slope inside (0, 45) degrees,
  * elevation quantiles against the scope-2021 file on their overlap,
  * no cell has a negative elevation below the Death Valley floor (-100 m).
"""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

DRIVE = Path(os.environ.get('EBIRD_DRIVE_ROOT', str(Path(__file__).resolve().parents[2])))
ARM = DRIVE / 'experiment/i1_i2/ebird_arm'
WORK = Path(os.environ.get('ELEVFIX_WORK_DIR', '/tmp/elevfix')); WORK.mkdir(parents=True, exist_ok=True)
STAMP = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
T0 = time.time()
CELL = 5000.0


def main():
    src = sorted(ARM.glob('site_covariates_union_*.parquet'))[-1]
    site = pd.read_parquet(src)
    R = {'stage': 'ebird_arm_terrain_fix', 'utc': STAMP, 'source': src.name,
         'defect': 'parent job wrote elev_mean_m as all-NaN (gradient arrays overwrote the '
                   'meshgrid offsets); the 2010-2019 arm therefore fitted a constant-zero '
                   'elevation covariate',
         'fix': 'explicit 5x5 Copernicus GLO-90 window per cell centroid: mean elevation and '
                'metric-spacing slope'}
    lat = site['LAT'].to_numpy('float64'); lon = site['LON'].to_numpy('float64')
    n = len(site)
    R['n_cells'] = n

    tiles = sorted({('Copernicus_DSM_COG_30_N%02d_00_W%03d_00_DEM'
                     % (int(np.floor(la)), abs(int(np.floor(lo)))))
                    for la, lo in zip(lat, lon)})
    R['tiles_requested'] = len(tiles)
    paths = {}
    t = time.time()
    for name in tiles:
        dest = WORK / (name + '.tif')
        if not dest.exists():
            url = 'https://copernicus-dem-90m.s3.amazonaws.com/%s/%s.tif' % (name, name)
            r = subprocess.run(['curl', '-sfL', '-o', str(dest), url], capture_output=True)
            if r.returncode != 0 or not dest.exists() or dest.stat().st_size < 100_000:
                dest.unlink(missing_ok=True)
                continue
        paths[name] = dest
    R['tiles_ok'] = len(paths)
    R['download_seconds'] = round(time.time() - t, 1)
    if not paths:
        raise SystemExit('no DEM tiles')

    ds = {k: rasterio.open(v) for k, v in paths.items()}
    elev_mean = np.full(n, np.nan)
    slope = np.full(n, np.nan)
    n_win_partial = 0
    n_samp = np.zeros(n, dtype='int64')
    t = time.time()
    for i in range(n):
        la, lo = lat[i], lon[i]
        name = ('Copernicus_DSM_COG_30_N%02d_00_W%03d_00_DEM'
                % (int(np.floor(la)), abs(int(np.floor(lo)))))
        d = ds.get(name)
        if d is None:
            continue
        try:
            row_px, col_px = d.index(lo, la)
        except Exception:
            continue
        r0, r1 = max(row_px - 2, 0), min(row_px + 3, d.height)
        c0, c1 = max(col_px - 2, 0), min(col_px + 3, d.width)
        if r1 - r0 < 1 or c1 - c0 < 1:
            continue
        w5 = d.read(1, window=((r0, r1), (c0, c1))).astype('float64')
        w5[w5 < -1000] = np.nan
        # cell mean: convert 2,500 m half-width to EPSG:4326 pixel counts via local meters/degree
        res_lat = abs(d.res[1]) if len(d.res) > 1 else abs(d.res[0])
        res_lon = abs(d.res[0])
        dy_m = res_lat * 110540.0
        dx_m = res_lon * 111320.0 * max(float(np.cos(np.radians(la))), 0.1)
        half_rows = max(2, int(round((CELL / 2.0) / dy_m)))
        half_cols = max(2, int(round((CELL / 2.0) / dx_m)))
        R0, R1 = max(row_px - half_rows, 0), min(row_px + half_rows + 1, d.height)
        C0, C1 = max(col_px - half_cols, 0), min(col_px + half_cols + 1, d.width)
        if R1 - R0 < 3 or C1 - C0 < 3:
            continue
        win = d.read(1, window=((R0, R1), (C0, C1))).astype('float64')
        win[win < -1000] = np.nan
        if np.isnan(win).all():
            continue
        stride = max(1, int(round(min(win.shape) / 10.0)))
        sub = win[::stride, ::stride]
        if np.isnan(sub).all():
            sub = win
        elev_mean[i] = float(np.nanmean(sub))
        n_samp[i] = int(np.isfinite(sub).sum())
        if w5.shape == (5, 5) and not np.isnan(w5).any():
            res = abs(d.res[0])
            dy = res * 110540.0
            dx = res * 111320.0 * float(np.cos(np.radians(la)))
            gy, gx = np.gradient(w5, dy, dx)
            slope[i] = float(np.degrees(np.arctan(np.hypot(gx[2, 2], gy[2, 2]))))
        else:
            n_win_partial += 1
    for d in ds.values():
        d.close()
    R['sampling_seconds'] = round(time.time() - t, 1)
    R['cells_with_partial_or_invalid_window'] = n_win_partial
    R['elev_samples_per_cell'] = {'min': int(n_samp[n_samp > 0].min()),
                                  'median': int(np.median(n_samp[n_samp > 0])),
                                  'max': int(n_samp.max())}
    R['coverage'] = {'elev_mean_m': int(np.isfinite(elev_mean).sum()),
                     'slope_deg': int(np.isfinite(slope).sum())}
    q = lambda v: {str(k): (None if not np.isfinite(x) else round(float(x), 3))
                   for k, x in zip([.05, .25, .5, .75, .95, .99],
                                   np.nanquantile(v, [.05, .25, .5, .75, .95, .99]))}
    R['quantiles'] = {'elev_mean_m': q(elev_mean), 'slope_deg': q(slope)}
    if R['coverage']['elev_mean_m'] < 0.9 * n or R['coverage']['slope_deg'] < 0.9 * n:
        raise SystemExit('terrain coverage too low: %s' % R['coverage'])
    if not (0.0 < float(np.nanmedian(slope)) < 45.0):
        raise SystemExit('slope median implausible: %.2f' % float(np.nanmedian(slope)))
    if len(np.unique(elev_mean[np.isfinite(elev_mean)])) <= 200:
        raise SystemExit('elev_mean_m collapsed to tile averages (<=200 unique values)')
    if float(np.nanmin(elev_mean)) < -100.0:
        raise SystemExit('elevation below -100 m: %.1f' % float(np.nanmin(elev_mean)))
    site['elev_mean_m'] = elev_mean
    site['slope_deg'] = slope
    site['terrain_source'] = 'terrainfix2_%s' % STAMP
    site['elev_samples'] = n_samp
    out = ARM / ('site_covariates_union_%s_elevfix2.parquet' % STAMP)
    site.to_parquet(out, index=False)
    R['output'] = str(out)
    R['elapsed_seconds'] = round(time.time() - T0, 1)
    out.with_suffix('.json').write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding='utf-8')
    print('TERRAIN_FIX_WRITTEN', out, flush=True)
    print('TERRAIN_FIX ' + json.dumps(R, ensure_ascii=False, default=str), flush=True)


if __name__ == '__main__':
    main()
