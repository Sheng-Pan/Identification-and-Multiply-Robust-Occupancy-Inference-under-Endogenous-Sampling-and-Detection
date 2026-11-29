#!/usr/bin/env python3
import os
import subprocess
"""eBird arm — site-level covariate layer (W: selection instruments, X: occupancy covariates).

Sources, all public and credential-free (HEAD-verified 200 before submission):
  * Natural Earth 10m roads   https://naciscdn.org/naturalearth/10m/cultural/ne_10m_roads.zip
  * Copernicus DEM GLO-90     https://copernicus-dem-90m.s3.amazonaws.com/...  (COG, no auth)
  * ESA WorldCover 2021 v200  https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/...

Registered deviations (recorded, not hidden):
  * the preregistration asks for OSM road distance; Natural Earth 10m roads is a
    major-road network, so W_road here is 'distance to nearest mapped major road'
    and is labelled as such,
  * night lights (VIIRS) are NOT built in this job -> left as an explicit gap,
  * land-cover fractions are used as the built-up/urbanisation proxy.

Reads the panel cell list from Drive, writes site_covariates_<UTC>.parquet + .json.
"""
import io
import json
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

T0 = time.time()


def ensure(mod, pkg=None):
    try:
        return __import__(mod)
    except ImportError as exc:
        raise ImportError(f"Required package '{pkg or mod}' is not installed.") from exc


ensure('numpy'); ensure('pandas'); ensure('pyarrow'); ensure('rasterio'); ensure('shapefile', 'pyshp')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rasterio  # noqa: E402
import shapefile  # noqa: E402
from rasterio.windows import from_bounds  # noqa: E402

DRIVE = Path(os.environ.get('EBIRD_DRIVE_ROOT', str(Path(__file__).resolve().parents[2])))
ARM = DRIVE / 'experiment/i1_i2/ebird_arm'
PANEL = sorted([p for p in ARM.glob('panel_*') if p.is_dir()])[-1]
import argparse as _argparse
_cov_parser = _argparse.ArgumentParser(description='Build union-frame site covariates.')
_cov_parser.add_argument('--work-dir', type=Path,
                         default=Path(os.environ.get('EBIRD_COV_WORK_DIR', str(ARM / '_cov_cache'))),
                         help='Local cache directory for raster tiles and road shapefiles.')
_cov_parser.add_argument('--keep-incomplete-rows', action='store_true',
                         help='Retain coastal/cross-border cells with missing DEM or land-cover pixels.')
_cov_args, _ = _cov_parser.parse_known_args()
WORK = _cov_args.work_dir
WORK.mkdir(parents=True, exist_ok=True)
STAMP = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
R = {'stage': 'ebird_arm_site_covariates_union', 'utc': STAMP, 'panel': PANEL.name,
     'sources': {}, 'deviations': [
         'W_road is Natural Earth 10m major roads, not OSM (preregistration asks for OSM)',
         'night lights (VIIRS) not built: explicit gap, to be filled or registered as absent',
         'land-cover fractions (ESA WorldCover 2021 v200) stand in as the urbanisation proxy']}

# ------------------------------------------------------------------ cells
# Union of the two panel cell sets and the BBS anchor cells. The scope-1019 covariate file
# that the earlier runs used carries elev_mean_m = NaN for every cell, so elevation entered
# those fits as a constant zero; this rebuild recomputes all four covariates from source for
# the union, so both arms use one consistent covariate table.
tbl = pd.read_parquet(PANEL / 'checklists_filtered.parquet', columns=['CELL_ID'])
cells2021 = set(tbl['CELL_ID'].unique())
P1019 = sorted([p for p in ARM.glob('panel1019_*') if p.is_dir()])[-1]
t1019 = pd.read_parquet(P1019 / 'checklists_filtered.parquet', columns=['CELL_ID'])
cells1019 = set(t1019['CELL_ID'].unique())
anchor_cells = set()
anchor_files = []
for pat in ('bbs_anchor/bbs_anchor_occasions_stop1_*.parquet',
            'bbs_anchor/bbs_anchor_stop1_*.parquet'):
    got = sorted(ARM.glob(pat))
    if got:
        anchor_files.append(got[-1].name)
        anchor_cells |= set(pd.read_parquet(got[-1], columns=['CELL_ID'])['CELL_ID'].unique())
cells = sorted(cells2021 | cells1019 | anchor_cells)
cx = np.array([int(c.split('_')[0]) for c in cells], dtype='int64')
cy = np.array([int(c.split('_')[1]) for c in cells], dtype='int64')
R['n_cells'] = len(cells)
R['cell_sources'] = {'panel_2021': PANEL.name, 'panel_1019': P1019.name,
                     'anchor_files': anchor_files,
                     'n_2021': len(cells2021), 'n_1019': len(cells1019),
                     'n_anchor_only': len(anchor_cells - cells2021 - cells1019),
                     'n_union': len(cells)}
print('CELL_UNION ' + json.dumps(R['cell_sources'], ensure_ascii=False), flush=True)


def albers_inverse_vec(x, y):
    """Robust inverse of EPSG:3310 by 2-D Newton on the forward map."""
    lat = np.full_like(x, 37.0, dtype='float64')
    lon = np.full_like(x, -120.0, dtype='float64')

    def fwd(latd, lond):
        lat0, lon0, lat1, lat2 = 0.0, -120.0, 34.0, 40.5
        false_easting, false_northing = 0.0, -4000000.0
        a, f = 6378137.0, 1 / 298.257222101
        e2 = 2 * f - f * f
        e = np.sqrt(e2)
        p1, p2, p0 = np.radians(lat1), np.radians(lat2), np.radians(lat0)
        m = lambda p: np.cos(p) / np.sqrt(1 - e2 * np.sin(p) ** 2)
        q = lambda p: (1 - e2) * (np.sin(p) / (1 - e2 * np.sin(p) ** 2)
                                  - (1 / (2 * e)) * np.log((1 - e * np.sin(p)) / (1 + e * np.sin(p))))
        n = (m(p1) ** 2 - m(p2) ** 2) / (q(p2) - q(p1))
        C = m(p1) ** 2 + n * q(p1)
        rho0 = a * np.sqrt(C - n * q(p0)) / n
        rho = a * np.sqrt(C - n * q(np.radians(latd))) / n
        th = n * (np.radians(lond) - np.radians(lon0))
        return false_easting + rho * np.sin(th), false_northing + rho0 - rho * np.cos(th)

    for _ in range(30):
        fx, fy = fwd(lat, lon)
        dx, dy = x - fx, y - fy
        if np.max(np.abs(dx)) < 0.5 and np.max(np.abs(dy)) < 0.5:
            break
        h = 1e-6
        fx1, fy1 = fwd(lat + h, lon)
        fx2, fy2 = fwd(lat, lon + h)
        j11, j21 = (fx1 - fx) / h, (fy1 - fy) / h
        j12, j22 = (fx2 - fx) / h, (fy2 - fy) / h
        det = j11 * j22 - j12 * j21
        det = np.where(np.abs(det) < 1e-9, 1e-9, det)
        lat = lat + (dx * j22 - dy * j12) / det
        lon = lon + (-dx * j21 + dy * j11) / det
    return lat, lon


CELL = 5000.0
clon_x = cx * CELL + CELL / 2.0
clon_y = cy * CELL + CELL / 2.0
clat, clon = albers_inverse_vec(clon_x, clon_y)
R['cell_latlon_bbox'] = [float(clat.min()), float(clat.max()), float(clon.min()), float(clon.max())]
if not (28.0 < float(clat.min()) and float(clat.max()) < 44.0
        and -128.0 < float(clon.min()) and float(clon.max()) < -110.0):
    raise SystemExit('cell centroids implausible (projection broken?): %s' % R['cell_latlon_bbox'])
R['cells_outside_ca_bbox'] = int(((clat < 32.0) | (clat > 42.5)
                                 | (clon < -125.0) | (clon > -113.5)).sum())

# ------------------------------------------------------------------ DEM tiles
LAT0, LAT1 = int(np.floor(clat.min())) - 1, int(np.floor(clat.max())) + 1
LON0, LON1 = int(np.floor(clon.min())) - 1, int(np.floor(clon.max())) + 1
dem_tiles = []
for la in range(LAT0, LAT1 + 1):
    for lo in range(abs(LON1), abs(LON0) + 1):
        dem_tiles.append('Copernicus_DSM_COG_30_N%02d_00_W%03d_00_DEM' % (la, lo))
R['dem_tile_count'] = len(dem_tiles)
dem_paths = {}
t = time.time()
for name in dem_tiles:
    url = 'https://copernicus-dem-90m.s3.amazonaws.com/%s/%s.tif' % (name, name)
    dest = WORK / (name + '.tif')
    if not dest.exists():
        r = subprocess.run(['curl', '-sfL', '-o', str(dest), url], capture_output=True)
        if r.returncode != 0 or not dest.exists() or dest.stat().st_size < 100_000:
            dest.unlink(missing_ok=True)
            continue
    dem_paths[name] = dest
if not dem_paths:
    raise SystemExit('DEM: 0/%d tiles downloaded' % len(dem_tiles))
R['sources']['dem'] = {'tiles_requested': len(dem_tiles), 'tiles_ok': len(dem_paths),
                       'seconds': round(time.time() - t, 1),
                       'template': 'https://copernicus-dem-90m.s3.amazonaws.com/<tile>/<tile>.tif'}
t = time.time()
dem_ds = {k: rasterio.open(v) for k, v in dem_paths.items()}
elev_c = np.full(len(cells), np.nan)
slope = np.full(len(cells), np.nan)
elev_mean = np.full(len(cells), np.nan)
half = CELL / 2.0 - 250.0
off_x, off_y = np.meshgrid(np.linspace(-half, half, 9), np.linspace(-half, half, 9))
off_x = off_x.ravel(); off_y = off_y.ravel()
for i in range(len(cells)):
    la, lo = clat[i], clon[i]
    tile_name = 'Copernicus_DSM_COG_30_N%02d_00_W%03d_00_DEM' % (int(np.floor(la)), abs(int(np.floor(lo))))
    ds = dem_ds.get(tile_name)
    if ds is None:
        continue
    try:
        v = next(ds.sample([(lo, la)]))[0]
        elev_c[i] = float(v) if v > -1000 else np.nan
        row_px, col_px = ds.index(lo, la)
        r0, r1 = max(row_px - 2, 0), min(row_px + 3, ds.height)
        c0, c1 = max(col_px - 2, 0), min(col_px + 3, ds.width)
        w = ds.read(1, window=((r0, r1), (c0, c1))).astype('float64')
        w[w < -1000] = np.nan
        if w.shape == (5, 5) and not np.isnan(w).any():
            res_lat = abs(ds.res[1]) if len(ds.res) > 1 else abs(ds.res[0])
            res_lon = abs(ds.res[0])
            grad_y, grad_x = np.gradient(w, res_lat * 110540.0,
                                         res_lon * 111320.0 * max(float(np.cos(np.radians(la))), 0.1))
            slope[i] = float(np.degrees(np.arctan(np.hypot(grad_x[2, 2], grad_y[2, 2]))))
        pts = [(lo + gxx / (111320.0 * max(np.cos(np.radians(la)), 0.1)), la + gyy / 110540.0)
               for gxx, gyy in zip(off_x, off_y)]
        vals = []
        for p in pts:
            t_p = 'Copernicus_DSM_COG_30_N%02d_00_W%03d_00_DEM' % (int(np.floor(p[1])), abs(int(np.floor(p[0]))))
            ds_p = dem_ds.get(t_p)
            if ds_p is not None and ds_p.bounds.left <= p[0] <= ds_p.bounds.right and ds_p.bounds.bottom <= p[1] <= ds_p.bounds.top:
                vp = next(ds_p.sample([p]))[0]
                if np.isfinite(vp) and vp > -1000:
                    vals.append(float(vp))
        if vals:
            elev_mean[i] = float(np.mean(vals))
        elif np.isfinite(elev_c[i]):
            elev_mean[i] = float(elev_c[i])
    except Exception:
        continue
R['dem_sampling_seconds'] = round(time.time() - t, 1)
for ds in dem_ds.values():
    ds.close()

# ------------------------------------------------------------- WorldCover tiles
wc_paths, wc_ds = {}, {}
wc_classes = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]
frac = {c: np.full(len(cells), np.nan) for c in wc_classes}
t = time.time()
la_ticks = sorted({int(np.floor(v / 3) * 3) for v in list(clat)})
lo_ticks = sorted({int(np.floor(v / 3) * 3) for v in list(clon)})
tiles = ['N%02dW%03d' % (la, abs(lo)) for la in la_ticks for lo in lo_ticks]
for tag in tiles:
    url = ('https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/'
           'ESA_WorldCover_10m_2021_v200_%s_Map.tif' % tag)
    dest = WORK / ('WC_%s.tif' % tag)
    if not dest.exists():
        r = subprocess.run(['curl', '-sfL', '-o', str(dest), url], capture_output=True)
        if r.returncode != 0 or not dest.exists() or dest.stat().st_size < 1_000_000:
            dest.unlink(missing_ok=True)
            continue
    wc_paths[tag] = dest
if not wc_paths:
    raise SystemExit('WorldCover: 0/%d tiles downloaded' % len(tiles))
R['sources']['worldcover'] = {'tiles_requested': len(tiles), 'tiles_ok': len(wc_paths),
                              'download_seconds': round(time.time() - t, 1)}
t = time.time()
small = (CELL / 2.0) - 200.0
sx, sy = np.meshgrid(np.linspace(-small, small, 11), np.linspace(-small, small, 11))
sx = sx.ravel(); sy = sy.ravel()
for tag, path in wc_paths.items():
    ds = rasterio.open(path)
    wc_ds[tag] = ds
    la_lo, la_hi = ds.bounds.bottom, ds.bounds.top
    lo_lo, lo_hi = ds.bounds.left, ds.bounds.right
    sel = np.nonzero((clat >= la_lo) & (clat < la_hi) & (clon >= lo_lo) & (clon < lo_hi))[0]
    for i in sel:
        la, lo = clat[i], clon[i]
        pts = [(lo + gxx / (111320.0 * np.cos(np.radians(la))), la + gyy / 110540.0)
               for gxx, gyy in zip(sx, sy)]
        pts = [p for p in pts if lo_lo <= p[0] < lo_hi and la_lo <= p[1] < la_hi]
        if not pts:
            continue
        vals = np.array([v[0] for v in ds.sample(pts)])
        n = len(vals)
        for c in wc_classes:
            frac[c][i] = float((vals == c).sum()) / n
R['worldcover_sampling_seconds'] = round(time.time() - t, 1)
for ds in wc_ds.values():
    ds.close()

# ------------------------------------------------------------------ roads
t = time.time()
roads_zip = WORK / 'ne_10m_roads.zip'
if not roads_zip.exists():
    subprocess.run(['curl', '-sfL', '-o', str(roads_zip),
                    'https://naciscdn.org/naturalearth/10m/cultural/ne_10m_roads.zip'], check=True)
zf = zipfile.ZipFile(roads_zip)
base = [n for n in zf.namelist() if n.endswith('.shp')][0][:-4]
zf.extractall(WORK / 'roads')
sf = shapefile.Reader(str(WORK / 'roads' / (base + '.shp')))
bbox = (float(clon.min()) - 0.5, float(clat.min()) - 0.5,
        float(clon.max()) + 0.5, float(clat.max()) + 0.5)
seg_pts = []
for sh in sf.shapes():
    x0, y0, x1, y1 = sh.bbox
    if x1 < bbox[0] or x0 > bbox[2] or y1 < bbox[1] or y0 > bbox[3]:
        continue
    pts = np.array(sh.points, dtype='float64')
    if len(pts) < 2:
        continue
    for k in range(len(pts) - 1):
        a, b = pts[k], pts[k + 1]
        d = np.hypot(b[0] - a[0], b[1] - a[1])
        steps = max(2, int(d / 0.002) + 1)   # ~200 m spacing
        seg_pts.append(np.column_stack([np.linspace(a[0], b[0], steps),
                                        np.linspace(a[1], b[1], steps)]))
road_xy = np.vstack(seg_pts) if seg_pts else np.zeros((0, 2))
if len(road_xy) == 0:
    raise SystemExit('roads: 0 vertices inside the cell bbox')
R['sources']['roads'] = {'vertices_in_bbox': int(len(road_xy)),
                         'seconds': round(time.time() - t, 1),
                         'spacing_deg': 0.002,
                         'url': 'https://naciscdn.org/naturalearth/10m/cultural/ne_10m_roads.zip'}
dist_road = np.full(len(cells), np.nan)
dens_road = np.zeros(len(cells), dtype='int64')
if len(road_xy):
    from scipy.spatial import cKDTree
    lat_ref = float(np.mean(clat))
    sc = float(np.cos(np.radians(lat_ref)))
    road_m = np.column_stack([road_xy[:, 0] * sc * 111320.0, road_xy[:, 1] * 110540.0])
    cell_m = np.column_stack([clon * sc * 111320.0, clat * 110540.0])
    tree = cKDTree(road_m)
    d, _ = tree.query(cell_m, k=1)
    dist_road = np.asarray(d, dtype='float64')
    dens_road = np.asarray(tree.query_ball_point(cell_m, 10000.0, return_length=True),
                           dtype='int64')
R['road_sampling_seconds'] = round(time.time() - t, 1)

site = pd.DataFrame({
    'CELL_ID': cells, 'CELL_X': cx, 'CELL_Y': cy, 'LAT': clat, 'LON': clon,
    'elev_centroid_m': elev_c, 'elev_mean_m': elev_mean, 'slope_deg': slope,
    'dist_road_m': dist_road, 'road_vertices_10km': dens_road,
})
for c in wc_classes:
    site['lc%d_frac' % c] = frac[c]
site['built_frac'] = frac[50]
site['tree_frac'] = frac[10]
site['shrub_frac'] = frac[20]
site['grass_frac'] = frac[30]
site['crop_frac'] = frac[40]
site['water_frac'] = frac[80]
site['nightlights_placeholder'] = np.nan
out = ARM / ('site_covariates_union_%s.parquet' % STAMP)
site.to_parquet(out, index=False)
R['coverage'] = {c: int(site[c].notna().sum()) for c in
                 ('elev_centroid_m', 'slope_deg', 'dist_road_m', 'built_frac', 'tree_frac')}
R['quantiles'] = {c: {k: (None if pd.isna(v) else round(float(v), 4)) for k, v in
                      site[c].quantile([.05, .25, .5, .75, .95]).items()}
                  for c in ('elev_mean_m', 'slope_deg', 'dist_road_m', 'built_frac', 'tree_frac')}
if R['coverage']['elev_centroid_m'] < 0.5 * len(cells) or R['coverage']['dist_road_m'] < 0.5 * len(cells):
    raise SystemExit('coverage too low, refusing to write: %s' % R['coverage'])
R['output'] = str(out)
R['elapsed_seconds'] = round(time.time() - T0, 1)
(out.with_suffix('.json')).write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding='utf-8')
print('SITE_COVARIATES_WRITTEN', out)
print(json.dumps(R, ensure_ascii=False, default=str)[:3000])
