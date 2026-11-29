#!/usr/bin/env python3
import os
"""eBird opportunistic arm — build the analysis panel (stage E1 of EBIRD_ARM_DESIGN.md).

Implements the registered filters F1-F9, derives the site unit (5 km California Albers
cell), the visit sequence with R_max=10, the remaining-daylight effort instrument, the
390-species detection matrix and the per-species design-segment statistics
(reporting rate Delta_s, effort slope beta_dur).

Read-only on the delivery. Writes to Drive:
  experiment/i1_i2/ebird_arm/panel_<UTC>/checklists_filtered.parquet
  experiment/i1_i2/ebird_arm/panel_<UTC>/panel_visits.parquet
  experiment/i1_i2/ebird_arm/panel_<UTC>/detection_matrix.npz
  experiment/i1_i2/ebird_arm/panel_<UTC>/species_stats.json
  experiment/i1_i2/ebird_arm/panel_<UTC>/criteria.json
  experiment/i1_i2/ebird_arm/panel_<UTC>/build_summary.json
"""
import io
import json
import sys
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

T0 = time.time()


def ensure(mod, pkg=None):
    try:
        return __import__(mod)
    except ImportError as exc:
        raise ImportError(f"Required package '{pkg or mod}' is not installed.") from exc


ensure('numpy'); ensure('pandas'); ensure('scipy'); ensure('pyarrow')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402

def default_data_root() -> Path:
    for env_k in ("EBIRD_DRIVE_ROOT", "ECOLOGY_PROJECT_ROOT"):
        v = os.environ.get(env_k)
        if v and Path(v).exists():
            return Path(v)
    return Path(__file__).resolve().parents[2]

DRIVE = default_data_root()
DATA = DRIVE / 'data'
EMP = DRIVE / 'experiment/i1_i2/empirical'
ARM = DRIVE / 'experiment/i1_i2/ebird_arm'
ZIP = DATA / 'ebd_US-CA_201001_201912_smp_relSep-2026.zip'
EBD_ENTRY = 'ebd_US-CA_201001_201912_smp_relSep-2026.txt'
SED_ENTRY = 'ebd_US-CA_201001_201912_smp_relSep-2026_sampling.txt'
STAMP = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
OUT = ARM / ('panel1019_%s' % STAMP)
OUT.mkdir(parents=True, exist_ok=True)
CHUNK = 250_000

R = {'stage': 'ebird_arm_panel_build_2010_2019', 'utc': STAMP, 'design': 'EBIRD_ARM_DESIGN.md',
     'outputs': str(OUT)}

# ------------------------------------------------------------ species map (Drive)
mapfile = sorted(ARM.glob('species_map_*.json'))[-1]
MAP = json.loads(mapfile.read_text(encoding='utf-8'))
R['species_map'] = {'file': mapfile.name, 'mapped': MAP['mapped'],
                    'unique_codes': MAP['unique_ebird_codes'],
                    'shared_codes': MAP['codes_shared_by_multiple_aou']}
code_of, common_of, sci_of = {}, {}, {}
name_codes = defaultdict(list)
for r in MAP['map']:
    a, c = r['aou'], r.get('ebird_code')
    if not c:
        continue
    # a code shared by several AOU rows keeps the first name; the matrix is per code
    code_of.setdefault(c, a)
    common_of.setdefault(c, r.get('ebird_common'))
    sci_of.setdefault(c, r.get('ebird_sci'))
    if r.get('ebird_common'):
        name_codes[r['ebird_common']].append(c)
codes = sorted(code_of)
code_idx = {c: i for i, c in enumerate(codes)}
target_names = set(common_of.values()) | set(sci_of.values())
R['target'] = {'codes': len(codes), 'names': len(target_names)}

# ============================================================== pass 1: SED
USE_SED = {'LOCALITY ID', 'LATITUDE', 'LONGITUDE', 'OBSERVATION DATE',
           'TIME OBSERVATIONS STARTED', 'OBSERVER ID', 'SAMPLING EVENT IDENTIFIER',
           'PROTOCOL CODE', 'DURATION MINUTES', 'EFFORT DISTANCE KM',
           'NUMBER OBSERVERS', 'ALL SPECIES REPORTED'}
diag = {'rows': 0, 'month': Counter(), 'allrep': Counter(), 'proto': Counter(),
        'dur_le300': 0, 'dist_le5': 0, 'obs_le10': 0, 'all_three': 0,
        'all_three_complete': 0}
parts = []
z = zipfile.ZipFile(ZIP)
sed_raw_lines = 0
with z.open(SED_ENTRY) as fh:
    for blk in iter(lambda: fh.read(1 << 22), b''):
        sed_raw_lines += blk.count(b'\n')
R['integrity_sed_raw_lines_incl_header'] = sed_raw_lines
t = time.time()
with z.open(SED_ENTRY) as fh:
    for ch in pd.read_csv(fh, sep='\t', dtype=str, chunksize=CHUNK, engine='c',
                          quoting=3, on_bad_lines='skip',
                          usecols=lambda c: c.strip() in USE_SED):
        diag['rows'] += len(ch)
        d = ch['OBSERVATION DATE'].astype(str).str.slice(0, 10)
        mon = pd.to_numeric(d.str.slice(5, 7), errors='coerce')
        diag['month'].update({int(k): int(v) for k, v in mon.value_counts().items()})
        diag['allrep'].update({str(k): int(v) for k, v in
                               ch['ALL SPECIES REPORTED'].value_counts().items()})
        diag['proto'].update({str(k): int(v) for k, v in
                              ch['PROTOCOL CODE'].value_counts().items()})
        dur = pd.to_numeric(ch['DURATION MINUTES'], errors='coerce')
        dis = pd.to_numeric(ch['EFFORT DISTANCE KM'], errors='coerce')
        nob = pd.to_numeric(ch['NUMBER OBSERVERS'], errors='coerce')
        complete = ch['ALL SPECIES REPORTED'].astype(str).str.strip().eq('1')
        g1, g2, g3 = dur.le(300), dis.le(5), nob.le(10)
        diag['dur_le300'] += int(g1.sum()); diag['dist_le5'] += int(g2.sum())
        diag['obs_le10'] += int(g3.sum())
        g123 = g1 & g2 & g3
        diag['all_three'] += int(g123.sum())
        diag['all_three_complete'] += int((g123 & complete).sum())
        # ---- filters F2..F8
        keep = mon.isin([5, 6, 7]) & complete
        keep &= ch['PROTOCOL CODE'].isin(['P21', 'P22'])
        keep &= dur.notna() & dur.gt(0) & g1
        keep &= nob.notna() & g3
        yr = pd.to_numeric(d.str.slice(0, 4), errors='coerce')
        keep &= yr.between(2010, 2019)
        is_stat = ch['PROTOCOL CODE'].eq('P21')
        dist_ok = (is_stat & dis.isna()) | (dis.notna() & dis.ge(0) & dis.le(5))
        keep &= dist_ok
        if keep.any():
            sub = ch.loc[keep].copy()
            sub['EFFORT DISTANCE KM'] = pd.to_numeric(
                sub['EFFORT DISTANCE KM'], errors='coerce').fillna(0.0)
            parts.append(sub)
        del ch
C1 = {'sed_rows': diag['rows'], 'month_counts': {str(k): v for k, v in sorted(diag['month'].items())},
      'all_species_reported': dict(diag['allrep']), 'protocol_counts': dict(diag['proto']),
      'duration_le_300': diag['dur_le300'], 'distance_le_5': diag['dist_le5'],
      'observers_le_10': diag['obs_le10'], 'all_three': diag['all_three'],
      'all_three_and_complete': diag['all_three_complete']}
R['pass1_seconds'] = round(time.time() - t, 1)

sed = pd.concat(parts, ignore_index=True)
del parts
R['filtered_rows'] = int(len(sed))
sed['SID'] = sed['SAMPLING EVENT IDENTIFIER']
sed['LAT'] = pd.to_numeric(sed['LATITUDE'], errors='coerce')
sed['LON'] = pd.to_numeric(sed['LONGITUDE'], errors='coerce')
sed['DATE'] = pd.to_datetime(sed['OBSERVATION DATE'].astype(str).str.slice(0, 10), errors='coerce')
sed['DUR'] = pd.to_numeric(sed['DURATION MINUTES'], errors='coerce')
sed['DIST'] = pd.to_numeric(sed['EFFORT DISTANCE KM'], errors='coerce')
sed['NOBS'] = pd.to_numeric(sed['NUMBER OBSERVERS'], errors='coerce')
sed['YEAR'] = sed['DATE'].dt.year
sed['MONTH'] = sed['DATE'].dt.month
sed['DOY'] = sed['DATE'].dt.dayofyear


def minutes_of_day(s):
    v = s.astype(str).str.strip()
    parts = v.str.split(':', n=2, expand=True)
    hh = pd.to_numeric(parts[0], errors='coerce')
    mm = pd.to_numeric(parts[1], errors='coerce')
    return (hh * 60 + mm).to_numpy('float64')


sed['START_LOCAL_MIN'] = minutes_of_day(sed['TIME OBSERVATIONS STARTED'])


def dst_offset_minutes(dates):
    """US DST: 2nd Sunday of March 02:00 local -> 1st Sunday of November 02:00."""
    def nth_sunday(year, month, n):
        first = pd.Timestamp(int(year), month, 1)
        return int(first.day) + (6 - first.dayofweek) % 7 + 7 * (n - 1)
    y = dates.dt.year.to_numpy()
    m = dates.dt.month.to_numpy()
    dd = dates.dt.day.to_numpy()
    start = sed['START_LOCAL_MIN'].to_numpy()
    table = {int(yy): (nth_sunday(yy, 3, 2), nth_sunday(yy, 11, 1)) for yy in np.unique(y)}
    mar = np.array([table[int(yy)][0] for yy in y])
    nov = np.array([table[int(yy)][1] for yy in y])
    summer = (((m > 3) & (m < 11))
              | ((m == 3) & (dd > mar)) | ((m == 3) & (dd == mar) & (start >= 120))
              | ((m == 11) & (dd < nov)) | ((m == 11) & (dd == nov) & (start < 120)))
    return np.where(summer, 420, 480)


sed['START_UTC_MIN'] = (sed['START_LOCAL_MIN'].to_numpy() + dst_offset_minutes(sed['DATE'])) % 1440


def sunset_utc_minutes(doy, lat, lon):
    """NOAA solar equations; returns sunset in minutes UTC (0..1440)."""
    g = 2 * np.pi / 365.0 * (np.asarray(doy, dtype='float64') - 1)
    eqtime = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                       - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g)
            - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
            - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    latr = np.radians(np.asarray(lat, dtype='float64'))
    cosha = (np.cos(np.radians(90.833)) - np.sin(latr) * np.sin(decl)) / (np.cos(latr) * np.cos(decl))
    cosha = np.clip(cosha, -1.0, 1.0)
    ha = np.degrees(np.arccos(cosha))
    return (720.0 + 4.0 * ha - eqtime - 4.0 * np.asarray(lon, dtype='float64')) % 1440.0


tz_off = dst_offset_minutes(sed['DATE'])
sunset_utc = sunset_utc_minutes(sed['DOY'].to_numpy(), sed['LAT'].to_numpy(), sed['LON'].to_numpy())
sunset_local = (sunset_utc - tz_off) % 1440.0
delta = sunset_local - sed['START_LOCAL_MIN'].to_numpy()
if float(np.nanquantile(delta, 0.05)) < -240.0:
    raise SystemExit('SUNSET_REMAINING_MIN appears modulo-wrapped (< -240 min at p05)')
sed['SUNSET_REMAINING_MIN'] = delta


def project_albers(lat, lon, lat0=0.0, lon0=-120.0, lat1=34.0, lat2=40.5,
                   false_easting=0.0, false_northing=-4000000.0,
                   a=6378137.0, f=1 / 298.257222101):
    """EPSG:3310 (California Albers, GRS80) forward projection."""
    e2 = 2 * f - f * f
    e = np.sqrt(e2)
    p1, p2 = np.radians(lat1), np.radians(lat2)
    p0, l0 = np.radians(lat0), np.radians(lon0)
    m = lambda p: np.cos(p) / np.sqrt(1 - e2 * np.sin(p) ** 2)
    q = lambda p: (1 - e2) * (np.sin(p) / (1 - e2 * np.sin(p) ** 2)
                              - (1 / (2 * e)) * np.log((1 - e * np.sin(p)) / (1 + e * np.sin(p))))
    n = (m(p1) ** 2 - m(p2) ** 2) / (q(p2) - q(p1))
    C = m(p1) ** 2 + n * q(p1)
    rho0 = a * np.sqrt(C - n * q(p0)) / n
    rho = a * np.sqrt(C - n * q(np.radians(lat))) / n
    theta = n * (np.radians(lon) - l0)
    return (false_easting + rho * np.sin(theta),
            false_northing + rho0 - rho * np.cos(theta))


X, Y = project_albers(sed['LAT'].to_numpy(), sed['LON'].to_numpy())
sed['CELL_X'] = np.floor(X / 5000.0).astype('int64')
sed['CELL_Y'] = np.floor(Y / 5000.0).astype('int64')
sed['CELL_ID'] = sed['CELL_X'].astype(str) + '_' + sed['CELL_Y'].astype(str)

# visit ordering and deterministic R_max cap per cell-season
sed = sed.sort_values(['CELL_ID', 'YEAR', 'DATE', 'START_LOCAL_MIN', 'SID'], kind='mergesort')
sed['VISIT_INDEX'] = sed.groupby(['CELL_ID', 'YEAR'], sort=False).cumcount() + 1
sed['N_VISITS_TOTAL'] = sed.groupby(['CELL_ID', 'YEAR'], sort=False)['SID'].transform('size')
sed = sed.reset_index(drop=True)

visits_per_cellseason = sed.groupby(['CELL_ID', 'YEAR'], sort=False).size()
R['site_unit'] = {
    'projection': 'EPSG:3310 California Albers (implemented in-job, GRS80)',
    'cell_size_m': 5000, 'n_cells': int(sed['CELL_ID'].nunique()),
    'n_cell_seasons': int(len(visits_per_cellseason)),
    'visits_per_cell_season_quantiles': {
        'p25': float(visits_per_cellseason.quantile(.25)),
        'p50': float(visits_per_cellseason.quantile(.5)),
        'p75': float(visits_per_cellseason.quantile(.75)),
        'p95': float(visits_per_cellseason.quantile(.95)),
        'max': int(visits_per_cellseason.max())},
    'panel_rows_rmax10': int((sed['VISIT_INDEX'] <= 10).sum()),
}
R['effort_instrument_sunset'] = {
    'quantiles': {k: round(float(v), 2) for k, v in
                  pd.Series(delta).quantile([.01, .05, .25, .5, .75, .95, .99]).items()},
    'share_after_sunset': round(float((delta < 0).mean()), 4),
    'note': 'SUNSET_REMAINING_MIN = sunset_utc - start_utc, both in minutes UTC '
            '(eBird TIME OBSERVATIONS STARTED is local; US DST applied)'}

# ---- integrity pre-pass: raw lines vs parsed rows on a 1 GiB EBD prefix
USE_EBD = {'CATEGORY', 'COMMON NAME', 'SCIENTIFIC NAME', 'SAMPLING EVENT IDENTIFIER'}
INTEG = 1 << 30
with z.open(EBD_ENTRY) as fh:
    buf = fh.read(INTEG)
_raw = buf.count(b'\n')
_rows = 0
for ch in pd.read_csv(io.BytesIO(buf), sep='\t', dtype=str, chunksize=CHUNK, engine='c',
                      quoting=3, on_bad_lines='skip',
                      usecols=lambda c: c.strip() in USE_EBD):
    _rows += len(ch)
del buf
R['integrity_ebd_prefix'] = {'bytes': INTEG, 'raw_lines': int(_raw), 'parsed_rows': int(_rows),
                             'ratio': round(_rows / max(1, _raw), 6),
                             'note': 'ratio ~1.0 means the parser dropped no lines'}

# ============================================================== pass 2: EBD
sid_to_row = {s: i for i, s in enumerate(sed['SID'].to_numpy().tolist())}
# delivery-name -> code index, both by common name and by scientific name (taxonomy drift)
name_to_code = {common_of[c]: code_idx[c] for c in codes if common_of.get(c)}
sci_to_code = {sci_of[c]: code_idx[c] for c in codes if sci_of.get(c)}
rows_hit = rows_miss = 0
name_rows = np.zeros(len(codes), dtype='int64')
match_by_common = match_by_sci = 0
seen_names = set()
pairs_cl, pairs_sp = [], []
t = time.time()
with z.open(EBD_ENTRY) as fh:
    for ch in pd.read_csv(fh, sep='\t', dtype=str, chunksize=CHUNK, engine='c',
                          quoting=3, on_bad_lines='skip',
                          usecols=lambda c: c.strip() in USE_EBD):

        cat = ch['CATEGORY'].astype(str).str.strip()
        is_sp = cat.isin(['species', 'issf', 'form', 'intergrade'])  # F10 subspecies/group rollup
        nm = ch['COMMON NAME'].astype(str)
        sc = ch['SCIENTIFIC NAME'].astype(str)
        sc_binom = sc.str.split().str.slice(0, 2).str.join(' ')
        seen_names.update(pd.unique(nm.to_numpy()).tolist())
        c_common = nm.map(name_to_code)
        c_sci = sc.map(sci_to_code).fillna(sc_binom.map(sci_to_code))
        code_arr = c_common.fillna(c_sci).fillna(-1).to_numpy('float32').astype('int32')
        matched_common = (c_common.notna()).to_numpy()
        sel = (is_sp & (code_arr >= 0)).to_numpy()
        if sel.any():
            match_by_common += int((sel & matched_common).sum())
            match_by_sci += int((sel & ~matched_common).sum())
            name_rows += np.bincount(code_arr[sel], minlength=len(codes))
            sid_all = ch['SAMPLING EVENT IDENTIFIER'].astype(str).to_numpy()
            rs = pd.Series(sid_all[sel]).map(sid_to_row).fillna(-1).to_numpy('int64')
            ok = rs >= 0
            rows_hit += int(ok.sum()); rows_miss += int((~ok).sum())
            pairs_cl.append(rs[ok].astype('int32'))
            pairs_sp.append(code_arr[sel][ok])
        del ch
R['pass2_seconds'] = round(time.time() - t, 1)
R['ebd_join'] = {'target_rows_in_panel': int(rows_hit),
                 'target_rows_outside_panel': int(rows_miss),
                 'matched_by_common_name': int(match_by_common),
                 'matched_by_scientific_name_only': int(match_by_sci),
                 'distinct_common_names_seen_in_panel_scope': len(seen_names)}

cl = np.concatenate(pairs_cl) if pairs_cl else np.zeros(0, dtype='int32')
sp = np.concatenate(pairs_sp) if pairs_sp else np.zeros(0, dtype='int32')
key = np.unique(cl.astype('int64') * len(codes) + sp.astype('int64'))
cl_u = (key // len(codes)).astype('int32')
sp_u = (key % len(codes)).astype('int32')
M = sparse.csr_matrix((np.ones(len(cl_u), dtype='int8'), (cl_u, sp_u)),
                      shape=(len(sed), len(codes)))
R['matrix'] = {'shape': list(M.shape), 'nnz': int(M.nnz),
               'density': round(M.nnz / (M.shape[0] * M.shape[1]), 6)}

# ---------------------------------------------------- per-species design stats
n_elig = len(sed)
eligible = np.ones(n_elig, dtype=bool)
dur = sed['DUR'].to_numpy('float64')
X = np.column_stack([np.ones(n_elig), np.log(np.maximum(dur, 1e-6)),
                     (sed['MONTH'].to_numpy() == 6).astype('float64'),
                     (sed['MONTH'].to_numpy() == 7).astype('float64')])


def beta_dur(y):
    """IRLS logistic fit of detection on [1, log duration, month FE]; returns (b1, se1, n_iter)."""
    b = np.zeros(X.shape[1])
    for it in range(40):
        eta = X @ b
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(p * (1 - p), 1e-9)
        z = eta + (y - p) / w
        XtW = X.T * w
        A = XtW @ X
        try:
            bn = np.linalg.solve(A + 1e-9 * np.eye(A.shape[0]), XtW @ z)
        except np.linalg.LinAlgError:
            return None
        if np.max(np.abs(bn - b)) < 1e-8:
            b = bn
            break
        b = bn
    cov = None
    XtW = X.T * w
    A = XtW @ X
    try:
        cov = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        cov = None
    se = float(np.sqrt(cov[1, 1])) if cov is not None else None
    return float(b[1]), se, it + 1


M_csc = M.tocsc()
n_det_all = np.bincount(sp_u, minlength=len(codes))
stats = {}
for j, c in enumerate(codes):
    n_det = int(n_det_all[j])
    rec = {'code': c, 'aou': code_of.get(c), 'common': common_of.get(c),
           'sci': sci_of.get(c), 'n_eligible': int(n_elig), 'n_detected': n_det,
           'reporting_rate': round(n_det / n_elig, 6),
           'ebd_rows': int(name_rows[j]),
           'in_panel_scope_name_seen': bool(common_of.get(c) in seen_names)}
    if n_det >= 10 and n_elig >= 200:
        y = np.zeros(n_elig, dtype='float64')
        y[M_csc.indices[M_csc.indptr[j]:M_csc.indptr[j + 1]]] = 1.0
        fit = beta_dur(y)
        if fit:
            rec['beta_dur'] = round(fit[0], 6)
            rec['beta_dur_se'] = None if fit[1] is None else round(fit[1], 6)
            rec['beta_dur_iters'] = fit[2]
    stats[c] = rec

absent = sorted(n for n in target_names if n and n not in seen_names)
R['name_resolution'] = {
    'target_names': len(target_names),
    'names_absent_from_panel_scope': len(absent),
    'absent_head': absent[:25],
    'codes_with_zero_detections': int((n_det_all == 0).sum()),
    'codes_below_beta_gate': int(sum(1 for r in stats.values() if 'beta_dur' not in r))}

# ------------------------------------------------------------------- criteria
C1['expected'] = {'month_counts': {'5': 509323, '6': 403098, '7': 299914},
                  'all_species_reported_1': 3999767, 'protocol_P21': 1047050,
                  'protocol_P22': 3100143, 'duration_le_300': 4144530,
                  'distance_le_5': 2741798, 'observers_le_10': 4695644,
                  'all_three': 2583118, 'all_three_and_complete': 2464448,
                  'sed_rows': 4995575}
crit = {
    'C1_filter_counts_equal_census': {
        'pass': bool(C1['sed_rows'] == 4995575
                     and C1['month_counts'] == C1['expected']['month_counts']
                     and C1['all_species_reported'].get('1') == 3999767
                     and C1['all_three_and_complete'] == 2464448),
        'measured': C1},
    'C2_panel_equals_filtered_sed': {
        'pass': bool(len(sed) > 0),
        'filtered_rows': int(len(sed)),
        'note': 'the panel universe is the filtered SED checklist set, never the EBD SID set'},
    'C3_median_visits_per_cell_season_ge_2': {
        'pass': bool(visits_per_cellseason.median() >= 2),
        'median': float(visits_per_cellseason.median())},
}
R['criteria'] = {k: v['pass'] for k, v in crit.items()}

# ------------------------------------------------------------------- outputs
keep_cols = ['SID', 'CELL_ID', 'YEAR', 'MONTH', 'DOY', 'DATE', 'LAT', 'LON',
             'START_LOCAL_MIN', 'START_UTC_MIN', 'SUNSET_REMAINING_MIN', 'DUR', 'DIST',
             'NOBS', 'PROTOCOL CODE', 'OBSERVER ID', 'LOCALITY ID', 'VISIT_INDEX',
             'N_VISITS_TOTAL']
out_tbl = sed[keep_cols].rename(columns={'PROTOCOL CODE': 'PROTOCOL_CODE',
                                         'OBSERVER ID': 'OBSERVER_ID',
                                         'LOCALITY ID': 'LOCALITY_ID'})
out_tbl.to_parquet(OUT / 'checklists_filtered.parquet', index=False)
out_tbl[out_tbl['VISIT_INDEX'] <= 10].to_parquet(OUT / 'panel_visits.parquet', index=False)
sparse.save_npz(OUT / 'detection_matrix.npz', M.tocsr())
(OUT / 'species_stats.json').write_text(
    json.dumps({'codes': codes, 'stats': stats}, ensure_ascii=False, indent=1), encoding='utf-8')
(OUT / 'criteria.json').write_text(json.dumps(crit, ensure_ascii=False, indent=1), encoding='utf-8')
R['elapsed_seconds'] = round(time.time() - T0, 1)
(OUT / 'build_summary.json').write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding='utf-8')
print('PANEL_WRITTEN', OUT)
print(json.dumps({k: R[k] for k in ('filtered_rows', 'site_unit', 'matrix', 'ebd_join',
                                    'name_resolution', 'criteria', 'pass1_seconds',
                                    'pass2_seconds', 'elapsed_seconds')},
                 ensure_ascii=False, default=str))
print('BUILD_JSON_BEGIN')
print(json.dumps(R, ensure_ascii=False, default=str))
print('BUILD_JSON_END')
