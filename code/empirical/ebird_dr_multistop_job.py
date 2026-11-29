#!/usr/bin/env python3
"""Within-Season Multi-Visit Offset-Calibrated Logistic Sieve IV-DR Empirical Pipeline
on the 2010-2019 California eBird + North American Breeding Bird Survey (BBS) Panel.

Methodological design:
  1. Within-Morning Spatial Replicate Visits (100% Direct Main-Text Eq. (4) & Theorem 4):
     - Uses same-morning sequential 3-minute, 400 m-radius (0.503 km^2) BBS point-count stops
       along each single-route California 5x5 km roadside cell (N_dom = 1,940 annual cell-years;
       1,266 surveyed route-years over 2010-2019).
     - Default k=2 specification pairs interleaved odd stops {1, 3} and even stops {2, 4} over
       the initial 2.41 km segment inside each 5x5 km cell (two spatially disjoint 6-minute,
       1.005 km^2 sub-transects surveyed within ~12 minutes on the same morning, balancing both
       microhabitat gradients and early-morning vocalisation trends). Also supports single-stop
       (1;2), 800 m-buffered (1;3), k=3 (1;2;3), and 6-stop (1,3,5;2,4,6) designs via CLI.
     - Eliminates cross-year pairing, Markov turnover adjustments, hidden Markov models,
       scaled-logit directional links, Assumption S3, and Proposition 3 completely.
  2. Complete 5-Block Cell-Clustered Stacked M-Estimation Variance Propagation (Algorithm 1):
     - Propagates exact cell-clustered influence functions across all first-stage nuisance blocks
       (replicate-visit conditional detections th_1..th_k, annual survey inclusion th_rho,
       non-route physical capsule area ratio c_phys, and 12-covariate opportunistic working IV
       fit beta_IV in both pseudo-outcomes and the fold-averaged nonlinear support-aligned offset)
       together with the second-stage sieve score across all G = 7,349 California grid cells,
       verified to r = 0.99999998 against central finite differences over cell weights.
     - Applies the shrinking probability bounds in Supplementary Eq. (eq:shrinking-overlap) and
       enforces full Stage-1 and Stage-2 interior regularity in Step 3 of Algorithm 1.
  3. Leak-Free Temporal Hold-Out Validation & Symmetric Comparator Suite:
     - Screens candidate species strictly on the 6 training years {2010,2011,2014,2015,2018,2019}
       with zero peeking at held-out validation years {2012,2013,2016,2017}.
     - Evaluates held-out Bernoulli log-loss and Brier score across all 1,074 replicate visits
       (537 route-years x 2 replicates across 178 active route cells; plus external Stops 5-6)
       using leak-free training-year out-of-fold conditional detection probabilities, alongside
       disjoint single-season static MacKenzie et al. (2002) repeat-visit reference surfaces
       across all 178 held-out route cells.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

try:
    import pyarrow as _pa
    _pa.set_cpu_count(1)
    _pa.set_io_thread_count(1)
except Exception:
    pass

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import expit, log_expit, log_ndtr
from scipy.stats import chi2, spearmanr

CRIT_CHI2_4 = float(chi2.ppf(0.95, df=4))
C_LAM = 0.5
C_GS_L2 = 50.0
M_BOUND = 12.0
ALL_YEARS = np.arange(2010, 2020, dtype=int)
T_ALL = len(ALL_YEARS)
R_BBS_KM = 0.40
AREA_BBS_KM2 = float(np.pi * (R_BBS_KM ** 2))  # 0.502655 km^2 single-stop 400 m circle

DEFAULT_18_SPECIES = [
    ("hooori", "a", "Hooded Oriole"),
    ("caster1", "a", "Caspian Tern"),
    ("annhum", "a", "Anna's Hummingbird"),
    ("blkpho", "a", "Black Phoebe"),
    ("forter", "a", "Forster's Tern"),
    ("whhwoo", "a", "White-headed Woodpecker"),
    ("canwre", "b", "Canyon Wren"),
    ("bushti", "b", "Bushtit"),
    ("towsol", "b", "Townsend's Solitaire"),
    ("brncre", "b", "Brown Creeper"),
    ("nrwswa", "b", "Northern Rough-winged Swallow"),
    ("amedip", "b", "American Dipper"),
    ("moudov", "c", "Mourning Dove"),
    ("amecro", "c", "American Crow"),
    ("sonspa", "c", "Song Sparrow"),
    ("brespa", "c", "Brewer's Sparrow"),
    ("normoc", "c", "Northern Mockingbird"),
    ("amerob", "c", "American Robin"),
]


def parse_stop_groups(spec: str) -> list[list[int]]:
    """Parse stop-group specification such as '1,3;2,4' or '1;2' or '1;2;3'."""
    groups = []
    for part in spec.split(";"):
        part = part.strip()
        if not part:
            continue
        grp = [int(x.strip()) for x in part.split(",") if x.strip()]
        if grp:
            groups.append(grp)
    if len(groups) < 2:
        raise ValueError(f"Expected >=2 replicate visit groups separated by ';', got {spec!r}")
    return groups


def default_data_root() -> Path:
    for env_k in ("EBIRD_DRIVE_ROOT", "ECOLOGY_PROJECT_ROOT"):
        v = os.environ.get(env_k)
        if v and Path(v).exists():
            return Path(v)
    here = Path(__file__).resolve()
    for anc in [here.parent, *here.parents]:
        for _sub in ("ebird_root", "ebird_local"):
            if (anc / _sub / "experiment").is_dir():
                return anc / _sub
        if (anc / "experiment" / "i1_i2" / "ebird_arm").is_dir():
            return anc
    return here.parents[2]


def overlap_floors(n_cells: int, k: int = 2, fixed_floors: tuple[float, float] | None = None) -> tuple[float, float]:
    """Fold-specific shrinking overlap bounds in Supplementary Eq. (eq:shrinking-overlap)."""
    if fixed_floors is not None:
        return float(fixed_floors[0]), float(fixed_floors[1])
    if n_cells < 1 or k < 1:
        raise ValueError("positive training-cell count and repeat count required")
    log_n = np.log(max(2, int(n_cells)))
    return (
        float(0.01 * log_n / (float(n_cells) ** (1.0 / (2.0 * k)))),
        float(0.01 * log_n / np.sqrt(float(n_cells))),
    )


def guard_predictions(raw: np.ndarray, floor: float) -> tuple[np.ndarray, np.ndarray]:
    if not np.all(np.isfinite(raw)):
        raise ValueError("nonfinite probability prediction")
    interior = (raw > floor) & (raw < 1.0 - floor)
    return np.clip(raw, floor, 1.0 - floor), interior


def on_logit_boundary(theta: np.ndarray, floor: float, slope_bound: float = 4.0) -> bool:
    edge = np.log((1.0 - floor) / floor)
    return bool(abs(theta[0]) >= edge - 1e-6 or np.any(np.abs(theta[1:]) >= slope_bound - 1e-6))


def _nth_sunday(year: int, month: int, n: int) -> int:
    first = pd.Timestamp(year=int(year), month=int(month), day=1)
    off = (6 - first.dayofweek) % 7
    return 1 + off + 7 * (n - 1)


def repair_sunset_remaining(df: pd.DataFrame) -> np.ndarray:
    raw = df["SUNSET_REMAINING_MIN"].to_numpy("float64")
    if np.isfinite(raw).any() and float(np.nanmin(raw)) >= -240.0:
        return raw
    if not {"DATE", "DOY", "LAT", "LON", "START_LOCAL_MIN"}.issubset(df.columns):
        return raw
    dates = pd.to_datetime(df["DATE"])
    y = dates.dt.year.to_numpy()
    m = dates.dt.month.to_numpy()
    dd = dates.dt.day.to_numpy()
    start = df["START_LOCAL_MIN"].to_numpy("float64")
    table = {int(yy): (_nth_sunday(yy, 3, 2), _nth_sunday(yy, 11, 1)) for yy in np.unique(y)}
    mar = np.array([table[int(yy)][0] for yy in y])
    nov = np.array([table[int(yy)][1] for yy in y])
    summer = (
        ((m > 3) & (m < 11))
        | ((m == 3) & (dd > mar)) | ((m == 3) & (dd == mar) & (start >= 120))
        | ((m == 11) & (dd < nov)) | ((m == 11) & (dd == nov) & (start < 120))
    )
    tz_off = np.where(summer, 420.0, 480.0)
    doy = df["DOY"].to_numpy("float64")
    lat = df["LAT"].to_numpy("float64")
    lon = df["LON"].to_numpy("float64")
    g_ang = 2.0 * np.pi / 365.0 * (doy - 1.0)
    eqtime = 229.18 * (
        0.000075 + 0.001868 * np.cos(g_ang) - 0.032077 * np.sin(g_ang)
        - 0.014615 * np.cos(2.0 * g_ang) - 0.040849 * np.sin(2.0 * g_ang)
    )
    decl = (
        0.006918 - 0.399912 * np.cos(g_ang) + 0.070257 * np.sin(g_ang)
        - 0.006758 * np.cos(2.0 * g_ang) + 0.000907 * np.sin(2.0 * g_ang)
        - 0.002697 * np.cos(3.0 * g_ang) + 0.00148 * np.sin(3.0 * g_ang)
    )
    latr = np.radians(lat)
    cosha = np.clip(
        (np.cos(np.radians(90.833)) - np.sin(latr) * np.sin(decl))
        / np.maximum(np.cos(latr) * np.cos(decl), 1e-9),
        -1.0, 1.0,
    )
    ha = np.degrees(np.arccos(cosha))
    sunset_utc = (720.0 + 4.0 * ha - eqtime - 4.0 * lon) % 1440.0
    sunset_local = (sunset_utc - tz_off) % 1440.0
    return sunset_local - start


def extract_clean_elev(sub: pd.DataFrame) -> tuple[np.ndarray, str]:
    if "elev_mean_m" in sub.columns:
        em = sub["elev_mean_m"].to_numpy("float64")
        if len(np.unique(em[np.isfinite(em)])) > 200 or "elev_centroid_m" not in sub.columns:
            return em, "elev_mean_m"
    if "elev_centroid_m" in sub.columns:
        return sub["elev_centroid_m"].to_numpy("float64"), "elev_centroid_m_fallback"
    raise RuntimeError("neither valid elev_mean_m nor elev_centroid_m found in site covariates")


def fit_logit_pen(
    X: np.ndarray,
    y: np.ndarray,
    l2: float = 0.5,
    l2_int: float = 0.0,
    lo_b0: float = -8.0,
    w_obs: np.ndarray | None = None,
    hi_b0: float = 6.0,
    slope_bound: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Damped projected-Newton penalized logistic regression returning (th, active_set_invH)."""
    n, k = X.shape
    if n == 0:
        return np.zeros(k), np.zeros((k, k))
    w = np.ones(n, dtype="float64") if w_obs is None else w_obs.astype("float64")
    W = max(float(np.sum(w)), 1e-12)
    pen = np.array([l2_int] + [l2] * (k - 1), dtype="float64") / float(n)
    lo = np.array([lo_b0] + [-slope_bound] * (k - 1), dtype="float64")
    hi = np.array([hi_b0] + [slope_bound] * (k - 1), dtype="float64")
    th = np.clip(np.zeros(k), lo, hi)

    def loss_grad(t: np.ndarray):
        eta = X @ t
        ll = float(np.sum(w * (y * log_expit(eta) + (1.0 - y) * log_expit(-eta))) / W)
        loss = -ll + 0.5 * float(np.sum(pen * (t ** 2)))
        p = expit(eta)
        grad = -(X.T @ (w * (y - p))) / W + pen * t
        return loss, grad, p

    for _ in range(55):
        cur, grad, p = loss_grad(th)
        pg = np.where((th <= lo + 1e-8) & (grad > 0), 0.0, np.where((th >= hi - 1e-8) & (grad < 0), 0.0, grad))
        if float(np.max(np.abs(pg))) < 1e-12:
            break
        free = ~(((th <= lo + 1e-8) & (grad > 0)) | ((th >= hi - 1e-8) & (grad < 0)))
        step = np.zeros(k)
        if free.any():
            f = np.where(free)[0]
            H_ff = (X[:, f].T * (w * p * (1.0 - p))) @ X[:, f] / W + np.diag(pen[f] + 1e-10)
            step[f] = np.linalg.solve(H_ff, grad[f])
        al = 1.0
        accepted = False
        while al >= 1e-7:
            cand = np.clip(th - al * step, lo, hi)
            closs, _, _ = loss_grad(cand)
            if closs <= cur - 1e-4 * float(grad @ (th - cand)):
                th = cand
                accepted = True
                break
            al *= 0.5
        if not accepted:
            break

    _, grad, p = loss_grad(th)
    free = ~(((th <= lo + 1e-6) & (grad > 0)) | ((th >= hi - 1e-6) & (grad < 0)))
    invH = np.zeros((k, k), dtype="float64")
    if free.any():
        f = np.where(free)[0]
        H_ff = (X[:, f].T * (w * p * (1.0 - p))) @ X[:, f] / W + np.diag(pen[f])
        invH[np.ix_(f, f)] = np.linalg.inv(H_ff + 1e-11 * np.eye(len(f)))
    return th, invH


def fit_kvisit_companion_arms(
    X_det: np.ndarray,
    A_tr: np.ndarray,
    Y_tr_mat: np.ndarray,
    w_tr: np.ndarray | None = None,
    l2: float = 15.0,
    l2_int: float = 1.0,
    *,
    p_floor: float,
    min_codet_slope: int = 2,
) -> list[dict]:
    """Fit all k within-morning companion detection regressions P(Y_r=1 | D_{-r}=1, A=1, X)
    under main-text Algorithm 1 Step 1(b).
    """
    k_vis = Y_tr_mat.shape[1]
    d_cov = X_det.shape[1]
    lo_b0 = float(np.log(p_floor / (1.0 - p_floor)))
    arms = []
    for r in range(k_vis):
        other_pos = np.max(np.delete(Y_tr_mat, r, axis=1), axis=1) > 0
        m_r = (A_tr > 0) & other_pos
        y_sub = Y_tr_mat[m_r, r]
        X_sub = X_det[m_r]
        w_sub = None if w_tr is None else w_tr[m_r]
        n_pos = int(np.sum(y_sub > 0))
        sparse_fb = bool(n_pos < min_codet_slope and d_cov > 1)
        if len(y_sub) == 0:
            th = np.zeros(d_cov, dtype="float64")
            invH = np.zeros((d_cov, d_cov), dtype="float64")
            sparse_fb = True
        elif sparse_fb:
            t0, ih0 = fit_logit_pen(X_sub[:, :1], y_sub, l2=l2, l2_int=l2_int, lo_b0=lo_b0, w_obs=w_sub, hi_b0=-lo_b0)
            th = np.zeros(d_cov, dtype="float64")
            th[0] = t0[0]
            invH = np.zeros((d_cov, d_cov), dtype="float64")
            invH[0, 0] = ih0[0, 0]
        else:
            th, invH = fit_logit_pen(X_sub, y_sub, l2=l2, l2_int=l2_int, lo_b0=lo_b0, w_obs=w_sub, hi_b0=-lo_b0)
        arms.append(dict(
            r=r,
            th=th,
            invH=invH,
            mask_tr=m_r,
            n_support=int(m_r.sum()),
            n_codet=n_pos,
            sparse_codet_fallback=sparse_fb,
            fit_boundary=on_logit_boundary(th, p_floor),
            l2=l2,
            l2_int=l2_int,
        ))
    return arms


def eval_kvisit_pseudo_and_derivs(
    A_te: np.ndarray,
    Y_te_mat: np.ndarray,
    p_raw_mat: np.ndarray,
    p_floor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact main-text Eq. (4) k-visit inclusion-exclusion score:
      H = A * (1 - prod_{r=1}^k (1 - Y_r / p_r))
    and exact partial derivatives dH / d(eta_r) for M-estimation variance propagation.
    """
    n_te, k_vis = Y_te_mat.shape
    p_clip_mat = np.empty_like(p_raw_mat)
    in_mat = np.empty(p_raw_mat.shape, dtype=bool)
    for r in range(k_vis):
        p_clip_mat[:, r], in_mat[:, r] = guard_predictions(p_raw_mat[:, r], p_floor)

    factors = 1.0 - Y_te_mat / p_clip_mat
    prod_all = np.prod(factors, axis=1)
    H_te = A_te * (1.0 - prod_all)

    dH_deta = np.zeros((n_te, k_vis), dtype="float64")
    for r in range(k_vis):
        dp_r = p_raw_mat[:, r] * (1.0 - p_raw_mat[:, r]) * in_mat[:, r]
        prod_other = np.prod(np.delete(factors, r, axis=1), axis=1)
        dH_deta[:, r] = -A_te * (dp_r / (p_clip_mat[:, r] ** 2)) * Y_te_mat[:, r] * prod_other
    return H_te, p_clip_mat, in_mat, dH_deta


def _fit_so_warmstart(B_s: np.ndarray, D_v: np.ndarray, vr_s: np.ndarray, y_v: np.ndarray, w_sel: np.ndarray | None = None, maxiter: int = 120):
    ns, kb = B_s.shape
    kd = D_v.shape[1]
    ws = np.ones(ns, dtype="float64") if w_sel is None else w_sel.astype("float64")
    Ws = max(float(np.sum(ws)), 1.0)
    Hs = np.bincount(vr_s, weights=y_v, minlength=ns) > 0

    def fg(theta: np.ndarray):
        h = B_s @ theta[:kb]
        pp = expit(h)
        ld = D_v @ theta[kb:]
        p = expit(ld)
        ly = np.bincount(vr_s, weights=y_v * log_expit(ld) + (1.0 - y_v) * log_expit(-ld), minlength=ns)
        l1 = log_expit(h) + ly
        l0 = np.where(Hs, -np.inf, log_expit(-h))
        ll = np.logaddexp(l1, l0)
        post = np.exp(l1 - ll)
        g_B = B_s.T @ (ws * (post - pp))
        g_D = D_v.T @ ((ws * post)[vr_s] * (y_v - p))
        return -float(np.sum(ws * ll)) / Ws, -np.concatenate((g_B, g_D)) / Ws

    init = np.zeros(kb + kd)
    if kd >= 1:
        init[kb] = -0.5
    if kd >= 2:
        init[kb + kd - 1] = 0.7
    det_bounds = (
        [(-10.0, 10.0)] + [(-5.0, 5.0)] * max(kd - 2, 0) + ([(0.001, 4.0)] if kd >= 2 else [])
        if kd >= 1 else []
    )
    bounds = [(-10.0, 10.0)] * kb + det_bounds
    r = minimize(fg, init, jac=True, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=maxiter, ftol=1e-10, gtol=1e-7))
    return r.x[:kb], r.x[kb:]


def _fit_base_iv_fold(
    fdat: dict,
    y_v: np.ndarray,
    nC_all: int,
    w_cell: np.ndarray | None = None,
    compute_cell_infl: bool = True,
    return_iv_shifts: bool = False,
    return_full_th: bool = False,
    warm_th: np.ndarray | None = None,
    need_sop: bool = True,
    gs_lo: float = -6.0,
    gs_l2_extra: float = C_GS_L2,
    right_truncate_300: bool = False,
):
    """Out-of-fold opportunistic IV working model on non-route rows (A_i = 0) with exact Louis (1982)
    observed-information Hessian and explicit 39-parameter interiority audit (`iv_boundary_hit`).
    """
    B_m, Q_m, s = fdat["B"], fdat["Q_r60"], fdat["s"]
    vr, E_v, D_v, T_v = fdat["vr"], fdat["E_r60_v"], fdat["D_v"], fdat["T_v"]
    m_row, has_m = fdat["m_row"], fdat["has_m"]
    row_cells = fdat["row_cells"]
    sel_cells = fdat["sel_cells"]
    n = len(B_m)
    w_r = np.ones(n, dtype="float64") if w_cell is None else w_cell[row_cells].astype("float64")
    w_s = np.ones(len(sel_cells), dtype="float64") if w_cell is None else w_cell[sel_cells].astype("float64")
    W_r = max(float(np.sum(w_r)), 1.0)
    lam_opp = 0.5 / float(n)

    H_f = np.bincount(vr, weights=y_v, minlength=n) > 0
    kb, ka, ke, kd = B_m.shape[1], Q_m.shape[1], E_v.shape[1], D_v.shape[1]
    iB = slice(0, kb)
    iA = slice(kb, kb + ka)
    igs = kb + ka
    iE = slice(igs + 1, igs + 1 + ke)
    ige = iE.stop
    isig = ige + 1
    iD = slice(isig + 1, isig + 1 + kd)
    npar = iD.stop

    if warm_th is not None and (not need_sop):
        b_ws, d_ws = np.zeros(kb), np.zeros(kd)
    else:
        b_ws, d_ws = _fit_so_warmstart(fdat["B_sel"], fdat["D_sel_v"], fdat["vr_sel"], y_v, w_sel=w_s, maxiter=105)

    pen_vec = np.full(npar, lam_opp, dtype="float64")
    pen_vec[igs] += gs_l2_extra / float(n)

    def eval_iv_obj(theta: np.ndarray, need_hess: bool = False):
        h = B_m @ theta[iB]
        psi = expit(h)
        al = Q_m @ theta[iA]
        pi0 = expit(al)
        pi1 = expit(al + theta[igs])
        sel0 = s * log_expit(al) + (1.0 - s) * log_expit(-al)
        sel1 = s * log_expit(al + theta[igs]) + (1.0 - s) * log_expit(-al - theta[igs])

        mu = E_v @ theta[iE]
        ge = theta[ige]
        sig = float(np.exp(theta[isig]))
        sig2 = sig * sig
        r0 = T_v - mu
        r1 = r0 - ge
        c = theta[isig] + 0.5 * np.log(2.0 * np.pi)
        S1_0 = np.bincount(vr, weights=r0, minlength=n)
        S2_0 = np.bincount(vr, weights=r0 ** 2, minlength=n)
        S2_1 = S2_0 - 2.0 * ge * S1_0 + m_row * (ge ** 2)
        ef0 = np.where(has_m, -m_row * c - 0.5 * S2_0 / sig2, 0.0)
        ef1 = np.where(has_m, -m_row * c - 0.5 * S2_1 / sig2, 0.0)
        if right_truncate_300:
            t_max = float(np.log(300.0))
            u0_tr = (t_max - mu) / sig
            u1_tr = (t_max - mu - ge) / sig
            lc0_v = log_ndtr(u0_tr)
            lc1_v = log_ndtr(u1_tr)
            ef0 = ef0 - np.bincount(vr, weights=lc0_v, minlength=n)
            ef1 = ef1 - np.bincount(vr, weights=lc1_v, minlength=n)
            lam0_tr = np.exp(-0.5 * (u0_tr ** 2) - 0.5 * np.log(2.0 * np.pi) - lc0_v)
            lam1_tr = np.exp(-0.5 * (u1_tr ** 2) - 0.5 * np.log(2.0 * np.pi) - lc1_v)

        ld = D_v @ theta[iD]
        p = expit(ld)
        ly = np.bincount(vr, weights=y_v * log_expit(ld) + (1.0 - y_v) * log_expit(-ld), minlength=n)

        l1 = log_expit(h) + sel1 + ef1 + ly
        l0 = np.where(H_f, -np.inf, log_expit(-h) + sel0 + ef0)
        ll = np.logaddexp(l1, l0)
        post = np.exp(l1 - ll)
        post_v = post[vr]
        w_v = w_r[vr]

        gv = np.empty(npar, dtype="float64")
        gv[iB] = B_m.T @ (w_r * (post - psi))
        gv[iA] = Q_m.T @ (w_r * (post * (s - pi1) + (1.0 - post) * (s - pi0)))
        gv[igs] = float((w_r * post * (s - pi1)).sum())
        er_v = (post_v * r1 + (1.0 - post_v) * r0) / sig2
        if right_truncate_300:
            tr_mu_v = (post_v * lam1_tr + (1.0 - post_v) * lam0_tr) / sig
            tr_ge_r = np.bincount(vr, weights=lam1_tr / sig, minlength=n)
            tr_sig_v = post_v * (u1_tr * lam1_tr) + (1.0 - post_v) * (u0_tr * lam0_tr)
            er_v_tot = er_v + tr_mu_v
            gv[iE] = E_v.T @ (w_v * er_v_tot)
            gv[ige] = float((w_r * post * ((S1_0 - m_row * ge) / sig2 + tr_ge_r)).sum())
            gv[isig] = float(
                (w_r * (post * S2_1 + (1.0 - post) * S2_0)).sum() / sig2
                - (w_r * m_row).sum()
                + np.sum(w_v * tr_sig_v)
            )
        else:
            er_v_tot = er_v
            gv[iE] = E_v.T @ (w_v * er_v)
            gv[ige] = float((w_r * post * (S1_0 - m_row * ge)).sum() / sig2)
            gv[isig] = float((w_r * (post * S2_1 + (1.0 - post) * S2_0)).sum() / sig2 - (w_r * m_row).sum())
        gv[iD] = D_v.T @ (w_v * post_v * (y_v - p))

        nll = -float(np.sum(w_r * ll)) / W_r + 0.5 * float(np.sum(pen_vec * (theta ** 2)))
        grad = -gv / W_r + pen_vec * theta
        if not need_hess:
            return nll, grad

        sc_row = np.zeros((n, npar), dtype="float64")
        sc_row[:, iB] = (post - psi)[:, None] * B_m
        sc_row[:, iA] = (post * (s - pi1) + (1.0 - post) * (s - pi0))[:, None] * Q_m
        sc_row[:, igs] = post * (s - pi1)
        for kk in range(ke):
            sc_row[:, iE.start + kk] = np.bincount(vr, weights=er_v_tot * E_v[:, kk], minlength=n)
        if right_truncate_300:
            sc_row[:, ige] = post * ((S1_0 - m_row * ge) / sig2 + tr_ge_r)
            sc_row[:, isig] = (
                (post * S2_1 + (1.0 - post) * S2_0) / sig2
                - m_row
                + np.bincount(vr, weights=tr_sig_v, minlength=n)
            )
        else:
            sc_row[:, ige] = post * (S1_0 - m_row * ge) / sig2
            sc_row[:, isig] = (post * S2_1 + (1.0 - post) * S2_0) / sig2 - m_row
        res_det_v = post_v * (y_v - p)
        for kk in range(kd):
            sc_row[:, iD.start + kk] = np.bincount(vr, weights=res_det_v * D_v[:, kk], minlength=n)

        dsc = np.zeros((n, npar), dtype="float64")
        dsc[:, iB] = B_m
        dsc[:, iA] = (pi0 - pi1)[:, None] * Q_m
        dsc[:, igs] = s - pi1
        if right_truncate_300:
            dlam_diff_v = (lam1_tr - lam0_tr) / sig
            for kk in range(ke):
                dsc[:, iE.start + kk] = np.bincount(vr, weights=(-(ge / sig2) + dlam_diff_v) * E_v[:, kk], minlength=n)
            dsc[:, ige] = (S1_0 - m_row * ge) / sig2 + tr_ge_r
            dsc[:, isig] = (S2_1 - S2_0) / sig2 + np.bincount(vr, weights=u1_tr * lam1_tr - u0_tr * lam0_tr, minlength=n)
        else:
            for kk in range(ke):
                dsc[:, iE.start + kk] = -(ge / sig2) * np.bincount(vr, weights=E_v[:, kk], minlength=n)
            dsc[:, ige] = (S1_0 - m_row * ge) / sig2
            dsc[:, isig] = (S2_1 - S2_0) / sig2
        for kk in range(kd):
            dsc[:, iD.start + kk] = np.bincount(vr, weights=-p * D_v[:, kk], minlength=n)

        H_comp = np.zeros((npar, npar), dtype="float64")
        H_comp[iB, iB] = (B_m.T * (w_r * psi * (1.0 - psi))) @ B_m
        w_a0 = w_r * (1.0 - post) * pi0 * (1.0 - pi0)
        w_a1 = w_r * post * pi1 * (1.0 - pi1)
        H_comp[iA, iA] = (Q_m.T * (w_a0 + w_a1)) @ Q_m
        q_gs = Q_m.T @ w_a1
        H_comp[iA, igs] = q_gs
        H_comp[igs, iA] = q_gs
        H_comp[igs, igs] = float(w_a1.sum())
        H_comp[iE, iE] = (E_v.T * (w_v / sig2)) @ E_v
        e_ge = E_v.T @ (w_v * post_v / sig2)
        H_comp[iE, ige] = e_ge
        H_comp[ige, iE] = e_ge
        H_comp[ige, ige] = float((w_r * post * m_row).sum() / sig2)
        e_lsig = 2.0 * (E_v.T @ (w_v * er_v))
        H_comp[iE, isig] = e_lsig
        H_comp[isig, iE] = e_lsig
        ge_lsig = 2.0 * float((w_r * post * (S1_0 - m_row * ge)).sum() / sig2)
        H_comp[ige, isig] = ge_lsig
        H_comp[isig, ige] = ge_lsig
        H_comp[isig, isig] = 2.0 * float((w_r * (post * S2_1 + (1.0 - post) * S2_0)).sum() / sig2)
        if right_truncate_300:
            b0_tr = lam0_tr * (u0_tr + lam0_tr)
            b1_tr = lam1_tr * (u1_tr + lam1_tr)
            b_mix_v = post_v * b1_tr + (1.0 - post_v) * b0_tr
            H_comp[iE, iE] -= (E_v.T * (w_v * b_mix_v / sig2)) @ E_v
            e_ge_tr = E_v.T @ (w_v * post_v * b1_tr / sig2)
            H_comp[iE, ige] -= e_ge_tr
            H_comp[ige, iE] -= e_ge_tr
            H_comp[ige, ige] -= float(np.sum(w_v * post_v * b1_tr / sig2))
            ms_tr_v = (
                post_v * (-b1_tr * u1_tr + lam1_tr)
                + (1.0 - post_v) * (-b0_tr * u0_tr + lam0_tr)
            ) / sig
            e_lsig_tr = E_v.T @ (w_v * ms_tr_v)
            H_comp[iE, isig] += e_lsig_tr
            H_comp[isig, iE] += e_lsig_tr
            ge_lsig_tr = float(np.sum(w_v * post_v * (-b1_tr * u1_tr + lam1_tr) / sig))
            H_comp[ige, isig] += ge_lsig_tr
            H_comp[isig, ige] += ge_lsig_tr
            ss_tr_v = (
                post_v * (-b1_tr * (u1_tr ** 2) + lam1_tr * u1_tr)
                + (1.0 - post_v) * (-b0_tr * (u0_tr ** 2) + lam0_tr * u0_tr)
            )
            H_comp[isig, isig] += float(np.sum(w_v * ss_tr_v))
        H_comp[iD, iD] = (D_v.T * (w_v * post_v * p * (1.0 - p))) @ D_v

        w_miss = w_r * post * (1.0 - post) * (~H_f)
        H_miss = (dsc.T * w_miss) @ dsc
        H_nll = (H_comp - H_miss) / W_r + np.diag(pen_vec)
        return nll, grad, sc_row, H_nll

    init = np.zeros(npar)
    init[iB] = b_ws
    init[iA] = fdat["alpha_r60"]
    init[iE] = fdat["eta_r60"]
    init[isig] = fdat["lsig_r60"]
    init[iD] = d_ws
    init[igs] = max(0.2, gs_lo + 0.2)
    init[ige] = 0.1
    bounds = [(-10.0, 10.0)] * npar
    bounds[igs] = (gs_lo, 6.0)
    bounds[ige] = (-3.0, 3.0)
    bounds[isig] = (-3.0, 2.0)
    for _jj in range(iD.start + 1, iD.stop - 1):
        bounds[_jj] = (-5.0, 5.0)
    if kd >= 2:
        bounds[iD.stop - 1] = (0.001, 4.0)
    lo_arr = np.array([b[0] for b in bounds], dtype="float64")
    hi_arr = np.array([b[1] for b in bounds], dtype="float64")

    if warm_th is not None and len(warm_th) == npar:
        th_hat = np.clip(warm_th.copy(), lo_arr + 1e-6, hi_arr - 1e-6)
    else:
        start_th = np.clip(init, lo_arr + 1e-5, hi_arr - 1e-5)
        r = minimize(
            lambda th: eval_iv_obj(th, False),
            start_th,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options=dict(maxiter=220, ftol=1e-12, gtol=1e-8),
        )
        th_hat = r.x.copy()

    for _ in range(3 if warm_th is not None else 2):
        cur_v, grad_v, _, H_an = eval_iv_obj(th_hat, True)
        pg = np.where(
            (th_hat <= lo_arr + 1e-7) & (grad_v > 0), 0.0,
            np.where((th_hat >= hi_arr - 1e-7) & (grad_v < 0), 0.0, grad_v),
        )
        if float(np.max(np.abs(pg))) < 1e-11:
            break
        free = ~(((th_hat <= lo_arr + 1e-7) & (grad_v > 0)) | ((th_hat >= hi_arr - 1e-7) & (grad_v < 0)))
        if not free.any():
            break
        f_idx = np.where(free)[0]
        H_ff = 0.5 * (H_an[np.ix_(f_idx, f_idx)] + H_an[np.ix_(f_idx, f_idx)].T)
        try:
            st_f = np.linalg.solve(H_ff + 1e-10 * np.eye(len(f_idx)), grad_v[free])
        except np.linalg.LinAlgError:
            break
        step = np.zeros(npar)
        step[free] = st_f
        al = 1.0
        while al >= 1e-5:
            cand = np.clip(th_hat - al * step, lo_arr, hi_arr)
            if eval_iv_obj(cand, False)[0] <= cur_v - 1e-4 * float(grad_v @ (th_hat - cand)):
                th_hat = cand
                break
            al *= 0.5
        else:
            break

    psi_beta_cell = np.zeros((nC_all, kb), dtype="float64")
    _, grad_hat, sc_row, H_an = eval_iv_obj(th_hat, True)
    iv_boundary_hit = bool(np.any(th_hat <= lo_arr + 1e-5) or np.any(th_hat >= hi_arr - 1e-5))
    free = ~(((th_hat <= lo_arr + 1e-6) & (grad_hat > 0)) | ((th_hat >= hi_arr - 1e-6) & (grad_hat < 0)))
    iv_hess_pd = False
    if free.any():
        f_idx = np.where(free)[0]
        H_ff = 0.5 * (H_an[np.ix_(f_idx, f_idx)] + H_an[np.ix_(f_idx, f_idx)].T)
        eig_min = float(np.min(np.linalg.eigvalsh(H_ff)))
        iv_hess_pd = bool(np.isfinite(eig_min) and eig_min > 1e-9)
        if compute_cell_infl:
            invH_ff = np.linalg.pinv(H_ff + 1e-10 * np.eye(len(f_idx)))
            g_bar_f = sc_row[:, free].mean(axis=0)
            sc_cent_f = (sc_row[:, free] - g_bar_f[None, :]) / float(n)
            cell_sc_f = np.column_stack([
                np.bincount(row_cells, weights=sc_cent_f[:, kk], minlength=nC_all)
                for kk in range(len(f_idx))
            ])
            infl_f = cell_sc_f @ invH_ff.T
            for pos_f, orig_j in enumerate(f_idx):
                if orig_j < kb:
                    psi_beta_cell[:, orig_j] = infl_f[:, pos_f]

    iv_shifts = dict(
        gamma_S=float(th_hat[igs]),
        gamma_E=float(th_hat[ige]),
        sigma=float(np.exp(th_hat[isig])),
        ldist_slope=float(th_hat[iD.stop - 2]) if kd >= 5 else 0.0,
        gs_at_lo=bool(th_hat[igs] <= lo_arr[igs] + 1e-5),
        iv_boundary_hit=iv_boundary_hit,
        iv_hess_pd=iv_hess_pd,
    )
    if return_full_th and return_iv_shifts:
        return th_hat[:kb], b_ws, psi_beta_cell, iv_shifts, th_hat
    if return_full_th:
        return th_hat[:kb], b_ws, psi_beta_cell, th_hat
    if return_iv_shifts:
        return th_hat[:kb], b_ws, psi_beta_cell, iv_shifts
    return th_hat[:kb], b_ws, psi_beta_cell


def point_convert_and_derivs(B_mat: np.ndarray, beta: np.ndarray, c_val: float, k_agg: float | None = None):
    """Map checklist-level logit B_mat @ beta onto reference spatial footprint via c_val."""
    p_chk_raw = expit(B_mat @ beta)
    in_chk = (p_chk_raw > 1e-6) & (p_chk_raw < 1.0 - 1e-6)
    p_chk = np.clip(p_chk_raw, 1e-6, 1.0 - 1e-6)
    if k_agg is None or not np.isfinite(k_agg):
        q_pt = (1.0 - p_chk) ** (1.0 / c_val)
        m_raw = 1.0 - q_pt
        in_pt = (m_raw > 1e-5) & (m_raw < 1.0 - 1e-5)
        m_pt = np.clip(m_raw, 1e-5, 1.0 - 1e-5)
        eta_pt = np.log(m_pt / (1.0 - m_pt))
        act = (in_chk & in_pt).astype("float64")
        dm_dlin = (q_pt * p_chk / c_val) * act
        deta_dlin = dm_dlin / (m_pt * (1.0 - m_pt))
        log_q = np.log(np.maximum(q_pt, 1e-300))
        dm_dc = (q_pt * log_q / c_val) * in_pt.astype("float64")
        deta_dc = dm_dc / (m_pt * (1.0 - m_pt))
        return m_pt, eta_pt, dm_dlin, deta_dlin, dm_dc, deta_dc

    u = (1.0 - p_chk) ** (-1.0 / k_agg) - 1.0
    base = 1.0 + u / c_val
    q_pt = base ** (-k_agg)
    m_raw = 1.0 - q_pt
    in_pt = (m_raw > 1e-5) & (m_raw < 1.0 - 1e-5)
    m_pt = np.clip(m_raw, 1e-5, 1.0 - 1e-5)
    eta_pt = np.log(m_pt / (1.0 - m_pt))
    act = (in_chk & in_pt).astype("float64")
    dm_dlin = (q_pt * p_chk * (u + 1.0) / (base * c_val)) * act
    deta_dlin = dm_dlin / (m_pt * (1.0 - m_pt))
    dm_dc = -(k_agg * q_pt * u / (base * (c_val ** 2))) * in_pt.astype("float64")
    deta_dc = dm_dc / (m_pt * (1.0 - m_pt))
    return m_pt, eta_pt, dm_dlin, deta_dlin, dm_dc, deta_dc


def solve_sieve_clustered(
    Phi: np.ndarray,
    eta_off: np.ndarray,
    y_tilde: np.ndarray,
    row_global_cell: np.ndarray,
    nC_all: int,
    extra_cell_scores_all: np.ndarray | None = None,
    w_cell: np.ndarray | None = None,
    c_lam: float = C_LAM,
    M_bound: float = M_BOUND,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Penalized logistic sieve solver over [-M_bound, M_bound]^K with exact cell-weight derivatives."""
    N, K = Phi.shape
    w_b = np.ones(N, dtype="float64") if w_cell is None else w_cell[row_global_cell].astype("float64")
    W_dom = max(float(np.sum(w_b)), 1.0)
    lam = c_lam / float(max(N, 1))
    delta = np.zeros(K, dtype="float64")

    def loss_and_grad(d: np.ndarray):
        eta = eta_off + Phi @ d
        loss = float(np.sum(w_b * (np.logaddexp(0.0, eta) - y_tilde * eta)) / W_dom + 0.5 * lam * np.sum(d ** 2))
        p = expit(eta)
        unpen_g = (Phi.T @ (w_b * (p - y_tilde))) / W_dom
        pen_g = unpen_g + lam * d
        return loss, pen_g, unpen_g, p

    for _ in range(60):
        cur_loss, grad, _, p = loss_and_grad(delta)
        if float(np.max(np.abs(grad))) < 1e-12:
            break
        H = (Phi.T * (w_b * p * (1.0 - p))) @ Phi / W_dom + lam * np.eye(K)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H + 1e-10 * np.eye(K), grad, rcond=None)[0]
        al = 1.0
        accepted = False
        while al >= 1e-7:
            cand = np.clip(delta - al * step, -M_bound, M_bound)
            cand_loss, _, _, _ = loss_and_grad(cand)
            if cand_loss <= cur_loss - 1e-4 * float(grad @ (delta - cand)):
                delta = cand
                accepted = True
                break
            al *= 0.5
        if not accepted:
            break
        if np.max(np.abs(delta)) >= M_bound - 1e-7:
            _, grad, _, _ = loss_and_grad(delta)
            proj_g = np.where((delta <= -M_bound + 1e-7) & (grad > 0), 0.0, np.where((delta >= M_bound - 1e-7) & (grad < 0), 0.0, grad))
            if float(np.max(np.abs(proj_g))) < 1e-8:
                break

    _, pen_g, unpen_g, psi_hat = loss_and_grad(delta)
    proj_g = np.where((delta <= -M_bound + 1e-7) & (pen_g > 0), 0.0, np.where((delta >= M_bound - 1e-7) & (pen_g < 0), 0.0, pen_g))
    opt_ok = bool(float(np.max(np.abs(proj_g))) < 1e-7)
    boundary_hit = bool(np.max(np.abs(delta)) >= M_bound - 1e-4)
    pen_grad_inf = float(np.max(np.abs(pen_g)))
    unpen_grad_inf = float(np.max(np.abs(unpen_g)))
    interior_root = bool(opt_ok and (not boundary_hit) and (pen_grad_inf < 1e-6))

    wt = w_b * psi_hat * (1.0 - psi_hat)
    Q = (Phi.T * wt) @ Phi / W_dom + lam * np.eye(K)
    Q_inv = np.linalg.inv(Q) if not boundary_hit else np.zeros((K, K))

    s_raw_rows = Phi * ((y_tilde - psi_hat)[:, None])
    s_bar_row = -unpen_g
    cent_rows = (w_b[:, None] * (s_raw_rows - s_bar_row[None, :])) / W_dom
    S_cell = np.column_stack([
        np.bincount(row_global_cell, weights=cent_rows[:, k], minlength=nC_all)
        for k in range(K)
    ])
    if extra_cell_scores_all is not None:
        S_cell = S_cell + extra_cell_scores_all

    info = dict(
        opt_ok=opt_ok,
        boundary_hit=boundary_hit,
        interior_root=interior_root,
        pen_grad_inf=pen_grad_inf,
        unpen_grad_inf=unpen_grad_inf,
        lam=lam,
    )
    return delta, Q_inv, S_cell, info


def solve_ridge_vec(
    Phi: np.ndarray,
    y_tilde: np.ndarray,
    lam_vec: np.ndarray,
    eta_off: np.ndarray | None = None,
    M_bound: float = M_BOUND,
) -> np.ndarray:
    N, K = Phi.shape
    off = np.zeros(N, dtype="float64") if eta_off is None else eta_off
    delta = np.zeros(K, dtype="float64")

    def loss_grad(d: np.ndarray):
        eta = off + Phi @ d
        loss = float(np.mean(np.logaddexp(0.0, eta) - y_tilde * eta) + 0.5 * np.sum(lam_vec * (d ** 2)))
        p = expit(eta)
        ug = (Phi.T @ (p - y_tilde)) / float(N)
        return loss, ug + lam_vec * d, p

    for _ in range(60):
        cl, g_pen, p = loss_grad(delta)
        if float(np.max(np.abs(g_pen))) < 1e-11:
            break
        H = (Phi.T * (p * (1.0 - p))) @ Phi / float(N) + np.diag(lam_vec)
        step = np.linalg.solve(H + 1e-12 * np.eye(K), g_pen)
        al = 1.0
        while al >= 1e-7:
            cand = np.clip(delta - al * step, -M_bound, M_bound)
            if loss_grad(cand)[0] <= cl - 1e-4 * float(g_pen @ (delta - cand)):
                delta = cand
                break
            al *= 0.5
        else:
            break
    return delta


def build_sieve_basis_matrix(B4_cell: np.ndarray, sieve_K: int = 4) -> np.ndarray:
    x1 = B4_cell[:, 1]
    x2 = B4_cell[:, 2]
    one = np.ones_like(x1)
    if sieve_K == 1:
        return one[:, None]
    if sieve_K == 2:
        return np.column_stack([one, x1])
    if sieve_K == 3:
        return np.column_stack([one, x1, x2])
    if sieve_K == 4:
        return B4_cell
    p2_1 = 0.5 * (3.0 * x1 ** 2 - 1.0)
    p2_2 = 0.5 * (3.0 * x2 ** 2 - 1.0)
    if sieve_K == 6:
        return np.column_stack([one, x1, x2, x1 * x2, p2_1, p2_2])
    if sieve_K == 9:
        return np.column_stack([one, x1, x2, x1 * x2, p2_1, p2_2, x1 * p2_2, p2_1 * x2, p2_1 * p2_2])
    raise ValueError(f"Unsupported sieve_K={sieve_K}; expected one of (1, 2, 3, 4, 6, 9).")


def build_12_query_from_phi4(g: dict, Phi4_q: np.ndarray, terrain_only: bool = False) -> np.ndarray:
    x1 = Phi4_q[:, 1]
    x2 = Phi4_q[:, 2]
    z0 = np.zeros_like(x1)
    x1_sq = (x1 ** 2 - g["elev2_mean"]) / g["elev2_std"]
    if terrain_only:
        return np.column_stack([np.ones_like(x1), x1, x1_sq, z0, z0, z0])
    return np.column_stack([np.ones_like(x1), x1, x1_sq, x2, z0, z0, z0, z0, z0, z0, x1 * x2, z0])


def cyclic_cell_folds(route: np.ndarray, latitude: np.ndarray, elevation: np.ndarray, longitude: np.ndarray, n_folds: int) -> np.ndarray:
    """Interleave geographic rank separately within roadside and non-roadside subdomains,
    using continuous cell longitude as a strictly unique deterministic tie-breaker.
    """
    if n_folds < 2:
        raise ValueError("Cross-fitting requires at least two folds.")
    folds = np.empty(len(route), dtype=np.int64)
    latitude_bin = np.round(latitude, 1)
    for domain in (route, ~route):
        cells = np.flatnonzero(domain)
        order = cells[np.lexsort((longitude[cells], elevation[cells], latitude_bin[cells]))]
        folds[order] = np.arange(len(order)) % n_folds
    return folds


def fold_design_moments(g: dict, route: np.ndarray, folds: np.ndarray, n_folds: int) -> dict:
    report = {}
    for name, mask, basis in (("route", route, g["B4_cell"]), ("nonroute", ~route, g["B_cell"])):
        x = basis[mask]
        labels = folds[mask]
        mean = x.mean(axis=0)
        gram = x.T @ x / len(x)
        rows = []
        for j in range(n_folds):
            row = {"fold": j + 1}
            for sample, selected in (("training", labels != j), ("validation", labels == j)):
                part = x[selected]
                entry = {"cells": int(len(part))}
                if len(part):
                    entry["max_abs_mean_gap"] = round(float(np.max(np.abs(part.mean(axis=0) - mean))), 6)
                    entry["max_abs_gram_gap"] = round(float(np.max(np.abs(part.T @ part / len(part) - gram))), 6)
                row[sample] = entry
            rows.append(row)
        report[name] = rows
    return report


def build_panel(
    pdir: Path,
    arm_dir: Path,
    rmax: int = 10,
    terrain_only_iv: bool = False,
    quality_filter_only: bool = False,
    R_meta: dict | None = None,
) -> dict:
    """Load eBird breeding panel, spatial habitat rasters, and multi-stop BBS parquets."""
    tbl = pd.read_parquet(pdir / "checklists_filtered.parquet")
    M = sparse.load_npz(pdir / "detection_matrix.npz").tocsc()
    st = json.loads((pdir / "species_stats.json").read_text(encoding="utf-8"))
    cov_files = sorted(arm_dir.glob("site_covariates_union_*_elevfix2.parquet")) or sorted(arm_dir.glob("site_covariates_union_*.parquet"))
    site = pd.read_parquet(cov_files[-1])
    R_site = cov_files[-1].name

    occ_file = arm_dir / "bbs_anchor" / "bbs_anchor_occasions_2010_2019.parquet"
    stops_file = arm_dir / "bbs_anchor" / "bbs_anchor_stops1_10_2010_2019.parquet"
    if not occ_file.exists() or not stops_file.exists():
        raise FileNotFoundError(f"Missing multi-stop BBS parquets under {arm_dir / 'bbs_anchor'}")
    anchor_occ_raw = pd.read_parquet(occ_file)
    anchor_stops_raw = pd.read_parquet(stops_file)

    run_counts = anchor_occ_raw.groupby(["CELL_ID", "YEAR"]).size()
    multi_route_cells = set(run_counts[run_counts > 1].index.get_level_values(0).unique())
    all_anc_cells = set(anchor_occ_raw["CELL_ID"].unique())
    single_route_cells_set = all_anc_cells - multi_route_cells

    removed_rows = tbl["CELL_ID"].isin(multi_route_cells).to_numpy()
    if removed_rows.any():
        tbl = tbl.loc[~removed_rows].reset_index(drop=True)
        M = M.tocsr()[~removed_rows].tocsc()

    anchor_occ = anchor_occ_raw.loc[~anchor_occ_raw["CELL_ID"].isin(multi_route_cells)].copy()
    anchor_stops = anchor_stops_raw.loc[~anchor_stops_raw["CELL_ID"].isin(multi_route_cells)].copy()
    if quality_filter_only:
        q_ok = anchor_occ["QualityCurrentID"].fillna(1).astype(int) == 1
        valid_cy = set(zip(anchor_occ.loc[q_ok, "CELL_ID"], anchor_occ.loc[q_ok, "YEAR"]))
        anchor_occ = anchor_occ.loc[q_ok].copy()
        anchor_stops = anchor_stops[[(c, int(y)) in valid_cy for c, y in zip(anchor_stops["CELL_ID"], anchor_stops["YEAR"])]].copy()

    site = site.drop_duplicates("CELL_ID").set_index("CELL_ID")
    fill = lambda v: np.where(np.isfinite(v), v, 0.0)
    zsc = lambda v: (fill(v) - fill(v).mean()) / (fill(v).std() + 1e-12)

    cells, cell_pos = np.unique(tbl["CELL_ID"].to_numpy(), return_inverse=True)
    _ac = np.array(sorted(single_route_cells_set), dtype=cells.dtype)
    _extra = np.setdiff1d(_ac, cells)
    if len(_extra):
        cells = np.union1d(cells, _extra)
        cell_pos = np.searchsorted(cells, tbl["CELL_ID"].to_numpy())

    years = np.sort(tbl["YEAR"].unique())
    nY = len(years)
    ypos = pd.Index(years).get_indexer(tbl["YEAR"].to_numpy())
    n_row = len(cells) * nY
    row = cell_pos * nY + ypos

    o = np.argsort(row, kind="stable")
    srows = row[o]
    uniq_r, cnt_r = np.unique(srows, return_counts=True)
    starts = np.concatenate([[0], np.cumsum(cnt_r)[:-1]])
    slot = np.empty(len(row), dtype="int64")
    slot[o] = np.arange(len(srows)) - np.repeat(starts, cnt_r)
    keep = slot < rmax
    vrow, vslot = row[keep], slot[keep]

    sub = site.loc[cells]
    elev_raw, elev_src = extract_clean_elev(sub)
    x_elev = zsc(elev_raw)
    elev2_mean = float(np.mean(x_elev ** 2))
    elev2_std = float(np.std(x_elev ** 2) + 1e-12)
    x_elev2 = (x_elev ** 2 - elev2_mean) / elev2_std
    x_tree = zsc(sub["tree_frac"].to_numpy("float64"))

    built_raw = sub["built_frac"].to_numpy("float64")
    water_raw = sub["water_frac"].to_numpy("float64") + sub["lc90_frac"].to_numpy("float64")
    crop_raw = sub["crop_frac"].to_numpy("float64")
    shrub_raw = sub["shrub_frac"].to_numpy("float64")
    lat_raw = sub["LAT"].to_numpy("float64")
    lon_raw = sub["LON"].to_numpy("float64")

    x_built = zsc(np.log1p(20.0 * np.maximum(fill(built_raw), 0.0)))
    x_water = zsc(np.log1p(20.0 * np.maximum(fill(water_raw), 0.0)))
    x_crop = zsc(np.log1p(10.0 * np.maximum(fill(crop_raw), 0.0)))
    x_shrub = zsc(shrub_raw)
    x_lat = zsc(lat_raw)
    x_lon = zsc(lon_raw)

    w1 = zsc(np.log1p(np.maximum(fill(sub["dist_road_m"].to_numpy("float64")), 0.0)))
    w2 = zsc(sub["slope_deg"].to_numpy("float64"))

    u_raw_chk = fill(repair_sunset_remaining(tbl))
    dist_km = tbl["DIST"].to_numpy("float64")
    dur_min = tbl["DUR"].to_numpy("float64")
    ldist_raw_chk = np.log1p(np.maximum(fill(dist_km), 0.0))
    lnobs_raw_chk = np.log(np.maximum(fill(tbl["NOBS"].to_numpy("float64")), 1.0))

    T = np.zeros((n_row, rmax), dtype="float64")
    U_raw = np.zeros((n_row, rmax), dtype="float64")
    LDIST_raw = np.zeros((n_row, rmax), dtype="float64")
    LNOBS_raw = np.zeros((n_row, rmax), dtype="float64")
    mask = np.zeros((n_row, rmax), dtype="float64")

    T[vrow, vslot] = np.log(np.maximum(dur_min, 1e-6))[keep]
    U_raw[vrow, vslot] = u_raw_chk[keep]
    LDIST_raw[vrow, vslot] = ldist_raw_chk[keep]
    LNOBS_raw[vrow, vslot] = lnobs_raw_chk[keep]
    mask[vrow, vslot] = 1.0
    s = (mask.sum(axis=1) > 0).astype("float64")

    cell_of_row = np.arange(n_row) // nY
    B4_cell = np.column_stack([np.ones(len(cells)), x_elev, x_tree, x_elev * x_tree])
    B4 = B4_cell[cell_of_row]
    if terrain_only_iv:
        B_cell = np.column_stack([np.ones(len(cells)), x_elev, x_elev2, x_lat, x_lon, x_lat * x_lon])
    else:
        B_cell = np.column_stack([
            np.ones(len(cells)), x_elev, x_elev2, x_tree, x_built, x_water,
            x_crop, x_shrub, x_lat, x_lon, x_elev * x_tree, x_lat * x_lon,
        ])
    B = B_cell[cell_of_row]
    w1r_c, w2r_c = w1[cell_of_row], w2[cell_of_row]
    Q_r60 = np.column_stack([B, w1r_c, w2r_c, B[:, 1] * w1r_c])

    if R_meta is not None:
        R_meta["covariate_file"] = R_site
        R_meta["elevation_source"] = elev_src
        R_meta["frame_cells"] = dict(
            ebird_visited_cells=int(len(np.unique(tbl["CELL_ID"].to_numpy()))),
            bbs_only_cells=int(len(_extra)),
            total_state_cells=int(len(cells)),
            single_route_domain_cells=int(len(single_route_cells_set)),
            multi_route_cells_excluded=sorted(str(c) for c in multi_route_cells),
        )
        R_meta["checklist_counts"] = dict(
            retained_checklists_le300=int(len(tbl)),
            retained_checklists_rmax=int(keep.sum()),
            rmax=int(rmax),
        )

    return dict(
        site_file=R_site, tbl=tbl, M=M, st=st, cells=cells, years=years,
        n_row=n_row, row=row, vis_slot=slot, rmax=rmax,
        anchor_occ=anchor_occ, anchor_stops=anchor_stops,
        multi_route_cells=multi_route_cells, single_route_cells_set=single_route_cells_set,
        T=T, U_raw=U_raw, LDIST_raw=LDIST_raw, LNOBS_raw=LNOBS_raw,
        mask=mask, s=s, B4=B4, B4_cell=B4_cell, B=B, B_cell=B_cell, Q_r60=Q_r60,
        nY=nY, cell_of_row=cell_of_row,
        x_elev=x_elev, x_tree=x_tree, x_built=x_built, x_water=x_water,
        x_lat=x_lat, x_lon=x_lon, elev2_mean=elev2_mean, elev2_std=elev2_std,
        w1=w1, w2=w2, terrain_only_iv=terrain_only_iv,
    )


def species_arrays(g: dict, code: str) -> np.ndarray:
    j = g["st"]["codes"].index(code)
    idx = g["M"].indices[g["M"].indptr[j]:g["M"].indptr[j + 1]]
    rmax = g["rmax"]
    y_all = np.zeros((g["n_row"], rmax), dtype="float64")
    vr = g["row"][idx]
    sl = g["vis_slot"][idx]
    ok = sl < rmax
    y_all[vr[ok], sl[ok]] = 1.0
    return y_all


def build_fold_data(g: dict, keep_r: np.ndarray, first_visit_only: bool = False) -> dict:
    """Construct training-fold opportunistic arrays with strictly fold-internal standardisation."""
    r_idx = np.where(keep_r)[0]
    row_cells = g["cell_of_row"][r_idx]
    remap = np.full(g["n_row"], -1, dtype="int64")
    remap[r_idx] = np.arange(len(r_idx))
    mask_use = (g["mask"][:, :1] > 0) if first_visit_only else (g["mask"] > 0)
    act_vr, act_vs = np.nonzero(mask_use & keep_r[:, None])
    vr_f = remap[act_vr]

    u_tr_raw = g["U_raw"][act_vr, act_vs]
    ld_tr_raw = g["LDIST_raw"][act_vr, act_vs]
    u_mu, u_sd = float(np.mean(u_tr_raw)), float(np.std(u_tr_raw) + 1e-12)
    ld_mu, ld_sd = float(np.mean(ld_tr_raw)), float(np.std(ld_tr_raw) + 1e-12)
    u_v = (u_tr_raw - u_mu) / u_sd
    ld_v = (ld_tr_raw - ld_mu) / ld_sd

    x_elev_v = g["x_elev"][g["cell_of_row"][act_vr]]
    x_tree_v = g["x_tree"][g["cell_of_row"][act_vr]]
    x_built_v = g["x_built"][g["cell_of_row"][act_vr]]
    x_water_v = g["x_water"][g["cell_of_row"][act_vr]]
    w1_v = g["w1"][g["cell_of_row"][act_vr]]
    w2_v = g["w2"][g["cell_of_row"][act_vr]]
    T_v = g["T"][act_vr, act_vs]

    if g["terrain_only_iv"]:
        E_r60_v = np.column_stack([np.ones_like(T_v), x_elev_v, w1_v, w2_v, u_v, x_elev_v * u_v])
        D_v = np.column_stack([np.ones_like(T_v), x_elev_v, ld_v, T_v])
    else:
        E_r60_v = np.column_stack([
            np.ones_like(T_v), x_elev_v, x_tree_v, x_built_v, x_water_v,
            w1_v, w2_v, u_v, x_elev_v * u_v,
        ])
        D_v = np.column_stack([np.ones_like(T_v), x_elev_v, x_tree_v, ld_v, T_v])

    m_row = np.bincount(vr_f, minlength=len(r_idx)).astype("float64")
    has_m = m_row > 0

    s_f = g["s"][r_idx]
    B4_f = g["B4"][r_idx]
    Q_r60_f = g["Q_r60"][r_idx]
    B_f = g["B"][r_idx]

    sel_f_idx = np.where(s_f > 0)[0]
    sel_cells = row_cells[sel_f_idx]
    remap_sel = np.full(len(r_idx), -1, dtype="int64")
    remap_sel[sel_f_idx] = np.arange(len(sel_f_idx))
    vr_sel = remap_sel[vr_f]

    alpha_r60, _ = fit_logit_pen(Q_r60_f, s_f, l2=0.1)
    eta_r60 = np.linalg.solve(E_r60_v.T @ E_r60_v + 1e-6 * np.eye(E_r60_v.shape[1]), E_r60_v.T @ T_v)
    lsig_r60 = float(np.log(max(0.1, float(np.std(T_v - E_r60_v @ eta_r60)))))

    return dict(
        orig_vr=act_vr, orig_vs=act_vs, vr=vr_f,
        row_cells=row_cells, sel_cells=sel_cells,
        B4=B4_f, Q_r60=Q_r60_f, B=B_f, s=s_f,
        B4_sel=B4_f[sel_f_idx], B_sel=B_f[sel_f_idx], D_sel_v=D_v, vr_sel=vr_sel,
        E_r60_v=E_r60_v, D_v=D_v, T_v=T_v,
        m_row=m_row, has_m=has_m,
        alpha_r60=alpha_r60, eta_r60=eta_r60, lsig_r60=lsig_r60,
    )


def build_opp_domain_data(g: dict, dr_des: dict, allowed_years: set) -> dict:
    """Build visited non-route opportunistic eBird cell-year data for ISDM on `allowed_years`."""
    years = np.sort(g["years"])
    yr_val_of_row = years[np.arange(g["n_row"]) % g["nY"]]
    non_anc_row = ~dr_des["route_cells"][g["cell_of_row"]]
    keep_sel = non_anc_row & (g["s"] > 0) & np.isin(yr_val_of_row, list(allowed_years))
    s_idx = np.where(keep_sel)[0]
    sel_cells = g["cell_of_row"][s_idx]
    B4_sel = g["B4"][s_idx]
    remap = np.full(g["n_row"], -1, dtype="int64")
    remap[s_idx] = np.arange(len(s_idx))
    act_vr, act_vs = np.nonzero((g["mask"] > 0) & keep_sel[:, None])
    vr_sel = remap[act_vr]

    ld_raw = g["LDIST_raw"][act_vr, act_vs]
    ld_z = (ld_raw - float(np.mean(ld_raw))) / float(np.std(ld_raw) + 1e-12)
    T_v = g["T"][act_vr, act_vs]
    x_elev_v = g["x_elev"][g["cell_of_row"][act_vr]]
    x_tree_v = g["x_tree"][g["cell_of_row"][act_vr]]
    if g["terrain_only_iv"]:
        D_v = np.column_stack([np.ones_like(T_v), x_elev_v, ld_z, T_v])
    else:
        D_v = np.column_stack([np.ones_like(T_v), x_elev_v, x_tree_v, ld_z, T_v])

    chk_yr = g["tbl"]["YEAR"].to_numpy()
    chk_cpos = dr_des["chk_cpos"]
    m_chk = (~dr_des["route_cells"][chk_cpos]) & np.isin(chk_yr, list(allowed_years))
    c_phys = float(np.mean(dr_des["ratio_chk"][m_chk]))
    psi_c = np.bincount(chk_cpos[m_chk], weights=(dr_des["ratio_chk"][m_chk] - c_phys) / float(m_chk.sum()), minlength=dr_des["nC"])
    return dict(
        s_idx=s_idx, sel_cells=sel_cells, B4_sel=B4_sel,
        act_vr=act_vr, act_vs=act_vs, vr_sel=vr_sel, D_v=D_v,
        c_phys=c_phys, psi_c=psi_c,
    )


def prepare_multistop_design(
    g: dict,
    stop_groups: list[list[int]] | None = None,
    n_folds: int = 5,
    area_mult: float | None = None,
) -> dict:
    """Construct annual cell-year reference frame across T=10 breeding seasons (2010-2019)."""
    if stop_groups is None:
        stop_groups = [[1, 3], [2, 4]]
    if area_mult is None:
        area_mult = float(np.mean([len(grp) for grp in stop_groups]))
    k_stops = len(stop_groups)
    years = np.sort(g["years"])
    nY = len(years)
    nC = len(g["cells"])
    N_cy = nC * nY
    cy_cell = np.repeat(np.arange(nC), nY)
    cy_yr_idx = np.tile(np.arange(nY), nC)
    cy_year = years[cy_yr_idx]
    X_det_cy = np.column_stack([np.ones(N_cy), g["x_elev"][cy_cell], g["x_tree"][cy_cell]])
    B4_cy = g["B4_cell"][cy_cell]

    c_map = {c: i for i, c in enumerate(g["cells"])}
    y_map = {int(yr): t for t, yr in enumerate(years)}

    route_cells = np.zeros(nC, dtype=bool)
    for cc in g["single_route_cells_set"]:
        if cc in c_map:
            route_cells[c_map[cc]] = True

    A_cy = np.zeros(N_cy, dtype="float64")
    for cc, yy in zip(g["anchor_occ"]["CELL_ID"], g["anchor_occ"]["YEAR"]):
        if cc in c_map and int(yy) in y_map and route_cells[c_map[cc]]:
            A_cy[c_map[cc] * nY + y_map[int(yy)]] = 1.0

    cell_fold = cyclic_cell_folds(route_cells, g["x_lat"], g["x_elev"], g["x_lon"], n_folds)
    fold_cy = cell_fold[cy_cell]

    tbl = g["tbl"]
    dist_km = np.where(np.isfinite(tbl["DIST"]) & (tbl["DIST"] >= 0), tbl["DIST"].to_numpy("float64"), 0.0)
    ref_area_km2 = AREA_BBS_KM2 * float(area_mult)
    ratio_chk = (AREA_BBS_KM2 + 2.0 * R_BBS_KM * dist_km) / ref_area_km2
    chk_cpos = np.searchsorted(g["cells"], tbl["CELL_ID"].to_numpy())
    chk_yr = tbl["YEAR"].to_numpy()
    chk_fold = cell_fold[chk_cpos]
    chk_non_anc = ~route_cells[chk_cpos]

    est_years = {2010, 2011, 2014, 2015, 2018, 2019}
    bench_years = {2012, 2013, 2016, 2017}

    c_phys_full, psi_c_full = {}, {}
    c_phys_holdout, psi_c_holdout = {}, {}
    chk_masks_full, chk_masks_hold = {}, {}
    for kf in range(n_folds):
        m_full = chk_non_anc & (chk_fold != kf)
        m_hold = m_full & np.isin(chk_yr, list(est_years))
        chk_masks_full[kf] = m_full
        chk_masks_hold[kf] = m_hold
        cf_val = float(np.mean(ratio_chk[m_full]))
        ch_val = float(np.mean(ratio_chk[m_hold]))
        c_phys_full[kf] = cf_val
        c_phys_holdout[kf] = ch_val
        psi_c_full[kf] = np.bincount(chk_cpos[m_full], weights=(ratio_chk[m_full] - cf_val) / float(m_full.sum()), minlength=nC)
        psi_c_holdout[kf] = np.bincount(chk_cpos[m_hold], weights=(ratio_chk[m_hold] - ch_val) / float(m_hold.sum()), minlength=nC)

    non_anc_row = ~route_cells[g["cell_of_row"]]
    row_fold = cell_fold[g["cell_of_row"]]
    yr_val_of_row = years[np.arange(g["n_row"]) % g["nY"]]
    hold_row_mask = np.isin(yr_val_of_row, list(est_years))

    fold_cache_full = {kf: build_fold_data(g, (row_fold != kf) & non_anc_row) for kf in range(n_folds)}
    fold_cache_hold = {kf: build_fold_data(g, (row_fold != kf) & non_anc_row & hold_row_mask) for kf in range(n_folds)}

    cov_overlap = dict(
        route_elev_q05_q95=[round(float(np.quantile(g["x_elev"][route_cells], 0.05)), 3),
                            round(float(np.quantile(g["x_elev"][route_cells], 0.95)), 3)],
        state_elev_q05_q95=[round(float(np.quantile(g["x_elev"], 0.05)), 3),
                            round(float(np.quantile(g["x_elev"], 0.95)), 3)],
        fraction_state_cells_inside_route_hull_box=round(float(np.mean(
            (g["x_elev"] >= np.min(g["x_elev"][route_cells])) & (g["x_elev"] <= np.max(g["x_elev"][route_cells]))
            & (g["x_tree"] >= np.min(g["x_tree"][route_cells])) & (g["x_tree"] <= np.max(g["x_tree"][route_cells]))
        )), 4),
    )

    des_base = dict(
        stop_groups=[list(grp) for grp in stop_groups],
        k_stops=k_stops,
        area_mult=float(area_mult),
        ref_area_km2=round(ref_area_km2, 6),
        years=years, nY=nY, nC=nC, N_cy=N_cy, n_folds=n_folds,
        cy_cell=cy_cell, cy_yr_idx=cy_yr_idx, cy_year=cy_year,
        X_det_cy=X_det_cy, B4_cy=B4_cy,
        c_map=c_map, y_map=y_map, A_cy=A_cy, route_cells=route_cells,
        cell_fold=cell_fold, fold_cy=fold_cy,
        ratio_chk=ratio_chk, chk_cpos=chk_cpos,
        chk_masks_full=chk_masks_full, chk_masks_hold=chk_masks_hold,
        c_phys_full=c_phys_full, c_phys_holdout=c_phys_holdout,
        psi_c_full=psi_c_full, psi_c_holdout=psi_c_holdout,
        fold_cache_full=fold_cache_full, fold_cache_hold=fold_cache_hold,
        est_years=est_years, bench_years=bench_years,
        cov_overlap=cov_overlap,
    )
    des_base["opp_full"] = build_opp_domain_data(g, des_base, set(range(2010, 2020)))
    des_base["opp_hold"] = build_opp_domain_data(g, des_base, est_years)
    return des_base


def extract_species_stop_matrix(
    g: dict,
    dr_des: dict,
    code: str,
    aou_of: dict,
    stop_groups: list[list[int]] | None = None,
) -> np.ndarray:
    """Build (N_cy, k_stops) binary within-morning replicate detection array for `code`."""
    use_groups = dr_des["stop_groups"] if stop_groups is None else stop_groups
    k_vis = len(use_groups)
    N_cy = dr_des["N_cy"]
    Y_mat = np.zeros((N_cy, k_vis), dtype="float64")
    aous = set(aou_of.get(code, []))
    if not aous:
        return Y_mat
    sub = g["anchor_stops"][g["anchor_stops"]["AOU"].isin(aous)]
    if sub.empty:
        return Y_mat
    all_cols = sorted({f"det_s{s}" for grp in use_groups for s in grp})
    grp_df = sub.groupby(["CELL_ID", "YEAR"], as_index=False)[all_cols].max()
    col_idx = {col: 2 + j for j, col in enumerate(all_cols)}
    c_map, y_map, nY, A_cy = dr_des["c_map"], dr_des["y_map"], dr_des["nY"], dr_des["A_cy"]
    for row_t in grp_df.itertuples(index=False):
        cc = row_t[0]
        yy = int(row_t[1])
        if cc in c_map and yy in y_map:
            idx = c_map[cc] * nY + y_map[yy]
            if A_cy[idx] > 0:
                for kv, grp in enumerate(use_groups):
                    if any(row_t[col_idx[f"det_s{s}"]] > 0 for s in grp):
                        Y_mat[idx, kv] = 1.0
    return Y_mat


def fit_static_mackenzie_benchmark(
    X_occ: np.ndarray,
    X_det: np.ndarray,
    Y_mat: np.ndarray,
    c_lam_occ: float = 0.05,
    l2_det: float = 2.0,
) -> dict:
    """Fit single-season static k-visit repeat-count occupancy MLE (MacKenzie et al., 2002)."""
    n, k_occ = X_occ.shape
    d_det = X_det.shape[1]
    k_vis = Y_mat.shape[1]
    D_any = (np.max(Y_mat, axis=1) > 0).astype("float64")
    p_tot = k_occ + k_vis * d_det
    pen = np.concatenate([
        np.array([c_lam_occ] + [0.5] * (k_occ - 1)) / float(max(n, 1)),
        np.tile(np.array([0.2] + [l2_det] * (d_det - 1)) / float(max(n, 1)), k_vis),
    ])
    bnds = [(-8.0, 8.0)] * k_occ + ([(-6.0, 6.0)] + [(-4.0, 4.0)] * (d_det - 1)) * k_vis

    def nll_grad(th: np.ndarray):
        beta = th[:k_occ]
        h = X_occ @ beta
        psi = expit(h)
        ly = np.zeros(n, dtype="float64")
        ps = []
        for r in range(k_vis):
            sl = slice(k_occ + r * d_det, k_occ + (r + 1) * d_det)
            er = X_det @ th[sl]
            ps.append(expit(er))
            ly += Y_mat[:, r] * log_expit(er) + (1.0 - Y_mat[:, r]) * log_expit(-er)
        l1 = log_expit(h) + ly
        l0 = np.where(D_any > 0, -np.inf, log_expit(-h))
        ll = np.logaddexp(l1, l0)
        post = np.exp(l1 - ll)
        g = np.empty(p_tot, dtype="float64")
        g[:k_occ] = (X_occ.T @ (post - psi)) / float(n)
        for r in range(k_vis):
            sl = slice(k_occ + r * d_det, k_occ + (r + 1) * d_det)
            g[sl] = (X_det.T @ (post * (Y_mat[:, r] - ps[r]))) / float(n)
        return -float(np.mean(ll)) + 0.5 * float(np.sum(pen * (th ** 2))), -g + pen * th

    rng = np.random.default_rng(17)
    starts = [np.zeros(p_tot)] + [rng.normal(0.0, 0.35, size=p_tot) for _ in range(3)]
    lo_a = np.array([b[0] for b in bnds])
    hi_a = np.array([b[1] for b in bnds])
    best = min(
        (minimize(nll_grad, np.clip(s0, lo_a + 1e-3, hi_a - 1e-3), jac=True, method="L-BFGS-B", bounds=bnds,
                  options=dict(maxiter=240, ftol=1e-12, gtol=1e-8))
         for s0 in starts),
        key=lambda r: r.fun,
    )
    beta_hat = best.x[:k_occ].copy()
    det_thetas = [best.x[k_occ + r * d_det:k_occ + (r + 1) * d_det].copy() for r in range(k_vis)]
    return dict(
        beta_occ=beta_hat,
        det_thetas=det_thetas,
        eval_fn=lambda Phi_q: expit(Phi_q @ beta_hat),
        n_route_years=int(n),
        n_any_detections=int(D_any.sum()),
        converged=bool(best.success),
    )


def fit_isdm_multistop(
    g: dict,
    dr_des: dict,
    opp_dat: dict,
    y_all: np.ndarray,
    Y_mat: np.ndarray,
    cy_mask_dom: np.ndarray,
    compute_inference: bool = True,
    sieve_K: int = 4,
    lo_b0_override: float | None = None,
    return_det: bool = False,
):
    """Support-aligned joint-likelihood ISDM (Doser et al., 2022; Miller et al., 2019)."""
    nC = dr_des["nC"]
    N_dom = int(cy_mask_dom.sum())
    a_dom = cy_mask_dom & (dr_des["A_cy"] > 0)
    anc_cells = dr_des["cy_cell"][a_dom]
    Phi_a = build_sieve_basis_matrix(g["B4_cell"][anc_cells], sieve_K)
    Xa = dr_des["X_det_cy"][a_dom]
    Ya = Y_mat[a_dom]
    k_vis = Ya.shape[1]
    d_det = Xa.shape[1]
    Da = (np.max(Ya, axis=1) > 0).astype("float64")
    n_a = len(Phi_a)

    Phi_s = build_sieve_basis_matrix(opp_dat["B4_sel"], sieve_K)
    sel_cells = opp_dat["sel_cells"]
    vr_s = opp_dat["vr_sel"]
    D_v = opp_dat["D_v"]
    y_v = y_all[opp_dat["act_vr"], opp_dat["act_vs"]]
    n_s = len(Phi_s)
    Ds = (np.bincount(vr_s, weights=y_v, minlength=n_s) > 0).astype("float64")
    c_phys = opp_dat["c_phys"]

    n_tot = float(n_a + n_s)
    inv_ntot = 1.0 / max(n_tot, 1.0)
    K = int(sieve_K)
    kd = int(D_v.shape[1])
    lam_d = C_LAM / float(max(N_dom, 1))
    pen_a = np.array([1.0] + [15.0] * (d_det - 1), dtype="float64") / float(max(n_a, 1))
    pen_o = np.full(kd, 1e-5 / max(n_tot, 1.0), dtype="float64")

    iD = slice(0, K)
    iA_list = [slice(K + r * d_det, K + (r + 1) * d_det) for r in range(k_vis)]
    iO = slice(K + k_vis * d_det, K + k_vis * d_det + kd)
    p_tot = iO.stop
    pen_vec = np.concatenate([np.full(K, lam_d)] + [pen_a] * k_vis + [pen_o])

    n_tr_approx = int(round(0.8 * int(dr_des["route_cells"].sum())))
    p_fl_sym, _ = overlap_floors(max(n_tr_approx, 2), k=k_vis)
    lo_b0 = float(np.log(p_fl_sym / (1.0 - p_fl_sym))) if lo_b0_override is None else float(lo_b0_override)
    hi_b0 = -lo_b0 if lo_b0_override is None else 6.0

    def eval_nll_grad(th: np.ndarray, c_val: float = c_phys, need_scores: bool = False):
        delta = th[iD]
        to = th[iO]
        ha = Phi_a @ delta
        psi_a = expit(ha)
        lya = np.zeros(n_a, dtype="float64")
        pa_list = []
        for r in range(k_vis):
            lar = Xa @ th[iA_list[r]]
            pa_list.append(expit(lar))
            lya += Ya[:, r] * log_expit(lar) + (1.0 - Ya[:, r]) * log_expit(-lar)
        l1a = log_expit(ha) + lya
        l0a = np.where(Da > 0, -np.inf, log_expit(-ha))
        lla = np.logaddexp(l1a, l0a)
        posta = np.exp(l1a - lla)

        hs = Phi_s @ delta
        psi_pt_s = expit(hs)
        log_1m_chk = c_val * log_expit(-hs)
        psi_chk = -np.expm1(log_1m_chk)
        psi_chk_c = np.clip(psi_chk, 1e-12, 1.0 - 1e-12)
        ld = D_v @ to
        po = expit(ld)
        lyo = np.bincount(vr_s, weights=y_v * log_expit(ld) + (1.0 - y_v) * log_expit(-ld), minlength=n_s)
        l1s = np.log(psi_chk_c) + lyo
        l0s = np.where(Ds > 0, -np.inf, log_1m_chk)
        lls = np.logaddexp(l1s, l0s)
        posts = np.exp(l1s - lls)
        w_s_score = c_val * psi_pt_s * (posts - psi_chk_c) / psi_chk_c

        grad_ll = np.empty(p_tot, dtype="float64")
        grad_ll[iD] = (Phi_a.T @ (posta - psi_a) + Phi_s.T @ w_s_score) * inv_ntot
        for r in range(k_vis):
            grad_ll[iA_list[r]] = (Xa.T @ (posta * (Ya[:, r] - pa_list[r]))) * inv_ntot
        grad_ll[iO] = (D_v.T @ (posts[vr_s] * (y_v - po))) * inv_ntot

        nll = -float(lla.sum() + lls.sum()) * inv_ntot + 0.5 * float(np.sum(pen_vec * (th ** 2)))
        grad = -grad_ll + pen_vec * th
        if not need_scores:
            return nll, grad

        sc_a = np.zeros((n_a, p_tot), dtype="float64")
        sc_a[:, iD] = (posta - psi_a)[:, None] * Phi_a
        for r in range(k_vis):
            sc_a[:, iA_list[r]] = (posta * (Ya[:, r] - pa_list[r]))[:, None] * Xa

        sc_s = np.zeros((n_s, p_tot), dtype="float64")
        sc_s[:, iD] = w_s_score[:, None] * Phi_s
        res_o = posts[vr_s] * (y_v - po)
        for kk in range(kd):
            sc_s[:, iO.start + kk] = np.bincount(vr_s, weights=res_o * D_v[:, kk], minlength=n_s)

        mean_sc = (sc_a.sum(axis=0) + sc_s.sum(axis=0)) * inv_ntot
        sc_a_c = (sc_a - mean_sc[None, :]) * inv_ntot
        sc_s_c = (sc_s - mean_sc[None, :]) * inv_ntot

        cell_sc = np.zeros((nC, p_tot), dtype="float64")
        for kk in range(p_tot):
            cell_sc[:, kk] = (
                np.bincount(anc_cells, weights=sc_a_c[:, kk], minlength=nC)
                + np.bincount(sel_cells, weights=sc_s_c[:, kk], minlength=nC)
            )
        return nll, grad, cell_sc

    Phi_K_all = build_sieve_basis_matrix(g["B4_cell"], K)
    b_ws, d_ws = _fit_so_warmstart(Phi_s, D_v, vr_s, y_v, maxiter=(90 if compute_inference else 50))
    _, eta_ws_a, _, _, _, _ = point_convert_and_derivs(Phi_K_all, b_ws, c_phys)
    d_init = np.linalg.lstsq(Phi_K_all, eta_ws_a, rcond=None)[0]

    det_bnds_o = [(-10.0, 10.0)] + [(-5.0, 5.0)] * max(kd - 2, 0) + ([(0.001, 4.0)] if kd >= 2 else [])
    bnds = (
        [(-12.0, 12.0)] * K
        + ([(lo_b0, hi_b0)] + [(-4.0, 4.0)] * (d_det - 1)) * k_vis
        + det_bnds_o
    )
    lo_arr = np.array([b[0] for b in bnds], dtype="float64")
    hi_arr = np.array([b[1] for b in bnds], dtype="float64")
    init_det = np.zeros(k_vis * d_det)
    init = np.clip(np.concatenate([d_init, init_det, d_ws]), lo_arr + 1e-3, hi_arr - 1e-3)

    res = minimize(
        lambda t: eval_nll_grad(t, c_phys, False),
        init,
        jac=True,
        method="L-BFGS-B",
        bounds=bnds,
        options=dict(maxiter=260, ftol=1e-12, gtol=1e-8),
    )
    th_hat = res.x.copy()
    _, grad_hat, cell_sc = eval_nll_grad(th_hat, c_phys, True)
    any_anc_det_bnd = any(
        bool(np.any(th_hat[sl] <= lo_arr[sl] + 1e-5) or np.any(th_hat[sl] >= hi_arr[sl] - 1e-5))
        for sl in iA_list
    )
    interior_ok = bool((np.max(np.abs(th_hat[iD])) < 12.0 - 1e-4) and (not any_anc_det_bnd))

    IF_delta_cell = np.zeros((nC, K), dtype="float64")
    if compute_inference and (np.max(np.abs(th_hat[iD])) < 12.0 - 1e-4):
        free = ~(((th_hat <= lo_arr + 1e-6) & (grad_hat > 0)) | ((th_hat >= hi_arr - 1e-6) & (grad_hat < 0)))
        if free.any():
            f_idx = np.where(free)[0]
            cols = []
            for jj in f_idx:
                h_fd = 1e-5 * (1.0 + abs(th_hat[jj]))
                tp = th_hat.copy(); tp[jj] += h_fd
                tm = th_hat.copy(); tm[jj] -= h_fd
                cols.append((eval_nll_grad(tp, c_phys, False)[1][free] - eval_nll_grad(tm, c_phys, False)[1][free]) / (2.0 * h_fd))
            H_ff = 0.5 * (np.column_stack(cols) + np.column_stack(cols).T)
            invH_ff = np.linalg.pinv(H_ff + 1e-10 * np.eye(len(f_idx)))
            hc = 1e-5 * c_phys
            dgrad_dc_f = (eval_nll_grad(th_hat, c_phys + hc, False)[1][free] - eval_nll_grad(th_hat, c_phys - hc, False)[1][free]) / (2.0 * hc)
            tot_cell_f = cell_sc[:, f_idx] - np.outer(opp_dat["psi_c"], dgrad_dc_f)
            infl_f = tot_cell_f @ invH_ff.T
            for pos_f, orig_j in enumerate(f_idx):
                if orig_j < K:
                    IF_delta_cell[:, orig_j] = infl_f[:, pos_f]
    if return_det:
        return th_hat[iD], IF_delta_cell, interior_ok, [th_hat[sl].copy() for sl in iA_list]
    return th_hat[iD], IF_delta_cell, interior_ok


def build_matern32_basis(cells: np.ndarray, n_knots: int = 25) -> tuple[np.ndarray, dict]:
    nC = len(cells)
    cell_xy = np.array([[float(s.split("_")[0]), float(s.split("_")[1])] for s in cells], dtype="float64")
    g_side = int(round(np.sqrt(n_knots)))
    qs_x = np.quantile(cell_xy[:, 0], np.linspace(0.10, 0.90, g_side))
    qs_y = np.quantile(cell_xy[:, 1], np.linspace(0.10, 0.90, g_side))
    cand_knots = np.array([(kx, ky) for kx in qs_x for ky in qs_y], dtype="float64")
    knot_idx: list[int] = []
    used: set[int] = set()
    for ck in cand_knots:
        d2 = np.sum((cell_xy - ck[None, :]) ** 2, axis=1)
        for idx_k in np.argsort(d2):
            if int(idx_k) not in used:
                used.add(int(idx_k))
                knot_idx.append(int(idx_k))
                break
    knots = cell_xy[knot_idx]
    dkk = cdist(knots, knots)
    ell_sp = float(np.median(dkk[dkk > 0])) if np.any(dkk > 0) else 1.0
    d_ck = cdist(cell_xy, knots)
    K_ck = (1.0 + np.sqrt(3.0) * d_ck / ell_sp) * np.exp(-np.sqrt(3.0) * d_ck / ell_sp)
    K_ck_c = K_ck - K_ck.mean(axis=0, keepdims=True)
    U_sp, _, _ = np.linalg.svd(K_ck_c, full_matrices=False)
    k_eff = min(n_knots, U_sp.shape[1])
    Z_sp = U_sp[:, :k_eff] * np.sqrt(float(nC))
    return Z_sp, dict(n_knots=int(k_eff), kernel="Matern-3/2", range_grid_units=round(ell_sp, 4))


def fit_spatial_isdm_multistop(
    g: dict,
    dr_des: dict,
    opp_dat: dict,
    Z_sp_cell: np.ndarray,
    Q_sel_est: np.ndarray,
    Z_sel_est: np.ndarray,
    s_bin_est: np.ndarray,
    th_sel_ws: np.ndarray,
    y_all: np.ndarray,
    Y_mat: np.ndarray,
    cy_mask_dom: np.ndarray,
    preferential: bool = False,
) -> dict:
    """25-knot Matern-3/2 spatial ISDM (`spISDM`) and preferential-sampling shared-RE ISDM (`PS-spISDM`)."""
    N_dom = int(cy_mask_dom.sum())
    a_dom = cy_mask_dom & (dr_des["A_cy"] > 0)
    anc_cells = dr_des["cy_cell"][a_dom]
    B4_cell = g["B4_cell"]
    Phi_a = B4_cell[anc_cells]
    Z_a = Z_sp_cell[anc_cells]
    Xa = dr_des["X_det_cy"][a_dom]
    Ya = Y_mat[a_dom]
    k_vis = Ya.shape[1]
    d_det = Xa.shape[1]
    Da = (np.max(Ya, axis=1) > 0).astype("float64")
    n_a = len(Phi_a)

    Phi_s = opp_dat["B4_sel"]
    sel_cells = opp_dat["sel_cells"]
    Z_s = Z_sp_cell[sel_cells]
    vr_s = opp_dat["vr_sel"]
    D_v = opp_dat["D_v"]
    y_v = y_all[opp_dat["act_vr"], opp_dat["act_vs"]]
    n_s = len(Phi_s)
    Ds = (np.bincount(vr_s, weights=y_v, minlength=n_s) > 0).astype("float64")
    c_val = opp_dat["c_phys"]
    n_tot = float(n_a + n_s)
    inv_ntot = 1.0 / max(n_tot, 1.0)
    kd = int(D_v.shape[1])
    k_sp = int(Z_sp_cell.shape[1])
    kq = int(Q_sel_est.shape[1])

    lam_d = 0.5 / float(max(N_dom, 1))
    pen_a = np.array([1.0] + [15.0] * (d_det - 1), dtype="float64") / float(max(n_a, 1))
    pen_o = np.full(kd, 1e-5 / max(n_tot, 1.0), dtype="float64")
    pen_sp = np.full(k_sp, 1.0 / float(max(N_dom, 1)), dtype="float64")

    d_fe, _, _, det_ws_list = fit_isdm_multistop(
        g, dr_des, opp_dat, y_all, Y_mat, cy_mask_dom, compute_inference=False, sieve_K=4, return_det=True
    )
    _, d_o_ws = _fit_so_warmstart(Phi_s, D_v, vr_s, y_v, maxiter=40)
    n_tr_approx = int(round(0.8 * int(dr_des["route_cells"].sum())))
    p_fl_sym, _ = overlap_floors(max(n_tr_approx, 2), k=k_vis)
    lo_b0 = float(np.log(p_fl_sym / (1.0 - p_fl_sym)))
    hi_b0 = -lo_b0

    iD = slice(0, 4)
    iU = slice(4, 4 + k_sp)
    iA_list = [slice(4 + k_sp + r * d_det, 4 + k_sp + (r + 1) * d_det) for r in range(k_vis)]
    iO = slice(4 + k_sp + k_vis * d_det, 4 + k_sp + k_vis * d_det + kd)

    if not preferential:
        p_tot = iO.stop
        pen_vec = np.concatenate([np.full(4, lam_d), pen_sp] + [pen_a] * k_vis + [pen_o])
        bnds = (
            [(-12, 12)] * 4 + [(-6, 6)] * k_sp
            + ([(lo_b0, hi_b0)] + [(-4, 4)] * (d_det - 1)) * k_vis
            + [(-10, 10)] + [(-5, 5)] * max(kd - 2, 0) + ([(0.001, 4.0)] if kd >= 2 else [])
        )
        init = np.concatenate([d_fe, np.zeros(k_sp), *det_ws_list, d_o_ws])

        def nll_grad(th: np.ndarray):
            delta, xi, to = th[iD], th[iU], th[iO]
            ha = Phi_a @ delta + Z_a @ xi
            psi_a = expit(ha)
            lya = np.zeros(n_a, dtype="float64")
            pa_list = []
            for r in range(k_vis):
                lar = Xa @ th[iA_list[r]]
                pa_list.append(expit(lar))
                lya += Ya[:, r] * log_expit(lar) + (1.0 - Ya[:, r]) * log_expit(-lar)
            l1a = log_expit(ha) + lya
            l0a = np.where(Da > 0, -np.inf, log_expit(-ha))
            lla = np.logaddexp(l1a, l0a)
            posta = np.exp(l1a - lla)

            hs = Phi_s @ delta + Z_s @ xi
            psi_pt_s = expit(hs)
            log_1m_chk = c_val * log_expit(-hs)
            psi_chk_c = np.clip(-np.expm1(log_1m_chk), 1e-12, 1.0 - 1e-12)
            ld = D_v @ to
            po = expit(ld)
            lyo = np.bincount(vr_s, weights=y_v * log_expit(ld) + (1.0 - y_v) * log_expit(-ld), minlength=n_s)
            l1s = np.log(psi_chk_c) + lyo
            l0s = np.where(Ds > 0, -np.inf, log_1m_chk)
            lls = np.logaddexp(l1s, l0s)
            posts = np.exp(l1s - lls)
            w_s = c_val * psi_pt_s * (posts - psi_chk_c) / psi_chk_c

            gr = np.empty(p_tot, dtype="float64")
            gr[iD] = (Phi_a.T @ (posta - psi_a) + Phi_s.T @ w_s) * inv_ntot
            gr[iU] = (Z_a.T @ (posta - psi_a) + Z_s.T @ w_s) * inv_ntot
            for r in range(k_vis):
                gr[iA_list[r]] = (Xa.T @ (posta * (Ya[:, r] - pa_list[r]))) * inv_ntot
            gr[iO] = (D_v.T @ (posts[vr_s] * (y_v - po))) * inv_ntot
            nll = -float(lla.sum() + lls.sum()) * inv_ntot + 0.5 * float(np.sum(pen_vec * (th ** 2)))
            return nll, -gr + pen_vec * th

        lo_a = np.array([b[0] for b in bnds])
        hi_a = np.array([b[1] for b in bnds])
        res = minimize(nll_grad, np.clip(init, lo_a + 1e-3, hi_a - 1e-3), jac=True, method="L-BFGS-B", bounds=bnds, options=dict(maxiter=160, ftol=1e-10, gtol=1e-6))
        th = res.x
        psi_cell = expit(B4_cell @ th[iD] + Z_sp_cell @ th[iU])
        return dict(psi_cell=psi_cell, xi_l2=round(float(np.linalg.norm(th[iU])), 4), zeta_pref=None, converged=bool(res.success))

    iS = slice(iO.stop, iO.stop + kq)
    izeta = iS.stop
    p_tot = izeta + 1
    n_est_rows = max(float(len(s_bin_est)), 1.0)
    pen_s = np.full(kq, 1.0 / n_est_rows, dtype="float64")
    pen_z = np.array([1.0 / float(max(N_dom, 1))], dtype="float64")
    pen_vec = np.concatenate([np.full(4, lam_d), pen_sp] + [pen_a] * k_vis + [pen_o, pen_s, pen_z])
    bnds = (
        [(-12, 12)] * 4 + [(-6, 6)] * k_sp
        + ([(lo_b0, hi_b0)] + [(-4, 4)] * (d_det - 1)) * k_vis
        + [(-10, 10)] + [(-5, 5)] * max(kd - 2, 0) + ([(0.001, 4.0)] if kd >= 2 else [])
        + [(-8, 8)] * kq + [(-4, 4)]
    )
    init = np.concatenate([d_fe, np.zeros(k_sp), *det_ws_list, d_o_ws, th_sel_ws, [0.2]])

    def nll_grad_ps(th: np.ndarray):
        delta, xi, to, al_s, zeta = th[iD], th[iU], th[iO], th[iS], th[izeta]
        ha = Phi_a @ delta + Z_a @ xi
        psi_a = expit(ha)
        lya = np.zeros(n_a, dtype="float64")
        pa_list = []
        for r in range(k_vis):
            lar = Xa @ th[iA_list[r]]
            pa_list.append(expit(lar))
            lya += Ya[:, r] * log_expit(lar) + (1.0 - Ya[:, r]) * log_expit(-lar)
        l1a = log_expit(ha) + lya
        l0a = np.where(Da > 0, -np.inf, log_expit(-ha))
        lla = np.logaddexp(l1a, l0a)
        posta = np.exp(l1a - lla)

        hs = Phi_s @ delta + Z_s @ xi
        psi_pt_s = expit(hs)
        log_1m_chk = c_val * log_expit(-hs)
        psi_chk_c = np.clip(-np.expm1(log_1m_chk), 1e-12, 1.0 - 1e-12)
        ld = D_v @ to
        po = expit(ld)
        lyo = np.bincount(vr_s, weights=y_v * log_expit(ld) + (1.0 - y_v) * log_expit(-ld), minlength=n_s)
        l1s = np.log(psi_chk_c) + lyo
        l0s = np.where(Ds > 0, -np.inf, log_1m_chk)
        lls = np.logaddexp(l1s, l0s)
        posts = np.exp(l1s - lls)
        w_s = c_val * psi_pt_s * (posts - psi_chk_c) / psi_chk_c

        eta_sel = Q_sel_est @ al_s + zeta * (Z_sel_est @ xi)
        p_sel = expit(eta_sel)
        ll_sel = float(np.sum(s_bin_est * log_expit(eta_sel) + (1.0 - s_bin_est) * log_expit(-eta_sel))) / n_est_rows
        res_sel = (s_bin_est - p_sel) / n_est_rows

        gr = np.empty(p_tot, dtype="float64")
        gr[iD] = (Phi_a.T @ (posta - psi_a) + Phi_s.T @ w_s) * inv_ntot
        gr[iU] = (Z_a.T @ (posta - psi_a) + Z_s.T @ w_s) * inv_ntot + zeta * (Z_sel_est.T @ res_sel)
        for r in range(k_vis):
            gr[iA_list[r]] = (Xa.T @ (posta * (Ya[:, r] - pa_list[r]))) * inv_ntot
        gr[iO] = (D_v.T @ (posts[vr_s] * (y_v - po))) * inv_ntot
        gr[iS] = Q_sel_est.T @ res_sel
        gr[izeta] = float((Z_sel_est @ xi) @ res_sel)
        nll = -float(lla.sum() + lls.sum()) * inv_ntot - ll_sel + 0.5 * float(np.sum(pen_vec * (th ** 2)))
        return nll, -gr + pen_vec * th

    lo_a = np.array([b[0] for b in bnds])
    hi_a = np.array([b[1] for b in bnds])
    res = minimize(nll_grad_ps, np.clip(init, lo_a + 1e-3, hi_a - 1e-3), jac=True, method="L-BFGS-B", bounds=bnds, options=dict(maxiter=160, ftol=1e-10, gtol=1e-6))
    th = res.x
    psi_cell = expit(B4_cell @ th[iD] + Z_sp_cell @ th[iU])
    return dict(psi_cell=psi_cell, xi_l2=round(float(np.linalg.norm(th[iU])), 4), zeta_pref=round(float(th[izeta]), 4), converged=bool(res.success))


def eval_bands_from_cell_query_if(
    eta_q: np.ndarray,
    U_q: np.ndarray | None,
    interior_ok: bool,
    seed_val: int,
    n_draws: int = 500,
    grp_id: np.ndarray | None = None,
    n_grp: int | None = None,
) -> tuple[np.ndarray | None, float | None, float | None, float | None]:
    if (not interior_ok) or U_q is None or (not np.all(np.isfinite(U_q))):
        return None, None, None, None
    if grp_id is not None and n_grp is not None:
        U_use = np.zeros((n_grp, U_q.shape[1]), dtype="float64")
        np.add.at(U_use, grp_id, U_q)
    else:
        U_use = U_q
    U_c = U_use - U_use.mean(axis=0, keepdims=True)
    n_act = max(len(U_c), 2)
    dof_scale = n_act / float(n_act - 1)
    se_eta = np.sqrt(np.maximum(dof_scale * np.sum(U_c ** 2, axis=0), 1e-14))
    rng = np.random.default_rng(seed_val)
    xi = rng.standard_normal((n_act, n_draws)) * np.sqrt(dof_scale)
    boot_eta = U_c.T @ xi
    c_unif = float(np.quantile(np.max(np.abs(boot_eta) / se_eta[:, None], axis=0), 0.95))
    pw_w = float(np.mean(expit(eta_q + 1.96 * se_eta) - expit(eta_q - 1.96 * se_eta)))
    un_w = float(np.mean(expit(eta_q + c_unif * se_eta) - expit(eta_q - c_unif * se_eta)))
    return se_eta, c_unif, pw_w, un_w


def domain_mean_and_ses(
    psi_dom_cells: np.ndarray,
    U_dom: np.ndarray | None,
    dom_cells: np.ndarray,
    nC_all: int,
    interior_ok: bool,
) -> tuple[float, float | None, float | None]:
    mean_dom = float(np.mean(psi_dom_cells))
    if (not interior_ok) or U_dom is None:
        return mean_dom, None, None
    dpsi = psi_dom_cells * (1.0 - psi_dom_cells)
    u_est = (U_dom * dpsi[None, :]).mean(axis=1)
    u_est_c = u_est - u_est.mean()
    dof_all = nC_all / max(nC_all - 1.0, 1.0)
    se_finite_grid = float(np.sqrt(dof_all * np.sum(u_est_c ** 2)))

    u_super = u_est.copy()
    u_super[dom_cells] += (psi_dom_cells - mean_dom) / float(len(dom_cells))
    u_super_c = u_super - u_super.mean()
    se_superpop = float(np.sqrt(dof_all * np.sum(u_super_c ** 2)))
    return mean_dom, se_finite_grid, se_superpop


def compute_edi_from_arms(d_isdm: np.ndarray, IF_isdm_cell: np.ndarray, ok_isdm: bool, d_ao: np.ndarray, IF_ao_cell: np.ndarray, ok_ao: bool):
    if not (ok_isdm and ok_ao):
        return d_ao, IF_ao_cell, ok_ao, False, None, None
    IF_diff = IF_isdm_cell - IF_ao_cell
    IF_c = IF_diff - IF_diff.mean(axis=0, keepdims=True)
    n_act = max(len(IF_c), 2)
    V_diff = (n_act / float(n_act - 1)) * (IF_c.T @ IF_c)
    cond_vd = float(np.linalg.cond(V_diff))
    if (not np.isfinite(cond_vd)) or cond_vd > 1e10:
        return d_ao, IF_ao_cell, False, False, None, None
    diff_d = d_isdm - d_ao
    T_n = float(diff_d @ np.linalg.inv(V_diff) @ diff_d)
    df_k = len(d_ao)
    crit_k = float(chi2.ppf(0.95, df=df_k))
    p_val = float(1.0 - chi2.cdf(T_n, df=df_k))
    pool_sel = bool(T_n <= crit_k)
    if pool_sel:
        return d_isdm, IF_isdm_cell, True, True, T_n, p_val
    return d_ao, IF_ao_cell, True, False, T_n, p_val


def run_multistop_domain_fit(
    g: dict,
    dr_des: dict,
    Y_mat: np.ndarray,
    y_all: np.ndarray,
    cy_mask_dom: np.ndarray,
    fold_cache: dict,
    chk_masks: dict,
    psi_c_map: dict,
    w_cell: np.ndarray | None = None,
    compute_inference: bool = True,
    compute_iv_infl: bool | None = None,
    precomputed_iv_folds: list | None = None,
    warm_th_folds: list | None = None,
    return_full_iv_th: bool = False,
    seed_base: int = 20261115,
    sieve_K: int = 4,
    gs_lo: float = -6.0,
    gs_l2_extra: float = C_GS_L2,
    right_truncate_300: bool = False,
    min_codet_slope: int = 2,
    l2_det: float = 15.0,
    fixed_floors: tuple[float, float] | None = None,
    k_agg: float | None = None,
) -> dict:
    """Execute unified 5-fold cross-fitted within-season k-visit calibration across `cy_mask_dom`."""
    if compute_iv_infl is None:
        compute_iv_infl = compute_inference
    nC = dr_des["nC"]
    N_cy = dr_des["N_cy"]
    k_vis = dr_des["k_stops"]
    A_cy = dr_des["A_cy"]
    cy_cell = dr_des["cy_cell"]
    fold_cy = dr_des["fold_cy"]
    X_det_cy = dr_des["X_det_cy"]
    Phi4_cell = g["B4_cell"]
    B12_cell = g["B_cell"]
    K_opp = B12_cell.shape[1]
    Phi_K_cell = build_sieve_basis_matrix(Phi4_cell, sieve_K)
    K = Phi_K_cell.shape[1]
    n_folds = dr_des["n_folds"]

    dom_cells = np.unique(cy_cell[cy_mask_dom])
    N_dom = int(cy_mask_dom.sum())
    dom_cy_cells = cy_cell[cy_mask_dom]
    Phi_dom = Phi_K_cell[dom_cy_cells]
    B12_dom = B12_cell[dom_cy_cells]
    Phi_dom_cells = Phi_K_cell[dom_cells]
    B12_dom_cells = B12_cell[dom_cells]
    fold_dom = fold_cy[cy_mask_dom]

    rho_oof = np.zeros(N_cy, dtype="float64")
    H_oof = np.zeros(N_cy, dtype="float64")
    m_iv_oof = np.zeros(N_cy, dtype="float64")
    p_det_oof_cell = np.zeros((nC, k_vis), dtype="float64")
    X_det_cell = np.column_stack([np.ones(nC), g["x_elev"], g["x_tree"]])

    rho_store = []
    det_store = []
    overlap_folds = []
    eta_iv_folds_cell = []
    eta_sop_folds_cell = []
    b_iv_folds, b_sop_folds, cf_folds = [], [], []
    psi_beta_folds, psi_c_folds = [], []
    iv_shifts_folds = []
    full_iv_th_folds = []
    p_means_by_stop = [[] for _ in range(k_vis)]

    ratio_chk = dr_des["ratio_chk"]
    chk_cpos = dr_des["chk_cpos"]

    for kf in range(n_folds):
        tr_m = cy_mask_dom & (fold_cy != kf)
        te_m = cy_mask_dom & (fold_cy == kf)
        w_tr = None if w_cell is None else w_cell[cy_cell[tr_m]]
        n_train_cells = int(np.unique(cy_cell[tr_m]).size)
        p_floor, rho_floor = overlap_floors(n_train_cells, k=k_vis, fixed_floors=fixed_floors)
        rho_edge = np.log((1.0 - rho_floor) / rho_floor)

        th_r, invHr = fit_logit_pen(X_det_cy[tr_m], A_cy[tr_m], l2=0.5, w_obs=w_tr, lo_b0=-rho_edge, hi_b0=rho_edge)
        r_raw = expit(X_det_cy[te_m] @ th_r)
        rho_oof[te_m], in_r = guard_predictions(r_raw, rho_floor)
        rho_store.append((tr_m, te_m, th_r, invHr, r_raw, in_r))

        arms = fit_kvisit_companion_arms(
            X_det_cy[tr_m], A_cy[tr_m], Y_mat[tr_m], w_tr=w_tr, l2=l2_det, l2_int=1.0,
            p_floor=p_floor, min_codet_slope=min_codet_slope,
        )
        p_raw_te = np.column_stack([expit(X_det_cy[te_m] @ arms[r]["th"]) for r in range(k_vis)])
        h_te, p_clip_te, in_p_mat, dH_deta_te = eval_kvisit_pseudo_and_derivs(A_cy[te_m], Y_mat[te_m], p_raw_te, p_floor)
        H_oof[te_m] = h_te

        if (A_cy[te_m] > 0).any():
            for r in range(k_vis):
                p_means_by_stop[r].append(float(p_clip_te[A_cy[te_m] > 0, r].mean()))

        te_cells = dr_des["route_cells"] & (dr_des["cell_fold"] == kf)
        for r in range(k_vis):
            p_det_oof_cell[te_cells, r] = np.clip(expit(X_det_cell[te_cells] @ arms[r]["th"]), p_floor, 1.0 - p_floor)

        m_chk = chk_masks[kf]
        if w_cell is None:
            cf = float(np.mean(ratio_chk[m_chk]))
        else:
            w_chk = w_cell[chk_cpos[m_chk]]
            cf = float(np.sum(w_chk * ratio_chk[m_chk]) / np.sum(w_chk))
        cf_folds.append(cf)
        psi_c_folds.append(psi_c_map[kf])

        if precomputed_iv_folds is not None and precomputed_iv_folds[kf] is not None:
            b_iv_f, b_sop_f, psi_b_cell, sh_iv_f, th_full_f = precomputed_iv_folds[kf]
        else:
            fdat = fold_cache[kf]
            y_v_fold = y_all[fdat["orig_vr"], fdat["orig_vs"]]
            w_th_in = warm_th_folds[kf] if warm_th_folds is not None else None
            b_iv_f, b_sop_f, psi_b_cell, sh_iv_f, th_full_f = _fit_base_iv_fold(
                fdat, y_v_fold, nC, w_cell=w_cell, compute_cell_infl=bool(compute_iv_infl),
                return_iv_shifts=True, return_full_th=True, warm_th=w_th_in,
                need_sop=(w_th_in is None), gs_lo=gs_lo, gs_l2_extra=gs_l2_extra,
                right_truncate_300=right_truncate_300,
            )
        b_iv_folds.append(b_iv_f)
        b_sop_folds.append(b_sop_f)
        psi_beta_folds.append(psi_b_cell)
        iv_shifts_folds.append(sh_iv_f)
        full_iv_th_folds.append(th_full_f)

        _, eta_sop_cell, _, _, _, _ = point_convert_and_derivs(B12_cell, b_sop_f, cf, k_agg=k_agg)
        m_iv_cell, eta_iv_cell, dm_dlin_cell, deta_dlin_cell, dm_dc_cell, deta_dc_cell = point_convert_and_derivs(
            B12_cell, b_iv_f, cf, k_agg=k_agg
        )
        eta_sop_folds_cell.append(eta_sop_cell)
        eta_iv_folds_cell.append(eta_iv_cell)
        m_iv_oof[te_m] = m_iv_cell[cy_cell[te_m]]

        m_iv_raw_te = m_iv_cell[cy_cell[te_m]]
        m_iv_hits = int(((m_iv_raw_te <= 1e-5 + 1e-12) | (m_iv_raw_te >= 1.0 - 1e-5 - 1e-12)).sum())
        p_hits_tot = int((~in_p_mat).sum())
        p_fit_bnd = any(arms[r]["fit_boundary"] for r in range(k_vis))
        empty_arm = any(arms[r]["n_support"] == 0 for r in range(k_vis))
        sparse_fb = any(arms[r]["sparse_codet_fallback"] for r in range(k_vis))
        min_codet_f = int(min(arms[r]["n_codet"] for r in range(k_vis)))
        rho_bnd = on_logit_boundary(th_r, rho_floor)

        fold_audit = dict(
            fold=kf + 1,
            n_train_cells=n_train_cells,
            p_floor=round(p_floor, 6),
            rho_floor=round(rho_floor, 6),
            rho_hits=int((~in_r).sum()),
            p_hits_total=p_hits_tot,
            p_hits_by_stop=[int((~in_p_mat[:, r]).sum()) for r in range(k_vis)],
            m_iv_hits=m_iv_hits,
            rho_fit_boundary=rho_bnd,
            p_fit_boundary=p_fit_bnd,
            empty_companion_arm=empty_arm,
            sparse_codet_fallback=sparse_fb,
            min_codet_across_arms=min_codet_f,
            iv_boundary_hit=bool(sh_iv_f["iv_boundary_hit"]),
            iv_hess_pd=bool(sh_iv_f["iv_hess_pd"]),
        )
        fold_audit["active"] = bool(
            fold_audit["rho_hits"] > 0
            or fold_audit["p_hits_total"] > 0
            or fold_audit["m_iv_hits"] > 0
            or fold_audit["rho_fit_boundary"]
            or fold_audit["p_fit_boundary"]
            or fold_audit["empty_companion_arm"]
            or fold_audit["sparse_codet_fallback"]
            or fold_audit["iv_boundary_hit"]
            or (not fold_audit["iv_hess_pd"])
        )
        overlap_folds.append(fold_audit)

        det_store.append(dict(
            tr_m=tr_m, te_m=te_m, arms=arms, p_raw_te=p_raw_te, p_clip_te=p_clip_te,
            in_p_mat=in_p_mat, dH_deta_te=dH_deta_te, h_te=h_te,
            dm_dlin_cell=dm_dlin_cell, deta_dlin_cell=deta_dlin_cell,
            dm_dc_cell=dm_dc_cell, deta_dc_cell=deta_dc_cell,
            psi_b_cell=psi_b_cell, psi_c_cell=psi_c_map[kf],
        ))

    eta_sop_bar_cell = np.mean(eta_sop_folds_cell, axis=0)
    eta_iv_bar_cell = np.mean(eta_iv_folds_cell, axis=0)
    eta_off_dom_1 = eta_iv_bar_cell[dom_cy_cells]
    eta_off_dom_cells_1 = eta_iv_bar_cell[dom_cells]

    yt_ao_dom = (A_cy[cy_mask_dom] / rho_oof[cy_mask_dom]) * H_oof[cy_mask_dom]
    yt_ao_half_dom = 0.5 + (A_cy[cy_mask_dom] / rho_oof[cy_mask_dom]) * (H_oof[cy_mask_dom] - 0.5)
    C_cv_dom = (1.0 - A_cy[cy_mask_dom] / rho_oof[cy_mask_dom]) * m_iv_oof[cy_mask_dom]

    regular_nuisances = not any(f["active"] for f in overlap_folds)
    do_inf = bool(compute_inference and regular_nuisances and compute_iv_infl)
    do_exploratory_if = bool(compute_inference)

    extra_base_K = np.zeros((nC, K), dtype="float64")
    extra_ao_half_K = np.zeros((nC, K), dtype="float64")
    extra_rho_cv_K = np.zeros((nC, K), dtype="float64")
    extra_iv_yt_K = np.zeros((nC, K), dtype="float64")
    extra_aow_12 = np.zeros((nC, K_opp), dtype="float64")
    J_off_dom_cells = np.zeros((nC, len(dom_cells)), dtype="float64")

    if do_exploratory_if:
        for kf in range(n_folds):
            tr_m, te_m, th_r, invHr, r_raw, in_r = rho_store[kf]
            ds = det_store[kf]
            Phi_te = Phi_K_cell[cy_cell[te_m]]
            B12_te = B12_cell[cy_cell[te_m]]
            X_te, X_tr = X_det_cy[te_m], X_det_cy[tr_m]
            a_te, rho_te = A_cy[te_m], rho_oof[te_m]
            tr_cells = cy_cell[tr_m]
            te_cells = cy_cell[te_m]

            for r in range(k_vis):
                arm = ds["arms"][r]
                m_tr_r = arm["mask_tr"]
                if not m_tr_r.any():
                    continue
                dyt_dr_eta = (ds["dH_deta_te"][:, r]) / rho_te
                G_thr_K = (Phi_te.T * dyt_dr_eta) @ X_te / float(N_dom)
                G_thr_12 = (B12_te.T * dyt_dr_eta) @ X_te / float(N_dom)

                y_sub = Y_mat[tr_m][m_tr_r, r]
                X_sub = X_tr[m_tr_r]
                g_raw = (y_sub - expit(X_sub @ arm["th"]))[:, None] * X_sub
                g_cent = (g_raw - g_raw.mean(axis=0, keepdims=True)) / float(len(y_sub))
                psi_thr = g_cent @ arm["invH"].T
                infl_K = psi_thr @ G_thr_K.T
                infl_12 = psi_thr @ G_thr_12.T
                for kk in range(K):
                    inc = np.bincount(tr_cells[m_tr_r], weights=infl_K[:, kk], minlength=nC)
                    extra_base_K[:, kk] += inc
                    extra_ao_half_K[:, kk] += inc
                for kk in range(K_opp):
                    extra_aow_12[:, kk] += np.bincount(tr_cells[m_tr_r], weights=infl_12[:, kk], minlength=nC)

            drho = r_raw * (1.0 - r_raw) * in_r
            dyt_dr_ao = -(a_te / (rho_te ** 2)) * drho * ds["h_te"]
            dyt_dr_half = -(a_te / (rho_te ** 2)) * drho * (ds["h_te"] - 0.5)
            dyt_dr_cv = +(a_te / (rho_te ** 2)) * drho * m_iv_oof[te_m]
            G_r_ao = (Phi_te.T * dyt_dr_ao) @ X_te / float(N_dom)
            G_r_half = (Phi_te.T * dyt_dr_half) @ X_te / float(N_dom)
            G_r_cv = (Phi_te.T * dyt_dr_cv) @ X_te / float(N_dom)
            G12_r_ao = (B12_te.T * dyt_dr_ao) @ X_te / float(N_dom)

            gr_raw = (A_cy[tr_m] - expit(X_tr @ th_r))[:, None] * X_tr
            gr_cent = (gr_raw - gr_raw.mean(axis=0, keepdims=True)) / float(len(X_tr))
            psi_r = gr_cent @ invHr.T
            infl_r_ao = psi_r @ G_r_ao.T
            infl_r_half = psi_r @ G_r_half.T
            infl_r_cv = psi_r @ G_r_cv.T
            infl_r_12 = psi_r @ G12_r_ao.T
            for kk in range(K):
                extra_base_K[:, kk] += np.bincount(tr_cells, weights=infl_r_ao[:, kk], minlength=nC)
                extra_ao_half_K[:, kk] += np.bincount(tr_cells, weights=infl_r_half[:, kk], minlength=nC)
                extra_rho_cv_K[:, kk] += np.bincount(tr_cells, weights=infl_r_cv[:, kk], minlength=nC)
            for kk in range(K_opp):
                extra_aow_12[:, kk] += np.bincount(tr_cells, weights=infl_r_12[:, kk], minlength=nC)

            if compute_iv_infl:
                dyt_dm_te = 1.0 - a_te / rho_te
                dm_dlin_te = ds["dm_dlin_cell"][te_cells]
                G_b_yt = (Phi_te.T * (dyt_dm_te * dm_dlin_te)) @ B12_cell[te_cells] / float(N_dom)
                extra_iv_yt_K += ds["psi_b_cell"] @ G_b_yt.T

                dm_dc_te = ds["dm_dc_cell"][te_cells]
                G_c_yt = (Phi_te.T @ (dyt_dm_te * dm_dc_te)) / float(N_dom)
                extra_iv_yt_K += np.outer(ds["psi_c_cell"], G_c_yt)

                _, _, _, deta_dlin_q, _, deta_dc_q = point_convert_and_derivs(B12_dom_cells, b_iv_folds[kf], cf_folds[kf], k_agg=k_agg)
                J_b_q = (B12_dom_cells * deta_dlin_q[:, None]) / float(n_folds)
                J_off_dom_cells += ds["psi_b_cell"] @ J_b_q.T
                J_off_dom_cells += np.outer(ds["psi_c_cell"], deta_dc_q / float(n_folds))

    def build_extra_off_K(w_dom_vec: np.ndarray, lam_off: float) -> np.ndarray:
        if (not do_exploratory_if) or (not compute_iv_infl) or lam_off == 0.0:
            return np.zeros((nC, K), dtype="float64")
        out_off = np.zeros((nC, K), dtype="float64")
        for kf in range(n_folds):
            ds = det_store[kf]
            deta_dlin_dom = ds["deta_dlin_cell"][dom_cy_cells]
            G_b_off = -(Phi_dom.T * (lam_off * w_dom_vec * deta_dlin_dom / float(n_folds))) @ B12_dom / float(N_dom)
            out_off += ds["psi_b_cell"] @ G_b_off.T
            deta_dc_dom = ds["deta_dc_cell"][dom_cy_cells]
            G_c_off = -(Phi_dom.T @ (lam_off * w_dom_vec * deta_dc_dom / float(n_folds))) / float(N_dom)
            out_off += np.outer(ds["psi_c_cell"], G_c_off)
        return out_off

    d_ao, Q_inv_ao, S_cell_ao, info_ao = solve_sieve_clustered(
        Phi_dom, np.zeros(N_dom), yt_ao_dom, dom_cy_cells, nC,
        extra_cell_scores_all=(extra_base_K if do_exploratory_if else None), w_cell=w_cell, c_lam=C_LAM,
    )
    d_ao_half, Q_inv_ao_half, S_cell_ao_half, info_ao_half = solve_sieve_clustered(
        Phi_dom, np.zeros(N_dom), yt_ao_half_dom, dom_cy_cells, nC,
        extra_cell_scores_all=(extra_ao_half_K if do_exploratory_if else None), w_cell=w_cell, c_lam=C_LAM,
    )

    psi_ao_dom_rows = expit(Phi_dom @ d_ao)
    w_ao_dom_rows = psi_ao_dom_rows * (1.0 - psi_ao_dom_rows)
    Q_ao_pt = (Phi_dom.T * w_ao_dom_rows) @ Phi_dom / float(N_dom) + (C_LAM / float(N_dom)) * np.eye(K)
    Q_inv_ao_pt = np.linalg.inv(Q_ao_pt)

    rows_ao_0 = Phi_dom * ((yt_ao_dom - psi_ao_dom_rows) / float(N_dom))[:, None]
    S0_pt = np.column_stack([np.bincount(dom_cy_cells, weights=rows_ao_0[:, k], minlength=nC) for k in range(K)])
    rows_cv = Phi_dom * (C_cv_dom / float(N_dom))[:, None]
    SC_pt = np.column_stack([np.bincount(dom_cy_cells, weights=rows_cv[:, k], minlength=nC) for k in range(K)])
    rows_off = Phi_dom * (-w_ao_dom_rows * eta_off_dom_1 / float(N_dom))[:, None]
    Soff_pt = np.column_stack([np.bincount(dom_cy_cells, weights=rows_off[:, k], minlength=nC) for k in range(K)])

    v0 = (S0_pt @ Q_inv_ao_pt.T) @ Phi_dom_cells.T
    v0 -= v0.mean(axis=0, keepdims=True)
    v_cv = (SC_pt @ Q_inv_ao_pt.T) @ Phi_dom_cells.T
    v_cv -= v_cv.mean(axis=0, keepdims=True)
    denom_cv = float(np.sum(v_cv ** 2))
    lam_cv_raw = -float(np.sum(v0 * v_cv)) / max(denom_cv, 1e-14)
    lam_cv_hat = float(np.clip(lam_cv_raw, 0.0, 1.0))
    psi_lam_cv = (
        -(np.sum(v0 * v_cv, axis=1) + lam_cv_hat * np.sum(v_cv ** 2, axis=1)) / max(denom_cv, 1e-14)
        if (0.0 < lam_cv_raw < 1.0) else np.zeros(nC, dtype="float64")
    )
    psi_lam_cv -= psi_lam_cv.mean()

    proj_off_vec = Q_inv_ao_pt @ ((Phi_dom.T @ (w_ao_dom_rows * eta_off_dom_1)) / float(N_dom))
    v_coupled = ((SC_pt + Soff_pt) @ Q_inv_ao_pt.T) @ Phi_dom_cells.T
    unproj_dom = eta_off_dom_cells_1 - Phi_dom_cells @ proj_off_vec
    v_coupled[dom_cells] += (unproj_dom[None, :] - np.mean(unproj_dom)) / float(len(dom_cells))
    v_coupled -= v_coupled.mean(axis=0, keepdims=True)
    denom_cvar = float(np.sum(v_coupled ** 2))
    lam_cvar_raw = -float(np.sum(v0 * v_coupled)) / max(denom_cvar, 1e-14)
    lam_cvar_hat = float(np.clip(lam_cvar_raw, 0.0, 1.0))
    psi_lam_cvar = (
        -(np.sum(v0 * v_coupled, axis=1) + lam_cvar_hat * np.sum(v_coupled ** 2, axis=1)) / max(denom_cvar, 1e-14)
        if (0.0 < lam_cvar_raw < 1.0) else np.zeros(nC, dtype="float64")
    )
    psi_lam_cvar -= psi_lam_cvar.mean()

    def eval_weighted_arm(
        lam_off: float,
        lam_cv: float,
        seed_val: int,
        psi_lam: np.ndarray | None = None,
        coupled_lam: bool = False,
    ) -> dict:
        eta_off_d = lam_off * eta_off_dom_1
        yt_d = yt_ao_dom + lam_cv * C_cv_dom
        d0, _, _, _ = solve_sieve_clustered(Phi_dom, eta_off_d, yt_d, dom_cy_cells, nC, w_cell=w_cell, c_lam=C_LAM)
        p0_rows = expit(eta_off_d + Phi_dom @ d0)
        w0_rows = p0_rows * (1.0 - p0_rows)

        extra_tot = None
        if do_exploratory_if and compute_iv_infl:
            extra_tot = extra_base_K + lam_cv * (extra_rho_cv_K + extra_iv_yt_K) + build_extra_off_K(w0_rows, lam_off)
            if psi_lam is not None and np.any(psi_lam != 0.0):
                G_lam = (Phi_dom.T @ (C_cv_dom - w0_rows * eta_off_dom_1 if coupled_lam else C_cv_dom)) / float(N_dom)
                extra_tot = extra_tot + np.outer(psi_lam, G_lam)

        d_hat, Q_inv_hat, S_cell_hat, info_hat = solve_sieve_clustered(
            Phi_dom, eta_off_d, yt_d, dom_cy_cells, nC, extra_cell_scores_all=extra_tot, w_cell=w_cell, c_lam=C_LAM
        )
        eta_all_cells = lam_off * eta_iv_bar_cell + Phi_K_cell @ d_hat
        psi_all_cells = expit(eta_all_cells)
        eta_dom_c = eta_all_cells[dom_cells]
        psi_dom_c = psi_all_cells[dom_cells]

        U_dom = None
        if do_exploratory_if and compute_iv_infl and info_hat["interior_root"]:
            U_dom = (S_cell_hat @ Q_inv_hat.T) @ Phi_dom_cells.T
            if lam_off != 0.0:
                U_dom = U_dom + lam_off * J_off_dom_cells
            if coupled_lam and psi_lam is not None and np.any(psi_lam != 0.0):
                U_dom = U_dom + np.outer(psi_lam, eta_off_dom_cells_1)

        strict_ok = bool(do_inf and info_hat["interior_root"])
        se_eta, c_u, pw_w, un_w = eval_bands_from_cell_query_if(eta_dom_c, U_dom, strict_ok, seed_val)
        _, _, pw_w_exp, un_w_exp = eval_bands_from_cell_query_if(eta_dom_c, U_dom, bool(do_exploratory_if and compute_iv_infl and info_hat["interior_root"]), seed_val)
        mean_dom, se_fg, se_sp = domain_mean_and_ses(psi_dom_c, U_dom, dom_cells, nC, strict_ok)
        return dict(
            delta=d_hat, Q_inv=Q_inv_hat, S_cell=S_cell_hat, info=info_hat,
            lam_off=float(lam_off), lam_cv=float(lam_cv),
            eta_all_cells=eta_all_cells, psi_all_cells=psi_all_cells,
            eta_dom_cells=eta_dom_c, psi_dom_cells=psi_dom_c,
            U_dom=U_dom, se_eta=se_eta, c_unif=c_u,
            pw_width=pw_w, unif_width=un_w,
            pw_width_exploratory=pw_w_exp, unif_width_exploratory=un_w_exp,
            mean_dom=mean_dom, se_mean_dom=se_fg, se_mean_dom_superpop=se_sp,
        )

    arm_ivdr = eval_weighted_arm(1.0, 1.0, seed_base)
    arm_mv = eval_weighted_arm(lam_cvar_hat, lam_cvar_hat, seed_base, psi_lam=psi_lam_cvar, coupled_lam=True)
    arm_ppi = eval_weighted_arm(0.0, lam_cv_hat, seed_base + 2, psi_lam=psi_lam_cv, coupled_lam=False)
    arm_shrunk035 = eval_weighted_arm(0.35, 0.35, seed_base)

    ao_nuis_ok = not any(
        f["rho_hits"] > 0 or f["p_hits_total"] > 0 or f["rho_fit_boundary"]
        or f["p_fit_boundary"] or f["empty_companion_arm"] or f["sparse_codet_fallback"]
        for f in overlap_folds
    )
    ao_strict_ok = bool(compute_inference and ao_nuis_ok and info_ao["interior_root"])
    U_ao_dom = ((S_cell_ao @ Q_inv_ao.T) @ Phi_dom_cells.T) if (do_exploratory_if and info_ao["interior_root"]) else None
    eta_ao_all = Phi_K_cell @ d_ao
    psi_ao_all = expit(eta_ao_all)
    _, _, bw_pw_ao, bw_unif_ao = eval_bands_from_cell_query_if(eta_ao_all[dom_cells], U_ao_dom, ao_strict_ok, seed_base + 2)
    mean_ao_dom, se_ao_fg, se_ao_sp = domain_mean_and_ses(psi_ao_all[dom_cells], U_ao_dom, dom_cells, nC, ao_strict_ok)

    ao_half_ok = bool(compute_inference and ao_nuis_ok and info_ao_half["interior_root"])
    U_ao_half_dom = ((S_cell_ao_half @ Q_inv_ao_half.T) @ Phi_dom_cells.T) if (do_exploratory_if and info_ao_half["interior_root"]) else None
    eta_ao_half_all = Phi_K_cell @ d_ao_half
    psi_ao_half_all = expit(eta_ao_half_all)
    _, _, bw_pw_ao_half, bw_unif_ao_half = eval_bands_from_cell_query_if(eta_ao_half_all[dom_cells], U_ao_half_dom, ao_half_ok, seed_base + 3)
    mean_ao_half_dom, se_ao_half_fg, _ = domain_mean_and_ses(psi_ao_half_all[dom_cells], U_ao_half_dom, dom_cells, nC, ao_half_ok)

    d_aow, Q_inv_aow, S_cell_aow, info_aow = solve_sieve_clustered(
        B12_dom, np.zeros(N_dom), yt_ao_dom, dom_cy_cells, nC,
        extra_cell_scores_all=(extra_aow_12 if do_exploratory_if else None), w_cell=w_cell, c_lam=C_LAM,
    )
    aow_strict_ok = bool(compute_inference and ao_nuis_ok and info_aow["interior_root"])
    U_aow_dom = ((S_cell_aow @ Q_inv_aow.T) @ B12_dom_cells.T) if (do_exploratory_if and info_aow["interior_root"]) else None
    eta_aow_all = B12_cell @ d_aow
    psi_aow_all = expit(eta_aow_all)
    _, _, bw_pw_aow, bw_unif_aow = eval_bands_from_cell_query_if(eta_aow_all[dom_cells], U_aow_dom, aow_strict_ok, seed_base + 6)
    mean_aow_dom, se_aow_fg, _ = domain_mean_and_ses(psi_aow_all[dom_cells], U_aow_dom, dom_cells, nC, aow_strict_ok)

    c_grid = np.geomspace(0.5, 1000.0, 40)
    cv_losses = []
    for c_val in c_grid:
        oof_l = 0.0
        for kf in range(n_folds):
            tr_cv = fold_dom != kf
            te_cv = fold_dom == kf
            ntr = max(int(tr_cv.sum()), 1)
            lvec = np.r_[0.5, np.repeat(c_val, K_opp - 1)] / float(ntr)
            d_tr = solve_ridge_vec(B12_dom[tr_cv], yt_ao_dom[tr_cv], lvec)
            eta_te = B12_dom[te_cv] @ d_tr
            oof_l += float(np.sum(np.logaddexp(0.0, eta_te) - yt_ao_dom[te_cv] * eta_te))
        cv_losses.append(oof_l)
    c_best = float(c_grid[int(np.argmin(cv_losses))])
    lam_cv_vec = np.r_[0.5, np.repeat(c_best, K_opp - 1)] / float(N_dom)
    d_cv12 = solve_ridge_vec(B12_dom, yt_ao_dom, lam_cv_vec)
    p_cv_dom = expit(B12_dom @ d_cv12)
    lam_base = C_LAM / float(N_dom)
    Q_base_at_cv = (B12_dom.T * (p_cv_dom * (1.0 - p_cv_dom))) @ B12_dom / float(N_dom) + lam_base * np.eye(K_opp)
    g_base_at_cv = (B12_dom.T @ (p_cv_dom - yt_ao_dom)) / float(N_dom) + lam_base * d_cv12
    d_deb12 = np.clip(d_cv12 - np.linalg.solve(Q_base_at_cv + 1e-12 * np.eye(K_opp), g_base_at_cv), -M_BOUND, M_BOUND)

    psi_cv12_all = expit(B12_cell @ d_cv12)
    psi_deb12_all = expit(B12_cell @ d_deb12)
    cv12_int = bool(ao_nuis_ok and np.max(np.abs(d_cv12)) < M_BOUND - 1e-4)
    deb12_int = bool(ao_nuis_ok and np.max(np.abs(d_deb12)) < M_BOUND - 1e-4)
    pw_cv12 = un_cv12 = pw_deb12 = un_deb12 = None
    U_deb12_dom = None
    if compute_inference:
        if cv12_int:
            Q_cv = (B12_dom.T * (p_cv_dom * (1.0 - p_cv_dom))) @ B12_dom / float(N_dom) + np.diag(lam_cv_vec)
            s_raw_cv = B12_dom * ((yt_ao_dom - p_cv_dom)[:, None])
            s_cent_cv = (s_raw_cv - s_raw_cv.mean(axis=0, keepdims=True)) / float(N_dom)
            S_cv12 = np.column_stack([np.bincount(dom_cy_cells, weights=s_cent_cv[:, k], minlength=nC) for k in range(K_opp)]) + extra_aow_12
            U_cv12 = (S_cv12 @ np.linalg.inv(Q_cv).T) @ B12_dom_cells.T
            _, _, pw_cv12, un_cv12 = eval_bands_from_cell_query_if(B12_dom_cells @ d_cv12, U_cv12, True, seed_base + 6)
        if deb12_int:
            p_deb_dom = expit(B12_dom @ d_deb12)
            Q_deb = (B12_dom.T * (p_deb_dom * (1.0 - p_deb_dom))) @ B12_dom / float(N_dom) + lam_base * np.eye(K_opp)
            s_raw_deb = B12_dom * ((yt_ao_dom - p_deb_dom)[:, None])
            s_cent_deb = (s_raw_deb - s_raw_deb.mean(axis=0, keepdims=True)) / float(N_dom)
            S_deb12 = np.column_stack([np.bincount(dom_cy_cells, weights=s_cent_deb[:, k], minlength=nC) for k in range(K_opp)]) + extra_aow_12
            U_deb12_dom = (S_deb12 @ np.linalg.inv(Q_deb).T) @ B12_dom_cells.T
            _, _, pw_deb12, un_deb12 = eval_bands_from_cell_query_if(B12_dom_cells @ d_deb12, U_deb12_dom, True, seed_base + 6)

    def eval_query_curve_and_bands(Phi4_q: np.ndarray, is_ivdr: bool, seed_boot: int, B12_q: np.ndarray | None = None):
        Phi_K_q = build_sieve_basis_matrix(Phi4_q, sieve_K)
        if B12_q is None:
            B12_q = build_12_query_from_phi4(g, Phi4_q, terrain_only=g["terrain_only_iv"])
        if is_ivdr:
            eta_folds_q, deta_dlin_q_list, deta_dc_q_list = [], [], []
            for kf in range(n_folds):
                _, eta_q_f, _, deta_dlin_q, _, deta_dc_q = point_convert_and_derivs(B12_q, b_iv_folds[kf], cf_folds[kf], k_agg=k_agg)
                eta_folds_q.append(eta_q_f)
                deta_dlin_q_list.append(deta_dlin_q)
                deta_dc_q_list.append(deta_dc_q)
            eta_off_q = np.mean(eta_folds_q, axis=0)
            eta_q = eta_off_q + Phi_K_q @ arm_ivdr["delta"]
            psi_q = expit(eta_q)
            if not (do_inf and arm_ivdr["info"]["interior_root"]):
                return eta_q, psi_q, None, None, None
            U_q = (arm_ivdr["S_cell"] @ arm_ivdr["Q_inv"].T) @ Phi_K_q.T
            for kf in range(n_folds):
                J_b_q = (B12_q * deta_dlin_q_list[kf][:, None]) / float(n_folds)
                U_q += psi_beta_folds[kf] @ J_b_q.T
                U_q += np.outer(psi_c_folds[kf], deta_dc_q_list[kf] / float(n_folds))
            se_q, c_u_q, _, _ = eval_bands_from_cell_query_if(eta_q, U_q, True, seed_boot)
            return eta_q, psi_q, se_q, c_u_q, U_q

        eta_q = Phi_K_q @ d_ao
        psi_q = expit(eta_q)
        if not ao_strict_ok:
            return eta_q, psi_q, None, None, None
        U_q = (S_cell_ao @ Q_inv_ao.T) @ Phi_K_q.T
        se_q, c_u_q, _, _ = eval_bands_from_cell_query_if(eta_q, U_q, True, seed_boot)
        return eta_q, psi_q, se_q, c_u_q, U_q

    out_dict = dict(
        overlap_folds=overlap_folds,
        regular_nuisances=regular_nuisances,
        ao_nuis_ok=ao_nuis_ok,
        dom_cells=dom_cells,
        p_det_oof_cell=p_det_oof_cell,
        p_means_by_stop=[float(np.mean(pm)) if pm else None for pm in p_means_by_stop],
        eta_sop_bar_cell=eta_sop_bar_cell,
        eta_iv_bar_cell=eta_iv_bar_cell,
        b_sop_folds=b_sop_folds,
        b_iv_folds=b_iv_folds,
        cf_folds=cf_folds,
        iv_shifts_folds=iv_shifts_folds,
        ivdr=arm_ivdr,
        ivdr_mv=arm_mv,
        ppi=arm_ppi,
        ivdr_shrunk035=arm_shrunk035,
        lam_cvar_hat=lam_cvar_hat,
        lam_cv_hat=lam_cv_hat,
        d_ao=d_ao, info_ao=info_ao, eta_ao_all=eta_ao_all, psi_ao_all=psi_ao_all,
        U_ao_dom=U_ao_dom, bw_pw_ao=bw_pw_ao, bw_unif_ao=bw_unif_ao,
        mean_ao_dom=mean_ao_dom, se_mean_ao_dom=se_ao_fg, se_mean_ao_dom_superpop=se_ao_sp,
        d_ao_half=d_ao_half, psi_ao_half_all=psi_ao_half_all,
        bw_pw_ao_half=bw_pw_ao_half, bw_unif_ao_half=bw_unif_ao_half,
        mean_ao_half_dom=mean_ao_half_dom, se_mean_ao_half_dom=se_ao_half_fg,
        d_aow=d_aow, info_aow=info_aow, eta_aow_all=eta_aow_all, psi_aow_all=psi_aow_all,
        U_aow_dom=U_aow_dom, bw_pw_aow=bw_pw_aow, bw_unif_aow=bw_unif_aow,
        mean_aow_dom=mean_aow_dom, se_mean_aow_dom=se_aow_fg,
        ao_12_ridgecv=dict(
            c_lam_selected=round(c_best, 4),
            cv_interior=cv12_int,
            deb_interior=deb12_int,
            psi_cv_all=psi_cv12_all,
            psi_deb_all=psi_deb12_all,
            U_deb_dom=U_deb12_dom,
            eta_deb_dom=B12_dom_cells @ d_deb12,
            pw_width_naive=pw_cv12,
            unif_width_naive=un_cv12,
            pw_width_debiased=pw_deb12,
            unif_width_debiased=un_deb12,
            mean_dom_cv=float(np.mean(psi_cv12_all[dom_cells])),
            mean_dom_deb=float(np.mean(psi_deb12_all[dom_cells])),
        ),
        eval_query_fn=eval_query_curve_and_bands,
    )
    if return_full_iv_th:
        out_dict["precomputed_iv_folds"] = [
            (b_iv_folds[kf], b_sop_folds[kf], psi_beta_folds[kf], iv_shifts_folds[kf], full_iv_th_folds[kf])
            for kf in range(n_folds)
        ]
        out_dict["full_iv_th_folds"] = full_iv_th_folds
    return out_dict


def fit_species_complete(
    g: dict,
    dr_des: dict,
    code: str,
    guild: str,
    common: str,
    aou_of: dict,
    Z_sp_cell: np.ndarray,
    sp_sel_aux: dict,
    sieve_K: int = 4,
    min_est_codet: int = 10,
    include_spatial_isdm: bool = True,
    precomputed_iv_entry: dict | None = None,
) -> dict:
    """Complete leak-free screening, full-decade estimation/inference, and temporal hold-out evaluation."""
    Y_mat = extract_species_stop_matrix(g, dr_des, code, aou_of)

    nC = dr_des["nC"]
    A_cy = dr_des["A_cy"]
    cy_cell = dr_des["cy_cell"]
    cy_year = dr_des["cy_year"]
    route_cells = dr_des["route_cells"]
    in_route_dom = route_cells[cy_cell]
    hold_cy_mask = in_route_dom & np.isin(cy_year, list(dr_des["est_years"]))
    bench_cy_mask = in_route_dom & np.isin(cy_year, list(dr_des["bench_years"]))

    est_surveyed = hold_cy_mask & (A_cy > 0)
    full_surveyed = in_route_dom & (A_cy > 0)
    bench_surveyed = bench_cy_mask & (A_cy > 0)

    n_codet_est = int((np.sum(Y_mat[est_surveyed] > 0, axis=1) >= 2).sum())
    n_codet_full = int((np.sum(Y_mat[full_surveyed] > 0, axis=1) >= 2).sum())
    n_codet_bench = int((np.sum(Y_mat[bench_surveyed] > 0, axis=1) >= 2).sum())
    n_any_est = int((np.max(Y_mat[est_surveyed], axis=1) > 0).sum())
    n_any_full = int((np.max(Y_mat[full_surveyed], axis=1) > 0).sum())
    n_any_bench = int((np.max(Y_mat[bench_surveyed], axis=1) > 0).sum())

    fold_cy = dr_des["fold_cy"]
    min_fold_codet_est = min(
        int((np.sum(Y_mat[est_surveyed & (fold_cy != kf)] > 0, axis=1) >= 2).sum())
        for kf in range(dr_des["n_folds"])
    )

    eligible_est6yr = bool(n_codet_est >= min_est_codet and min_fold_codet_est >= 2)
    min_dec_equiv = int(round(min_est_codet * (10.0 / 6.0)))
    eligible_decade10yr = bool(n_codet_full >= min_dec_equiv)

    if not eligible_est6yr:
        return dict(
            code=code, guild=guild, common=common,
            usable=False,
            eligible_est6yr=eligible_est6yr,
            eligible_decade10yr=eligible_decade10yr,
            n_codet_est6yr=n_codet_est,
            n_codet_full10yr=n_codet_full,
            n_codet_bench4yr=n_codet_bench,
            min_fold_codet_est6yr=min_fold_codet_est,
            n_any_det_est6yr=n_any_est,
            n_any_det_full10yr=n_any_full,
        )

    y_all = species_arrays(g, code)
    # Untouched external stops {5, 6} (same 2-stop 1.01 km^2 support) for external spatial-segment check
    Y_ext56 = extract_species_stop_matrix(g, dr_des, code, aou_of, stop_groups=[[1, 2, 3, 4], [5, 6]])

    pre_full = precomputed_iv_entry["full"] if precomputed_iv_entry is not None else None
    pre_hold = precomputed_iv_entry["hold"] if precomputed_iv_entry is not None else None

    full_fit = run_multistop_domain_fit(
        g, dr_des, Y_mat, y_all,
        cy_mask_dom=in_route_dom,
        fold_cache=dr_des["fold_cache_full"],
        chk_masks=dr_des["chk_masks_full"],
        psi_c_map=dr_des["psi_c_full"],
        compute_inference=True,
        compute_iv_infl=True,
        precomputed_iv_folds=pre_full,
        seed_base=20261115,
        sieve_K=sieve_K,
    )

    B12_rc = g["B_cell"][route_cells]
    nsdm_eta_folds_dom = []
    for kf_b in range(dr_des["n_folds"]):
        fdat_b = dr_des["fold_cache_full"][kf_b]
        cf_b = float(dr_des["c_phys_full"][kf_b])
        yv_b = y_all[fdat_b["orig_vr"], fdat_b["orig_vs"]]
        Ds_fb = (np.bincount(fdat_b["vr_sel"], weights=yv_b, minlength=len(fdat_b["B_sel"])) > 0).astype(float)
        th_nsdm_b, _ = fit_logit_pen(fdat_b["B_sel"], Ds_fb, l2=0.1)
        _, nsdm_eta_b, _, _, _, _ = point_convert_and_derivs(B12_rc, th_nsdm_b, cf_b)
        nsdm_eta_folds_dom.append(nsdm_eta_b)
    sop_pt_dom = expit(full_fit["eta_sop_bar_cell"][route_cells])
    nsdm_pt_dom = expit(np.mean(nsdm_eta_folds_dom, axis=0))
    opp_baselines = dict(
        nsdm_pt_mean=round(float(np.mean(nsdm_pt_dom)), 4),
        sop_pt_mean=round(float(np.mean(sop_pt_dom)), 4),
    )

    Phi_dom_cells = build_sieve_basis_matrix(g["B4_cell"][route_cells], sieve_K)
    d_isdm_full, IF_isdm_full, ok_isdm_full = fit_isdm_multistop(
        g, dr_des, dr_des["opp_full"], y_all, Y_mat, in_route_dom, compute_inference=True, sieve_K=sieve_K
    )
    U_isdm_full = (IF_isdm_full @ Phi_dom_cells.T) if ok_isdm_full else None
    _, _, bw_pw_isdm, bw_unif_isdm = eval_bands_from_cell_query_if(Phi_dom_cells @ d_isdm_full, U_isdm_full, ok_isdm_full, 20261415)
    mean_isdm_dom, se_isdm_dom, _ = domain_mean_and_ses(
        expit(Phi_dom_cells @ d_isdm_full), U_isdm_full, full_fit["dom_cells"], nC, ok_isdm_full
    )

    d_isdm_fl020_full, IF_isdm_fl020_full, ok_isdm_fl020_full = fit_isdm_multistop(
        g, dr_des, dr_des["opp_full"], y_all, Y_mat, in_route_dom,
        compute_inference=True, sieve_K=sieve_K, lo_b0_override=float(np.log(0.20 / 0.80))
    )
    U_isdm_fl020 = (IF_isdm_fl020_full @ Phi_dom_cells.T) if ok_isdm_fl020_full else None
    _, _, _, bw_unif_isdm_fl020 = eval_bands_from_cell_query_if(
        Phi_dom_cells @ d_isdm_fl020_full, U_isdm_fl020, ok_isdm_fl020_full, 20261415
    )

    pinv_BK = np.linalg.pinv(Phi_dom_cells)
    IF_ao_full = (full_fit["U_ao_dom"] @ pinv_BK.T) if full_fit["U_ao_dom"] is not None else np.zeros((nC, sieve_K))
    d_edi_full, IF_edi_full, ok_edi_full, pool_edi_full, T_edi_full, p_edi_full = compute_edi_from_arms(
        d_isdm_full, IF_isdm_full, ok_isdm_full,
        full_fit["d_ao"], IF_ao_full, full_fit["U_ao_dom"] is not None,
    )
    U_edi_full = (IF_edi_full @ Phi_dom_cells.T) if ok_edi_full else None
    _, _, bw_pw_edi, bw_unif_edi = eval_bands_from_cell_query_if(Phi_dom_cells @ d_edi_full, U_edi_full, ok_edi_full, 20261416)
    mean_edi_dom, se_edi_dom, _ = domain_mean_and_ses(
        expit(Phi_dom_cells @ d_edi_full), U_edi_full, full_fit["dom_cells"], nC, ok_edi_full
    )

    hold_fit = run_multistop_domain_fit(
        g, dr_des, Y_mat, y_all,
        cy_mask_dom=hold_cy_mask,
        fold_cache=dr_des["fold_cache_hold"],
        chk_masks=dr_des["chk_masks_hold"],
        psi_c_map=dr_des["psi_c_holdout"],
        compute_inference=True,
        compute_iv_infl=False,
        precomputed_iv_folds=pre_hold,
        seed_base=20261216,
        sieve_K=sieve_K,
    )
    d_isdm_hold, IF_isdm_hold, ok_isdm_hold = fit_isdm_multistop(
        g, dr_des, dr_des["opp_hold"], y_all, Y_mat, hold_cy_mask, compute_inference=True, sieve_K=sieve_K
    )
    d_isdm_fl020_hold, _, _ = fit_isdm_multistop(
        g, dr_des, dr_des["opp_hold"], y_all, Y_mat, hold_cy_mask,
        compute_inference=False, sieve_K=sieve_K, lo_b0_override=float(np.log(0.20 / 0.80))
    )
    IF_ao_hold = (hold_fit["U_ao_dom"] @ pinv_BK.T) if hold_fit["U_ao_dom"] is not None else np.zeros((nC, sieve_K))
    d_edi_hold, _, _, pool_edi_hold, T_edi_hold, p_edi_hold = compute_edi_from_arms(
        d_isdm_hold, IF_isdm_hold, ok_isdm_hold,
        hold_fit["d_ao"], IF_ao_hold, hold_fit["U_ao_dom"] is not None,
    )

    sp_isdm_res = ps_sp_isdm_res = None
    if include_spatial_isdm and sieve_K == 4:
        sp_isdm_res = fit_spatial_isdm_multistop(
            g, dr_des, dr_des["opp_hold"], Z_sp_cell,
            sp_sel_aux["Q_sel_est"], sp_sel_aux["Z_sel_est"], sp_sel_aux["s_bin_est"], sp_sel_aux["th_sel_ws"],
            y_all, Y_mat, hold_cy_mask, preferential=False,
        )
        ps_sp_isdm_res = fit_spatial_isdm_multistop(
            g, dr_des, dr_des["opp_hold"], Z_sp_cell,
            sp_sel_aux["Q_sel_est"], sp_sel_aux["Z_sel_est"], sp_sel_aux["s_bin_est"], sp_sel_aux["th_sel_ws"],
            y_all, Y_mat, hold_cy_mask, preferential=True,
        )

    Phi_all_K = build_sieve_basis_matrix(g["B4_cell"], sieve_K)
    bench_rows = np.where(bench_surveyed)[0]
    bench_cells_uniq = np.unique(cy_cell[bench_rows])
    static_bench = fit_static_mackenzie_benchmark(
        g["B4_cell"][cy_cell[bench_rows]], dr_des["X_det_cy"][bench_rows], Y_mat[bench_rows]
    )
    static_full = fit_static_mackenzie_benchmark(
        g["B4_cell"][cy_cell[full_surveyed]], dr_des["X_det_cy"][full_surveyed], Y_mat[full_surveyed]
    )
    pt_hold = static_bench["eval_fn"](g["B4_cell"][bench_cells_uniq])

    psi_sop_all_h = expit(hold_fit["eta_sop_bar_cell"])
    psi_miv_all_h = expit(hold_fit["eta_iv_bar_cell"])
    psi_isdm_all_h = expit(Phi_all_K @ d_isdm_hold)
    psi_isdm_fl020_all_h = expit(Phi_all_K @ d_isdm_fl020_hold)
    psi_edi_all_h = expit(Phi_all_K @ d_edi_hold)
    psi_ao_all_h = hold_fit["psi_ao_all"]
    psi_ao_half_all_h = hold_fit["psi_ao_half_all"]
    psi_aow_all_h = hold_fit["psi_aow_all"]
    psi_ao12_cv_all_h = hold_fit["ao_12_ridgecv"]["psi_cv_all"]
    psi_ao12_deb_all_h = hold_fit["ao_12_ridgecv"]["psi_deb_all"]
    psi_ppi_all_h = hold_fit["ppi"]["psi_all_cells"]
    psi_ivdr_all_h = hold_fit["ivdr"]["psi_all_cells"]
    psi_ivdr_mv_all_h = hold_fit["ivdr_mv"]["psi_all_cells"]
    psi_ivdr_035_all_h = hold_fit["ivdr_shrunk035"]["psi_all_cells"]

    ic_bench = cy_cell[bench_rows]
    n_holdout_route_years = int(len(bench_rows))
    n_holdout_cells = int(len(bench_cells_uniq))
    assert n_holdout_route_years > 0 and n_holdout_cells > 0

    k_vis = dr_des["k_stops"]
    pdet_bench_mat = hold_fit["p_det_oof_cell"][ic_bench]
    Y_bench_mat = Y_mat[bench_rows]

    # Untouched external stops {5, 6} conditional detection estimated on est_years given Stops 1-4
    X_det_cell = np.column_stack([np.ones(nC), g["x_elev"], g["x_tree"]])
    pdet_ext56_oof_cell = np.zeros(nC, dtype="float64")
    for kf in range(dr_des["n_folds"]):
        tr_m = hold_cy_mask & (fold_cy != kf)
        te_c = route_cells & (dr_des["cell_fold"] == kf)
        n_tr_c = int(np.unique(cy_cell[tr_m]).size)
        p_fl_ext, _ = overlap_floors(n_tr_c, k=2)
        lo_ext = float(np.log(p_fl_ext / (1.0 - p_fl_ext)))
        m_14 = (A_cy[tr_m] > 0) & (Y_ext56[tr_m, 0] > 0)
        if m_14.sum() > 0:
            th_ext, _ = fit_logit_pen(dr_des["X_det_cy"][tr_m][m_14], Y_ext56[tr_m][m_14, 1], l2=15.0, l2_int=1.0, lo_b0=lo_ext, hi_b0=-lo_ext)
            pdet_ext56_oof_cell[te_c] = np.clip(expit(X_det_cell[te_c] @ th_ext), p_fl_ext, 1.0 - p_fl_ext)
        else:
            pdet_ext56_oof_cell[te_c] = p_fl_ext
    y_bench_ext56 = Y_ext56[bench_rows, 1]
    pdet_bench_ext56 = pdet_ext56_oof_cell[ic_bench]

    def _score_multistop(psi_vec_all: np.ndarray):
        qv_mat = np.clip(psi_vec_all[ic_bench][:, None] * pdet_bench_mat, 1e-6, 1.0 - 1e-6)
        bv_mat = (Y_bench_mat - qv_mat) ** 2
        lv_mat = -(Y_bench_mat * np.log(qv_mat) + (1.0 - Y_bench_mat) * np.log(1.0 - qv_mat))
        bv_ry = bv_mat.mean(axis=1)
        lv_ry = lv_mat.mean(axis=1)
        bv_v1 = bv_mat[:, 0]
        lv_v1 = lv_mat[:, 0]
        qv_ext = np.clip(psi_vec_all[ic_bench] * pdet_bench_ext56, 1e-6, 1.0 - 1e-6)
        bv_ext = (y_bench_ext56 - qv_ext) ** 2
        lv_ext = -(y_bench_ext56 * np.log(qv_ext) + (1.0 - y_bench_ext56) * np.log(1.0 - qv_ext))
        return bv_ry, lv_ry, bv_v1, lv_v1, bv_ext, lv_ext

    def _cl_se_ry(dv_ry: np.ndarray) -> float:
        cs = np.array([dv_ry[ic_bench == uc].sum() for uc in bench_cells_uniq]) / float(len(dv_ry))
        return float(np.sqrt((len(bench_cells_uniq) / max(len(bench_cells_uniq) - 1.0, 1.0)) * np.sum((cs - cs.mean()) ** 2)))

    cand_surfaces = dict(
        sop=psi_sop_all_h,
        working_m_iv=psi_miv_all_h,
        isdm=psi_isdm_all_h,
        isdm_floor020=psi_isdm_fl020_all_h,
        edi=psi_edi_all_h,
        ao=psi_ao_all_h,
        ao_half=psi_ao_half_all_h,
        ao_w=psi_aow_all_h,
        ao_12_ridgecv=psi_ao12_cv_all_h,
        ao_12_debiased=psi_ao12_deb_all_h,
        ppi=psi_ppi_all_h,
        ivdr=psi_ivdr_all_h,
        ivdr_mv=psi_ivdr_mv_all_h,
        ivdr_035=psi_ivdr_035_all_h,
    )
    if sp_isdm_res is not None:
        cand_surfaces["sp_isdm"] = sp_isdm_res["psi_cell"]
    if ps_sp_isdm_res is not None:
        cand_surfaces["ps_sp_isdm"] = ps_sp_isdm_res["psi_cell"]

    scores_dict = {m_name: _score_multistop(p_vec) for m_name, p_vec in cand_surfaces.items()}

    rc_idx = np.where(route_cells)[0]
    B4_rc = g["B4_cell"][rc_idx]

    def _proj4_rmse(psi_vec_all: np.ndarray) -> float:
        d_p4, _, _, _ = solve_sieve_clustered(B4_rc, np.zeros(len(rc_idx)), psi_vec_all[rc_idx], rc_idx, nC, c_lam=0.0)
        return round(float(np.sqrt(np.mean((expit(g["B4_cell"][bench_cells_uniq] @ d_p4) - pt_hold) ** 2))), 4)

    x1_tr = np.linspace(-0.9, 2.0, 65)
    x2_tr = np.zeros_like(x1_tr)
    Phi4_tr = np.column_stack([np.ones_like(x1_tr), x1_tr, x2_tr, x1_tr * x2_tr])
    B12_tr = build_12_query_from_phi4(g, Phi4_tr, terrain_only=g["terrain_only_iv"])
    PhiK_tr = build_sieve_basis_matrix(Phi4_tr, sieve_K)

    eta_sop_tr = np.mean([
        point_convert_and_derivs(B12_tr, full_fit["b_sop_folds"][kf], full_fit["cf_folds"][kf])[1]
        for kf in range(dr_des["n_folds"])
    ], axis=0)
    eta_ivdr_tr, psi_ivdr_tr, se_tr, c_u_tr, _ = full_fit["eval_query_fn"](Phi4_tr, True, 20261315, B12_q=B12_tr)
    _, psi_ao_tr, _, _, _ = full_fit["eval_query_fn"](Phi4_tr, False, 20261316, B12_q=B12_tr)
    psi_aow_tr = expit(B12_tr @ full_fit["d_aow"])
    eta_iv_tr = eta_ivdr_tr - PhiK_tr @ full_fit["ivdr"]["delta"]
    psi_isdm_tr = expit(PhiK_tr @ d_isdm_full)
    psi_edi_tr = expit(PhiK_tr @ d_edi_full)
    psi_pt_tr = static_full["eval_fn"](Phi4_tr)

    cell_xy = np.array([[int(s.split("_")[0]), int(s.split("_")[1])] for s in g["cells"]], dtype=int)
    _, blk25_id = np.unique([f"{cx // 5}_{cy // 5}" for cx, cy in cell_xy], return_inverse=True)
    _, blk50_id = np.unique([f"{cx // 10}_{cy // 10}" for cx, cy in cell_xy], return_inverse=True)
    n_blk25, n_blk50 = int(blk25_id.max() + 1), int(blk50_id.max() + 1)

    _, _, _, un_iv_25 = eval_bands_from_cell_query_if(
        full_fit["ivdr"]["eta_dom_cells"], full_fit["ivdr"]["U_dom"],
        bool(full_fit["regular_nuisances"] and full_fit["ivdr"]["info"]["interior_root"]),
        20261115, grp_id=blk25_id, n_grp=n_blk25,
    )
    _, _, _, un_iv_50 = eval_bands_from_cell_query_if(
        full_fit["ivdr"]["eta_dom_cells"], full_fit["ivdr"]["U_dom"],
        bool(full_fit["regular_nuisances"] and full_fit["ivdr"]["info"]["interior_root"]),
        20261115, grp_id=blk50_id, n_grp=n_blk50,
    )
    _, _, _, un_ao_25 = eval_bands_from_cell_query_if(
        full_fit["eta_ao_all"][full_fit["dom_cells"]], full_fit["U_ao_dom"],
        bool(full_fit["ao_nuis_ok"] and full_fit["info_ao"]["interior_root"]),
        20261117, grp_id=blk25_id, n_grp=n_blk25,
    )
    _, _, _, un_ao_50 = eval_bands_from_cell_query_if(
        full_fit["eta_ao_all"][full_fit["dom_cells"]], full_fit["U_ao_dom"],
        bool(full_fit["ao_nuis_ok"] and full_fit["info_ao"]["interior_root"]),
        20261117, grp_id=blk50_id, n_grp=n_blk50,
    )
    _, _, _, un_ao12_25 = eval_bands_from_cell_query_if(
        full_fit["ao_12_ridgecv"]["eta_deb_dom"], full_fit["ao_12_ridgecv"]["U_deb_dom"],
        bool(full_fit["ao_12_ridgecv"]["deb_interior"]),
        20261121, grp_id=blk25_id, n_grp=n_blk25,
    )
    _, _, _, un_ao12_50 = eval_bands_from_cell_query_if(
        full_fit["ao_12_ridgecv"]["eta_deb_dom"], full_fit["ao_12_ridgecv"]["U_deb_dom"],
        bool(full_fit["ao_12_ridgecv"]["deb_interior"]),
        20261121, grp_id=blk50_id, n_grp=n_blk50,
    )

    hull_mask = (
        (g["x_elev"] >= np.min(g["x_elev"][route_cells])) & (g["x_elev"] <= np.max(g["x_elev"][route_cells]))
        & (g["x_tree"] >= np.min(g["x_tree"][route_cells])) & (g["x_tree"] <= np.max(g["x_tree"][route_cells]))
    )
    state_hull_mean_ivdr = float(np.mean(full_fit["ivdr"]["psi_all_cells"][hull_mask]))
    state_hull_mean_ao = float(np.mean(full_fit["psi_ao_all"][hull_mask]))

    r4 = lambda v: round(float(v), 4) if v is not None else None
    bv_ivdr, lv_ivdr = scores_dict["ivdr"][0], scores_dict["ivdr"][1]
    bv_ao, lv_ao = scores_dict["ao"][0], scores_dict["ao"][1]
    bv_mv, lv_mv = scores_dict["ivdr_mv"][0], scores_dict["ivdr_mv"][1]

    curve_metrics = dict(
        solver_interior_ivdr=bool(full_fit["regular_nuisances"] and full_fit["ivdr"]["info"]["interior_root"]),
        solver_interior_ao=bool(full_fit["ao_nuis_ok"] and full_fit["info_ao"]["interior_root"]),
        solver_interior_ao_w=bool(full_fit["ao_nuis_ok"] and full_fit["info_aow"]["interior_root"]),
        solver_interior_isdm=bool(ok_isdm_full),
        solver_interior_edi=bool(ok_edi_full),
        mean_pw_band_width_isdm=r4(bw_pw_isdm),
        mean_unif_band_width_isdm=r4(bw_unif_isdm),
        mean_unif_band_width_isdm_floor020=r4(bw_unif_isdm_fl020),
        mean_pw_band_width_edi=r4(bw_pw_edi),
        mean_unif_band_width_edi=r4(bw_unif_edi),
        mean_pw_band_width_ao=r4(full_fit["bw_pw_ao"]),
        mean_unif_band_width_ao=r4(full_fit["bw_unif_ao"]),
        mean_pw_band_width_ao_half=r4(full_fit["bw_pw_ao_half"]),
        mean_unif_band_width_ao_half=r4(full_fit["bw_unif_ao_half"]),
        mean_pw_band_width_ao_w=r4(full_fit["bw_pw_aow"]),
        mean_unif_band_width_ao_w=r4(full_fit["bw_unif_aow"]),
        mean_pw_band_width_ao_12_ridgecv_naive=r4(full_fit["ao_12_ridgecv"]["pw_width_naive"]),
        mean_unif_band_width_ao_12_ridgecv_naive=r4(full_fit["ao_12_ridgecv"]["unif_width_naive"]),
        mean_pw_band_width_ao_12_ridgecv=r4(full_fit["ao_12_ridgecv"]["pw_width_debiased"]),
        mean_unif_band_width_ao_12_ridgecv=r4(full_fit["ao_12_ridgecv"]["unif_width_debiased"]),
        mean_pw_band_width_ppi=r4(full_fit["ppi"]["pw_width"]),
        mean_unif_band_width_ppi=r4(full_fit["ppi"]["unif_width"]),
        mean_pw_band_width_ivdr=r4(full_fit["ivdr"]["pw_width"]),
        mean_unif_band_width_ivdr=r4(full_fit["ivdr"]["unif_width"]),
        mean_pw_band_width_ivdr_mv=r4(full_fit["ivdr_mv"]["pw_width"]),
        mean_unif_band_width_ivdr_mv=r4(full_fit["ivdr_mv"]["unif_width"]),
        mean_pw_band_width_ivdr_035=r4(full_fit["ivdr_shrunk035"]["pw_width"]),
        mean_unif_band_width_ivdr_035=r4(full_fit["ivdr_shrunk035"]["unif_width"]),
        lam_cvar_full=r4(full_fit["lam_cvar_hat"]),
        lam_cv_ppi_full=r4(full_fit["lam_cv_hat"]),
        lam_cvar_holdout=r4(hold_fit["lam_cvar_hat"]),
        lam_cv_ppi_holdout=r4(hold_fit["lam_cv_hat"]),
        ao12_c_lam_full=full_fit["ao_12_ridgecv"]["c_lam_selected"],
        ao12_c_lam_holdout=hold_fit["ao_12_ridgecv"]["c_lam_selected"],
        c_phys_mean=round(float(np.mean(list(dr_des["c_phys_full"].values()))), 4),
        gamma_S_mean_full=round(float(np.mean([s["gamma_S"] for s in full_fit["iv_shifts_folds"]])), 4),
        gamma_E_mean_full=round(float(np.mean([s["gamma_E"] for s in full_fit["iv_shifts_folds"]])), 4),
        ldist_slope_mean_full=round(float(np.mean([s["ldist_slope"] for s in full_fit["iv_shifts_folds"]])), 4),
        n_holdout_route_years=n_holdout_route_years,
        n_holdout_replicate_visits=int(n_holdout_route_years * k_vis),
        n_holdout_cells=n_holdout_cells,
        n_holdout_any_detections=n_any_bench,
        **{f"brier_{m}": round(float(np.mean(scores_dict[m][0])), 4) for m in scores_dict},
        **{f"logloss_{m}": round(float(np.mean(scores_dict[m][1])), 4) for m in scores_dict},
        **{f"brier_visit1_{m}": round(float(np.mean(scores_dict[m][2])), 4) for m in ("working_m_iv", "isdm", "ao", "ao_12_ridgecv", "ppi", "ivdr", "ivdr_mv")},
        **{f"logloss_visit1_{m}": round(float(np.mean(scores_dict[m][3])), 4) for m in ("working_m_iv", "isdm", "ao", "ao_12_ridgecv", "ppi", "ivdr", "ivdr_mv")},
        **{f"brier_stops56_ext_{m}": round(float(np.mean(scores_dict[m][4])), 4) for m in ("working_m_iv", "isdm", "ao", "ao_12_ridgecv", "ppi", "ivdr", "ivdr_mv")},
        **{f"logloss_stops56_ext_{m}": round(float(np.mean(scores_dict[m][5])), 4) for m in ("working_m_iv", "isdm", "ao", "ao_12_ridgecv", "ppi", "ivdr", "ivdr_mv")},
        brier_diff_ivdr_minus_ao=round(float(np.mean(bv_ivdr - bv_ao)), 5),
        brier_diff_ivdr_minus_ao_se=round(_cl_se_ry(bv_ivdr - bv_ao), 5),
        logloss_diff_ivdr_minus_ao=round(float(np.mean(lv_ivdr - lv_ao)), 5),
        logloss_diff_ivdr_minus_ao_se=round(_cl_se_ry(lv_ivdr - lv_ao), 5),
        brier_diff_ivdr_mv_minus_ao=round(float(np.mean(bv_mv - bv_ao)), 5),
        brier_diff_ivdr_mv_minus_ao_se=round(_cl_se_ry(bv_mv - bv_ao), 5),
        logloss_diff_ivdr_mv_minus_ao=round(float(np.mean(lv_mv - lv_ao)), 5),
        logloss_diff_ivdr_mv_minus_ao_se=round(_cl_se_ry(lv_mv - lv_ao), 5),
        **{
            f"curve_rmse_{m}": round(float(np.sqrt(np.mean((cand_surfaces[m][bench_cells_uniq] - pt_hold) ** 2))), 4)
            for m in cand_surfaces
        },
        proj4_curve_rmse_sop=_proj4_rmse(psi_sop_all_h),
        proj4_curve_rmse_working_m_iv=_proj4_rmse(psi_miv_all_h),
        proj4_curve_rmse_ao_w=_proj4_rmse(psi_aow_all_h),
        proj4_curve_rmse_ao_12_ridgecv=_proj4_rmse(psi_ao12_cv_all_h),
        proj4_curve_rmse_ivdr=_proj4_rmse(psi_ivdr_all_h),
        proj4_curve_rmse_ivdr_mv=_proj4_rmse(psi_ivdr_mv_all_h),
        holdout_domain_mean_bench=round(float(np.mean(pt_hold)), 4),
        holdout_domain_mean_ivdr=round(float(np.mean(psi_ivdr_all_h[bench_cells_uniq])), 4),
        spatial_block_scb=dict(
            ivdr_5km_unif=r4(full_fit["ivdr"]["unif_width"]),
            ivdr_25km_unif=r4(un_iv_25),
            ivdr_50km_unif=r4(un_iv_50),
            ao_5km_unif=r4(full_fit["bw_unif_ao"]),
            ao_25km_unif=r4(un_ao_25),
            ao_50km_unif=r4(un_ao_50),
            ao12_ridgecv_5km_unif=r4(full_fit["ao_12_ridgecv"]["unif_width_debiased"]),
            ao12_ridgecv_25km_unif=r4(un_ao12_25),
            ao12_ridgecv_50km_unif=r4(un_ao12_50),
        ),
        statewide_hull_transport=dict(
            in_hull_fraction=dr_des["cov_overlap"]["fraction_state_cells_inside_route_hull_box"],
            psi_IV_DR_hull_mean=r4(state_hull_mean_ivdr),
            psi_AO_hull_mean=r4(state_hull_mean_ao),
        ),
        transect=dict(
            x_elev=x1_tr.round(3).tolist(),
            psi_pt=psi_pt_tr.round(4).tolist(),
            psi_sop=expit(eta_sop_tr).round(4).tolist(),
            m_iv_pt=expit(eta_iv_tr).round(4).tolist(),
            psi_isdm=psi_isdm_tr.round(4).tolist(),
            psi_edi=psi_edi_tr.round(4).tolist(),
            psi_ao=psi_ao_tr.round(4).tolist(),
            psi_ao_w=psi_aow_tr.round(4).tolist(),
            psi_ivdr=psi_ivdr_tr.round(4).tolist(),
            lo_pw=expit(eta_ivdr_tr - 1.96 * se_tr).round(4).tolist() if se_tr is not None else None,
            hi_pw=expit(eta_ivdr_tr + 1.96 * se_tr).round(4).tolist() if se_tr is not None else None,
            lo_unif=expit(eta_ivdr_tr - c_u_tr * se_tr).round(4).tolist() if se_tr is not None else None,
            hi_unif=expit(eta_ivdr_tr + c_u_tr * se_tr).round(4).tolist() if se_tr is not None else None,
        ),
    )

    return dict(
        code=code,
        guild=guild,
        common=common,
        usable=True,
        eligible_est6yr=eligible_est6yr,
        eligible_decade10yr=eligible_decade10yr,
        n_codet_est6yr=n_codet_est,
        n_codet_full10yr=n_codet_full,
        n_codet_bench4yr=n_codet_bench,
        min_fold_codet_est6yr=min_fold_codet_est,
        n_any_det_est6yr=n_any_est,
        n_any_det_full10yr=n_any_full,
        n_surveyed_route_years_full=int(full_surveyed.sum()),
        n_surveyed_route_years_est=int(est_surveyed.sum()),
        n_surveyed_route_years_bench=n_holdout_route_years,
        mean_p_stops_anchor=[r4(pm) for pm in full_fit["p_means_by_stop"]],
        opp_baselines=opp_baselines,
        curve_metrics=curve_metrics,
        psi_IV_DR_domain=r4(full_fit["ivdr"]["mean_dom"]),
        se_IV_DR_domain=r4(full_fit["ivdr"]["se_mean_dom"]),
        se_IV_DR_domain_superpop=r4(full_fit["ivdr"]["se_mean_dom_superpop"]),
        psi_IV_DR_mv_domain=r4(full_fit["ivdr_mv"]["mean_dom"]),
        se_IV_DR_mv_domain=r4(full_fit["ivdr_mv"]["se_mean_dom"]),
        psi_PPI_domain=r4(full_fit["ppi"]["mean_dom"]),
        se_PPI_domain=r4(full_fit["ppi"]["se_mean_dom"]),
        psi_AO_domain=r4(full_fit["mean_ao_dom"]),
        se_AO_domain=r4(full_fit["se_mean_ao_dom"]),
        se_AO_domain_superpop=r4(full_fit["se_mean_ao_dom_superpop"]),
        psi_AO_half_domain=r4(full_fit["mean_ao_half_dom"]),
        se_AO_half_domain=r4(full_fit["se_mean_ao_half_dom"]),
        psi_AO_W_domain=r4(full_fit["mean_aow_dom"]),
        se_AO_W_domain=r4(full_fit["se_mean_aow_dom"]),
        psi_AO_12_RidgeCV_domain=r4(full_fit["ao_12_ridgecv"]["mean_dom_deb"]),
        psi_ISDM_domain=r4(mean_isdm_dom),
        se_ISDM_domain=r4(se_isdm_dom),
        psi_EDI_domain=r4(mean_edi_dom),
        se_EDI_domain=r4(se_edi_dom),
        edi_full_wald_T=r4(T_edi_full),
        edi_full_pval=r4(p_edi_full),
        edi_full_pooled=bool(pool_edi_full),
        edi_holdout_wald_T=r4(T_edi_hold),
        edi_holdout_pval=r4(p_edi_hold),
        edi_holdout_pooled=bool(pool_edi_hold),
        sp_isdm_holdout_meta=({k: v for k, v in sp_isdm_res.items() if k != "psi_cell"} if sp_isdm_res else None),
        ps_sp_isdm_holdout_meta=({k: v for k, v in ps_sp_isdm_res.items() if k != "psi_cell"} if ps_sp_isdm_res else None),
        overlap_folds_full=full_fit["overlap_folds"],
        overlap_folds_holdout=hold_fit["overlap_folds"],
        band_status_full="reported" if full_fit["ivdr"]["unif_width"] is not None else "unreported",
    )


def verify_finite_difference_if(
    g: dict,
    dr_des: dict,
    code: str,
    aou_of: dict,
    n_test_route: int = 3,
    n_test_nonroute: int = 3,
    eps_fd: float = 1e-4,
    precomputed_iv_entry: dict | None = None,
) -> dict:
    """Fast central finite-difference verification of the 5-block cell-clustered influence function."""
    y_all = species_arrays(g, code)
    Y_mat = extract_species_stop_matrix(g, dr_des, code, aou_of)
    in_route_dom = dr_des["route_cells"][dr_des["cy_cell"]]
    pre_full = precomputed_iv_entry["full"] if precomputed_iv_entry is not None else None
    base = run_multistop_domain_fit(
        g, dr_des, Y_mat, y_all,
        cy_mask_dom=in_route_dom,
        fold_cache=dr_des["fold_cache_full"],
        chk_masks=dr_des["chk_masks_full"],
        psi_c_map=dr_des["psi_c_full"],
        compute_inference=True,
        precomputed_iv_folds=pre_full,
        return_full_iv_th=True,
        sieve_K=4,
    )
    U_an = base["ivdr"]["U_dom"]
    U_ao_an = base["U_ao_dom"]
    base_pre_iv = base["precomputed_iv_folds"]
    base_warm_th = base["full_iv_th_folds"]

    nC = dr_des["nC"]
    rng = np.random.default_rng(42)
    r_cands = np.where(dr_des["route_cells"])[0]
    has_chk = np.bincount(dr_des["chk_cpos"], minlength=nC) > 0
    nr_cands = np.where((~dr_des["route_cells"]) & has_chk)[0]
    test_cells = np.concatenate([
        rng.choice(r_cands, size=min(n_test_route, len(r_cands)), replace=False),
        rng.choice(nr_cands, size=min(n_test_nonroute, len(nr_cands)), replace=False),
    ])

    an_rows, fd_rows = [], []
    an_ao_rows, fd_ao_rows = [], []
    for c_idx in test_cells:
        is_route = bool(dr_des["route_cells"][c_idx])
        c_fold = int(dr_des["cell_fold"][c_idx])
        if is_route:
            pre_iv = base_pre_iv
            w_th = None
        else:
            pre_iv = [base_pre_iv[kf] if kf == c_fold else None for kf in range(dr_des["n_folds"])]
            w_th = base_warm_th

        wp = np.ones(nC, dtype="float64"); wp[c_idx] += eps_fd
        wm = np.ones(nC, dtype="float64"); wm[c_idx] -= eps_fd
        fp = run_multistop_domain_fit(
            g, dr_des, Y_mat, y_all, cy_mask_dom=in_route_dom,
            fold_cache=dr_des["fold_cache_full"], chk_masks=dr_des["chk_masks_full"],
            psi_c_map=dr_des["psi_c_full"], w_cell=wp, compute_inference=False,
            precomputed_iv_folds=pre_iv, warm_th_folds=w_th, sieve_K=4,
        )
        fm = run_multistop_domain_fit(
            g, dr_des, Y_mat, y_all, cy_mask_dom=in_route_dom,
            fold_cache=dr_des["fold_cache_full"], chk_masks=dr_des["chk_masks_full"],
            psi_c_map=dr_des["psi_c_full"], w_cell=wm, compute_inference=False,
            precomputed_iv_folds=pre_iv, warm_th_folds=w_th, sieve_K=4,
        )
        fd_eta = (fp["ivdr"]["eta_dom_cells"] - fm["ivdr"]["eta_dom_cells"]) / (2.0 * eps_fd)
        an_rows.append(U_an[c_idx])
        fd_rows.append(fd_eta)
        if is_route:
            fd_ao = (fp["eta_ao_all"][fp["dom_cells"]] - fm["eta_ao_all"][fm["dom_cells"]]) / (2.0 * eps_fd)
            an_ao_rows.append(U_ao_an[c_idx])
            fd_ao_rows.append(fd_ao)

    an_vec = np.concatenate(an_rows)
    fd_vec = np.concatenate(fd_rows)
    corr_ivdr = float(np.corrcoef(an_vec, fd_vec)[0, 1])
    rel_err_ivdr = float(np.linalg.norm(an_vec - fd_vec) / max(np.linalg.norm(fd_vec), 1e-12))

    an_ao_vec = np.concatenate(an_ao_rows)
    fd_ao_vec = np.concatenate(fd_ao_rows)
    corr_ao = float(np.corrcoef(an_ao_vec, fd_ao_vec)[0, 1])
    rel_err_ao = float(np.linalg.norm(an_ao_vec - fd_ao_vec) / max(np.linalg.norm(fd_ao_vec), 1e-12))
    return dict(
        species=code,
        tested_cells=test_cells.tolist(),
        ivdr_corr=round(corr_ivdr, 8),
        ivdr_rel_l2_err=round(rel_err_ivdr, 8),
        ao_corr=round(corr_ao, 8),
        ao_rel_l2_err=round(rel_err_ao, 8),
    )


def build_spatial_sel_aux(g: dict, dr_des: dict, Z_sp_cell: np.ndarray) -> dict:
    years_sorted = np.sort(g["years"])
    yr_val_of_row = years_sorted[np.arange(g["n_row"]) % g["nY"]]
    non_anc_est = (~dr_des["route_cells"][g["cell_of_row"]]) & np.isin(yr_val_of_row, list(dr_des["est_years"]))
    Q_sel_est = g["Q_r60"][non_anc_est]
    Z_sel_est = Z_sp_cell[g["cell_of_row"][non_anc_est]]
    s_bin_est = g["s"][non_anc_est]
    th_sel_ws, _ = fit_logit_pen(Q_sel_est, s_bin_est, l2=1.0)
    return dict(Q_sel_est=Q_sel_est, Z_sel_est=Z_sel_est, s_bin_est=s_bin_est, th_sel_ws=th_sel_ws)


def summarize_results(results: dict, dr_des: dict, elapsed_sec: float) -> dict:
    val_species = [c for c, r in results.items() if r.get("usable")]
    reported_sp = [c for c in val_species if results[c]["band_status_full"] == "reported"]
    non_robin = [c for c in val_species if c != "amerob"]

    def _agg(sp_list: list[str], fn, key: str):
        vals = [results[c]["curve_metrics"][key] for c in sp_list if results[c]["curve_metrics"].get(key) is not None]
        return round(float(fn(vals)), 4) if vals else None

    def _agg_nested(sp_list: list[str], fn, outer_k: str, inner_k: str):
        vals = [
            results[c]["curve_metrics"][outer_k][inner_k]
            for c in sp_list
            if results[c]["curve_metrics"].get(outer_k, {}).get(inner_k) is not None
        ]
        return round(float(fn(vals)), 4) if vals else None

    b_vec = np.array([results[c]["curve_metrics"]["holdout_domain_mean_bench"] for c in val_species])
    iv_vec = np.array([results[c]["curve_metrics"]["holdout_domain_mean_ivdr"] for c in val_species])
    rho_sp, p_sp = spearmanr(b_vec, iv_vec) if len(val_species) >= 2 else (np.nan, np.nan)

    methods_loss = (
        "sop", "working_m_iv", "isdm", "isdm_floor020", "edi",
        "ao", "ao_half", "ao_w", "ao_12_ridgecv", "ao_12_debiased",
        "ppi", "ivdr", "ivdr_mv", "ivdr_035", "sp_isdm", "ps_sp_isdm",
    )
    methods_width = (
        "isdm", "edi", "ao", "ao_half", "ao_w",
        "ao_12_ridgecv_naive", "ao_12_ridgecv",
        "ppi", "ivdr", "ivdr_mv", "ivdr_035",
    )
    first_cm = results[val_species[0]]["curve_metrics"] if val_species else {}

    return dict(
        n_candidate_species=len(results),
        n_validation_species=len(val_species),
        n_reported_band_species=len(reported_sp),
        validation_codes=val_species,
        reported_band_codes=reported_sp,
        leak_free_est6yr_matches_decade10yr=all(
            results[c]["eligible_est6yr"] == results[c]["eligible_decade10yr"] for c in results
        ),
        stop_groups_used=dr_des["stop_groups"],
        k_stops=dr_des["k_stops"],
        ref_area_km2=dr_des["ref_area_km2"],
        single_route_domain_cells=int(dr_des["route_cells"].sum()),
        domain_annual_cell_years=int((dr_des["route_cells"][dr_des["cy_cell"]]).sum()),
        surveyed_route_years_full=int(dr_des["A_cy"].sum()),
        holdout_active_cells=first_cm.get("n_holdout_cells"),
        holdout_route_years=first_cm.get("n_holdout_route_years"),
        holdout_replicate_visits=first_cm.get("n_holdout_replicate_visits"),
        mean_holdout_brier={m: _agg(val_species, np.mean, f"brier_{m}") for m in methods_loss},
        median_holdout_brier={m: _agg(val_species, np.median, f"brier_{m}") for m in methods_loss},
        mean_holdout_logloss={m: _agg(val_species, np.mean, f"logloss_{m}") for m in methods_loss},
        median_holdout_logloss={m: _agg(val_species, np.median, f"logloss_{m}") for m in methods_loss},
        mean_holdout_brier_excl_amerob={m: _agg(non_robin, np.mean, f"brier_{m}") for m in ("ao", "ao_12_ridgecv", "ppi", "ivdr", "ivdr_mv")},
        mean_holdout_logloss_excl_amerob={m: _agg(non_robin, np.mean, f"logloss_{m}") for m in ("ao", "ao_12_ridgecv", "ppi", "ivdr", "ivdr_mv")},
        mean_holdout_visit1_brier={m: _agg(val_species, np.mean, f"brier_visit1_{m}") for m in ("working_m_iv", "isdm", "ao", "ao_12_ridgecv", "ppi", "ivdr", "ivdr_mv")},
        mean_holdout_visit1_logloss={m: _agg(val_species, np.mean, f"logloss_visit1_{m}") for m in ("working_m_iv", "isdm", "ao", "ao_12_ridgecv", "ppi", "ivdr", "ivdr_mv")},
        mean_holdout_stops56_ext_brier={m: _agg(val_species, np.mean, f"brier_stops56_ext_{m}") for m in ("working_m_iv", "isdm", "ao", "ao_12_ridgecv", "ppi", "ivdr", "ivdr_mv")},
        mean_holdout_stops56_ext_logloss={m: _agg(val_species, np.mean, f"logloss_stops56_ext_{m}") for m in ("working_m_iv", "isdm", "ao", "ao_12_ridgecv", "ppi", "ivdr", "ivdr_mv")},
        mean_disjoint_static_rmse={m: _agg(val_species, np.mean, f"curve_rmse_{m}") for m in methods_loss},
        median_disjoint_static_rmse={m: _agg(val_species, np.median, f"curve_rmse_{m}") for m in methods_loss},
        mean_proj4_static_rmse={m: _agg(val_species, np.mean, f"proj4_curve_rmse_{m}") for m in ("sop", "working_m_iv", "ao_w", "ao_12_ridgecv", "ivdr", "ivdr_mv")},
        median_proj4_static_rmse={m: _agg(val_species, np.median, f"proj4_curve_rmse_{m}") for m in ("sop", "working_m_iv", "ao_w", "ao_12_ridgecv", "ivdr", "ivdr_mv")},
        mean_pw_band_width={m: _agg(reported_sp, np.mean, f"mean_pw_band_width_{m}") for m in methods_width},
        median_pw_band_width={m: _agg(reported_sp, np.median, f"mean_pw_band_width_{m}") for m in methods_width},
        mean_unif_band_width={m: _agg(reported_sp, np.mean, f"mean_unif_band_width_{m}") for m in methods_width},
        median_unif_band_width={m: _agg(reported_sp, np.median, f"mean_unif_band_width_{m}") for m in methods_width},
        spatial_block_median_unif_width=dict(
            ivdr_5km=_agg_nested(reported_sp, np.median, "spatial_block_scb", "ivdr_5km_unif"),
            ivdr_25km=_agg_nested(reported_sp, np.median, "spatial_block_scb", "ivdr_25km_unif"),
            ivdr_50km=_agg_nested(reported_sp, np.median, "spatial_block_scb", "ivdr_50km_unif"),
            ao_5km=_agg_nested(reported_sp, np.median, "spatial_block_scb", "ao_5km_unif"),
            ao_25km=_agg_nested(reported_sp, np.median, "spatial_block_scb", "ao_25km_unif"),
            ao_50km=_agg_nested(reported_sp, np.median, "spatial_block_scb", "ao_50km_unif"),
            ao12_ridgecv_5km=_agg_nested(reported_sp, np.median, "spatial_block_scb", "ao12_ridgecv_5km_unif"),
            ao12_ridgecv_25km=_agg_nested(reported_sp, np.median, "spatial_block_scb", "ao12_ridgecv_25km_unif"),
            ao12_ridgecv_50km=_agg_nested(reported_sp, np.median, "spatial_block_scb", "ao12_ridgecv_50km_unif"),
        ),
        holdout_spearman_rho=round(float(rho_sp), 4) if np.isfinite(rho_sp) else None,
        holdout_spearman_p=round(float(p_sp), 5) if np.isfinite(p_sp) else None,
        elapsed_sec=round(elapsed_sec, 2),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Within-season multi-visit California BBS + eBird IV-DR empirical pipeline.")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--panel-dir", type=Path, default=None)
    parser.add_argument("--out-file", type=Path, default=None)
    parser.add_argument("--stop-groups", type=str, default="1,3;2,4", help="Replicate stop groups separated by ';', e.g. '1,3;2,4' or '1;2' or '1;2;3'.")
    parser.add_argument("--min-est-codet", type=int, default=10, help="Leak-free minimum replicate co-detections in the 6 training years.")
    parser.add_argument("--sieve-k", type=int, default=4, choices=[1, 2, 3, 4, 6, 9])
    parser.add_argument("--rmax", type=int, default=10)
    parser.add_argument("--area-mult", type=float, default=None)
    parser.add_argument("--quality-filter", action="store_true")
    parser.add_argument("--terrain-only-iv", action="store_true")
    parser.add_argument("--iv-cache", type=Path, default=None, help="Optional stage-1 non-route IV fit cache file.")
    parser.add_argument("--verify-fd-if", action="store_true")
    parser.add_argument("--skip-spatial-isdm", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    t0 = time.time()
    droot = (args.data_root or default_data_root()).resolve()
    arm_dir = droot / "experiment" / "i1_i2" / "ebird_arm"
    if args.panel_dir is not None:
        pdir = args.panel_dir.resolve()
    else:
        cands = sorted([p for p in arm_dir.glob("panel1019_2026*") if p.is_dir() and (p / "checklists_filtered.parquet").exists()])
        if not cands:
            raise FileNotFoundError(f"No panel1019_2026* directory found under {arm_dir}")
        pdir = cands[-1]

    stop_groups = parse_stop_groups(args.stop_groups)
    smap = json.loads(sorted(arm_dir.glob("species_map_*.json"))[-1].read_text(encoding="utf-8"))
    aou_of: dict[str, list[int]] = {}
    for m in smap["map"]:
        if m.get("ebird_code") and m.get("aou"):
            aou_of.setdefault(m["ebird_code"], []).append(int(m["aou"]))

    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    R_meta: dict = dict(
        stage="ebird_arm_within_season_multistop_iv_dr",
        utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        provenance=dict(
            script=Path(__file__).name,
            script_sha256=script_sha,
            python=sys.version.split()[0],
            reference_design="within-morning same-route BBS spatial replicate visits (100% direct main-text Eq. (4) & Theorem 4; zero HMM, zero cross-year turnover, zero Proposition 3)",
            stop_groups=stop_groups,
            k_stops=len(stop_groups),
            min_est_codet=args.min_est_codet,
            c_lam=C_LAM,
            M_bound=M_BOUND,
            rmax=args.rmax,
            quality_filter_only=bool(args.quality_filter),
            terrain_only_iv=bool(args.terrain_only_iv),
            fold_internal_checklist_standardisation=True,
            symmetric_isdm_detection_bounds=True,
            overlap_policy="fold-specific shrinking two-sided bounds Eq. (eq:shrinking-overlap), full Step 3 Stage-1/Stage-2 interiority gating",
            propagated_nuisance_blocks=[
                f"th_det_replicates_{len(stop_groups)}",
                "th_rho_annual_survey_propensity",
                "c_phys_capsule_area_ratio",
                "beta_IV_pseudo_outcome_and_offset",
                "second_stage_sieve_score",
            ],
        ),
        n_folds=5,
    )

    g = build_panel(
        pdir, arm_dir, rmax=args.rmax,
        terrain_only_iv=args.terrain_only_iv,
        quality_filter_only=args.quality_filter,
        R_meta=R_meta,
    )
    dr_des = prepare_multistop_design(g, stop_groups=stop_groups, n_folds=5, area_mult=args.area_mult)
    R_meta["provenance"]["area_mult"] = dr_des["area_mult"]
    R_meta["provenance"]["ref_area_km2"] = dr_des["ref_area_km2"]
    R_meta["fold_design_moments"] = fold_design_moments(g, dr_des["route_cells"], dr_des["cell_fold"], dr_des["n_folds"])
    R_meta["covariate_overlap_diagnostics"] = dr_des["cov_overlap"]
    R_meta["c_phys_full_folds"] = {str(k): round(v, 4) for k, v in dr_des["c_phys_full"].items()}

    Z_sp_cell, sp_meta = build_matern32_basis(g["cells"], n_knots=25)
    sp_sel_aux = build_spatial_sel_aux(g, dr_des, Z_sp_cell)
    R_meta["spatial_matern_basis"] = sp_meta

    iv_cache = None
    if args.iv_cache is not None and args.iv_cache.exists() and args.rmax == 10 and (not args.terrain_only_iv) and (not args.quality_filter):
        iv_cache = pickle.loads(args.iv_cache.read_bytes())

    if args.verify_fd_if:
        print("[FD-CHECK] Verifying cell-clustered stacked IF against central finite differences on amerob...", flush=True)
        fd_res = verify_finite_difference_if(
            g, dr_des, "amerob", aou_of,
            precomputed_iv_entry=(iv_cache.get("amerob") if iv_cache else None),
        )
        print("[FD-CHECK] Result:", json.dumps(fd_res), flush=True)
        assert fd_res["ivdr_corr"] > 0.999999 and fd_res["ivdr_rel_l2_err"] < 1e-3, f"IV-DR FD parity failed: {fd_res}"
        assert fd_res["ao_corr"] > 0.999999 and fd_res["ao_rel_l2_err"] < 1e-3, f"AO FD parity failed: {fd_res}"
        R_meta["finite_difference_if_verification"] = fd_res

    def _run_one(item):
        c_code, c_guild, c_common = item
        t_sp = time.time()
        res_sp = fit_species_complete(
            g, dr_des, c_code, c_guild, c_common, aou_of,
            Z_sp_cell, sp_sel_aux,
            sieve_K=args.sieve_k,
            min_est_codet=args.min_est_codet,
            include_spatial_isdm=(not args.skip_spatial_isdm),
            precomputed_iv_entry=(iv_cache.get(c_code) if iv_cache else None),
        )
        print(
            f"[SPECIES] {c_code:8s} | usable={str(res_sp['usable']):5s} | "
            f"co_est={res_sp['n_codet_est6yr']:3d} | co_10y={res_sp['n_codet_full10yr']:3d} | "
            f"band={res_sp.get('band_status_full', 'n/a'):10s} ({time.time() - t_sp:.1f}s)",
            flush=True,
        )
        return c_code, res_sp

    results: dict = {}
    if args.workers <= 1:
        for it in DEFAULT_18_SPECIES:
            k_c, v_r = _run_one(it)
            results[k_c] = v_r
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for k_c, v_r in pool.map(_run_one, DEFAULT_18_SPECIES):
                results[k_c] = v_r

    R_meta["validation_summary"] = summarize_results(results, dr_des, time.time() - t0)
    R_meta["results"] = results

    out_file = args.out_file or (arm_dir / "california_main.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(R_meta, indent=2), encoding="utf-8")
    print(f"\n[DONE] Within-season multi-visit pipeline completed in {time.time() - t0:.1f}s -> {out_file}", flush=True)
    print(json.dumps(R_meta["validation_summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
