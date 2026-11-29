#!/usr/bin/env python3
"""Simulation Study 3: Cross-axis 2x2 multiple robustness of Offset-Calibrated
Orthogonal Logistic Sieve IV-DR for estimating the conditional occupancy function
psi_0(x) = P(Z=1 | X=x).

Simulation design and methodological guarantees:
  1. Strongly convex vanishing-ridge L2 penalty lam_n = c_lam / n (c_lam = 0.5, matching manuscript)
     on ALL sieve coordinates (including intercept) over compact box [-M_bound, M_bound]^K.
  2. Complete nuisance failure propagation (`nuis_ok` from sighting, propensity, and working
     regressions) into `valid_ci`, reporting `nuis_failures` and `boundary_hits` explicitly.
  3. Exact cross-fitted stacked M-estimation influence functions across ALL nuisance blocks
     (visit-1 sighting th1, visit-2 sighting th2, working regression beta_IV both in
     pseudo-outcome and in fold-averaged offset, and estimated anchor propensity rho_hat).
  4. Separate 256-node Gauss-Legendre quadrature on (-1.5, 1.5) for L_2(P_X) integration
     (IAB, RIMSE, integrated Pointwise CP) and 257-node endpoint-inclusive uniform grid on
     [-1.5, 1.5] for simultaneous confidence band supremum (Uniform CP), plus SHA256 provenance.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import os
import sys
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import erf, expit, log_expit
from scipy.stats import chi2

C_LAM = 0.5
M_BOUND = 12.0

# 256-node Gauss-Legendre quadrature on (-1.5, 1.5) for L_2(P_X) integration
qnodes, qw = np.polynomial.legendre.leggauss(256)
X_QUAD = 1.5 * qnodes
W_QUAD = qw / 2.0

# 257-node endpoint-inclusive uniform grid on [-1.5, 1.5] for simultaneous band supremum
X_SUP = np.linspace(-1.5, 1.5, 257)
X_PLOT = np.linspace(-1.4, 1.4, 57)

# Keep X_GRID alias pointing to X_SUP for external tests evaluating curve log-odds on the supremum mesh
X_GRID = X_SUP


def default_project_root() -> Path:
    env_root = os.environ.get("ECOLOGY_PROJECT_ROOT")
    if env_root:
        return Path(env_root)
    here = Path(__file__).resolve()
    for anc in [here.parent, *here.parents]:
        if (anc / "ebird_local" / "experiment").is_dir():
            return anc / "ebird_local"
        if (anc / "experiment" / "i1_i2").is_dir():
            return anc
    return here.parents[3] if len(here.parents) >= 4 else here.parents[-1]


def psi0_fn(x: np.ndarray) -> np.ndarray:
    return expit(-0.2 + 0.75 * x - 0.45 * (x ** 2 - 0.75))


def rho0_fn(x: np.ndarray) -> np.ndarray:
    return expit(-0.55 + 0.65 * x)


def p01_fn(x: np.ndarray) -> np.ndarray:
    return expit(0.55 + 0.45 * x - 0.65 * (x ** 2 - 0.75))


def p02_fn(x: np.ndarray) -> np.ndarray:
    return expit(0.60 - 0.40 * x + 0.65 * (x ** 2 - 0.75))


PSI0_QUAD = psi0_fn(X_QUAD)
LOGIT_PSI0_QUAD = np.log(PSI0_QUAD / (1.0 - PSI0_QUAD))
PSI0_SUP = psi0_fn(X_SUP)
LOGIT_PSI0_SUP = np.log(PSI0_SUP / (1.0 - PSI0_SUP))
PSI0_PLOT = psi0_fn(X_PLOT)


def sieve_basis(x: np.ndarray, K: int = 4) -> np.ndarray:
    u = x / 1.5
    cols = [np.ones_like(u), u, 0.5 * (3.0 * u ** 2 - 1.0), 0.5 * (5.0 * u ** 3 - 3.0 * u)]
    return np.column_stack(cols[:K])


def bx_fn(x: np.ndarray, quad: bool) -> np.ndarray:
    if quad:
        return np.column_stack((np.ones_like(x), x, x ** 2 - 0.75))
    return np.column_stack((np.ones_like(x), x))


def shrinking_bounds(m_tr: int, k_visits: int = 2) -> tuple[float, float]:
    """Shrinking probability bounds (a_{p,m}, a_{rho,m}) in Supplementary eq. (eq:shrinking-overlap)."""
    m_eff = max(int(m_tr), 2)
    a_p = min(0.01 * float(np.log(m_eff)) / (m_eff ** (1.0 / (2.0 * k_visits))), 0.25)
    a_rho = min(0.01 * float(np.log(m_eff)) / float(np.sqrt(m_eff)), 0.25)
    return float(a_p), float(a_rho)

def gen_arm_data_mild(n: int, rng: np.random.Generator) -> dict:
    """Case A-mild: mild exclusion violation W_i = 0.15(2Z_i-1) + 0.90*W_tilde and omitted quadratic selection term,
    with Gaussian log-duration errors so the working IV pseudo-true parameter stays strictly interior."""
    x = rng.uniform(-1.5, 1.5, n)
    z = rng.binomial(1, psi0_fn(x))
    a = (rng.random(n) < rho0_fn(x)).astype(float)
    y1a = ((rng.random(n) < p01_fn(x)) & (z == 1) & (a > 0.5)).astype(float)
    y2a = ((rng.random(n) < p02_fn(x)) & (z == 1) & (a > 0.5)).astype(float)
    u = rng.uniform(-1.5, 1.5, (n, 2))
    w_tilde = rng.uniform(-1.5, 1.5, n)
    w = 0.15 * (2.0 * z - 1.0) + 0.90 * w_tilde
    pi_z = expit(-0.20 + 0.40 * x + 1.15 * w + 1.25 * z)
    s = ((rng.random(n) < pi_z) & (a < 0.5)).astype(float)
    eps = rng.normal(0.0, 0.55, size=(n, 2))
    L = 0.15 + 0.30 * x[:, None] + 0.25 * w[:, None] + 0.85 * u + 0.90 * z[:, None] + eps
    p_opp = expit(-0.25 + 0.30 * x[:, None] + 0.90 * L)
    y_opp = ((rng.random((n, 2)) < p_opp) & (z[:, None] == 1) & (s[:, None] > 0.5)).astype(float)
    return dict(x=x, w=w, u=u, L=L, y_opp=y_opp, s=s, a=a, y1a=y1a, y2a=y2a, z=z)


def gen_arm_data(n: int, iv_valid: bool, rng: np.random.Generator) -> dict:
    x = rng.uniform(-1.5, 1.5, n)
    z = rng.binomial(1, psi0_fn(x))
    a = (rng.random(n) < rho0_fn(x)).astype(float)
    y1a = ((rng.random(n) < p01_fn(x)) & (z == 1) & (a > 0.5)).astype(float)
    y2a = ((rng.random(n) < p02_fn(x)) & (z == 1) & (a > 0.5)).astype(float)

    u = rng.uniform(-1.5, 1.5, (n, 2))
    if iv_valid:
        w = rng.uniform(-1.5, 1.5, n)
        pi_z = expit(-0.20 + 0.40 * x - 0.30 * (x ** 2 - 0.75) + 1.15 * w + 1.25 * z)
        s = ((rng.random(n) < pi_z) & (a < 0.5)).astype(float)
        eps = rng.normal(0.0, 0.55, size=(n, 2))
        L = 0.15 + 0.30 * x[:, None] + 0.25 * w[:, None] + 0.85 * u + 0.90 * z[:, None] + eps
    else:
        w_tilde = rng.uniform(-1.5, 1.5, n)
        w = 0.75 * (2.0 * z - 1.0) * (1.0 - 0.3 * x) + 0.60 * w_tilde
        pi_z = expit(-0.10 + 0.50 * x + 1.10 * w + 1.45 * z)
        s = ((rng.random(n) < pi_z) & (a < 0.5)).astype(float)
        raw_t = rng.standard_t(3, size=(n, 2)) / np.sqrt(3.0)
        skew = (rng.exponential(1.0, size=(n, 2)) - 1.0) * 0.45
        scale = 0.45 + 0.30 * np.abs(x)[:, None]
        L = 0.10 + 0.35 * x[:, None] + 0.30 * w[:, None] + 0.80 * u + 1.10 * z[:, None] + scale * (raw_t + skew)

    p_opp = expit(-0.25 + 0.30 * x[:, None] + 0.90 * L)
    y_opp = ((rng.random((n, 2)) < p_opp) & (z[:, None] == 1) & (s[:, None] > 0.5)).astype(float)
    return dict(x=x, w=w, u=u, L=L, y_opp=y_opp, s=s, a=a, y1a=y1a, y2a=y2a, z=z)


def fit_logit(X: np.ndarray, y: np.ndarray, w_obs: np.ndarray | None = None, ridge: float = 1e-6) -> tuple[np.ndarray, np.ndarray, bool]:
    n, k = X.shape
    if n < k + 2:
        return np.zeros(k), np.eye(k), False
    w = np.ones(n) if w_obs is None else w_obs
    w_sum = float(np.sum(w))
    lam = ridge / max(w_sum, 1.0)
    th = np.zeros(k)
    M_th = 7.0
    grad = np.zeros(k)
    for _ in range(45):
        eta = X @ th
        p = expit(eta)
        grad = -(X.T @ (w * (y - p))) / w_sum + lam * th
        if float(np.max(np.abs(grad))) < 1e-11:
            break
        H = (X.T * (w * p * (1.0 - p))) @ X / w_sum + lam * np.eye(k)
        step = np.linalg.solve(H, grad)
        cur = float(np.sum(w * (np.logaddexp(0.0, eta) - y * eta)) / w_sum + 0.5 * lam * np.sum(th ** 2))
        al = 1.0
        accepted = False
        while al >= 1e-6:
            cand = np.clip(th - al * step, -M_th, M_th)
            ec = X @ cand
            if float(np.sum(w * (np.logaddexp(0.0, ec) - y * ec)) / w_sum + 0.5 * lam * np.sum(cand ** 2)) <= cur - 1e-4 * float(grad @ (th - cand)):
                th = cand
                accepted = True
                break
            al *= 0.5
        if not accepted:
            break
    p = expit(X @ th)
    grad = -(X.T @ (w * (y - p))) / w_sum + lam * th
    pg = np.where((th <= -M_th + 1e-7) & (grad > 0), 0.0, np.where((th >= M_th - 1e-7) & (grad < 0), 0.0, grad))
    opt_ok = bool(float(np.max(np.abs(pg))) < 1e-7)
    at_b = bool(np.max(np.abs(th)) >= M_th - 1e-4)
    H = (X.T * (w * p * (1.0 - p))) @ X / w_sum + lam * np.eye(k)
    return th, np.linalg.inv(H), bool(opt_ok and (not at_b))


def fit_so_curve(
    x: np.ndarray,
    L: np.ndarray,
    y_opp: np.ndarray,
    s_mask: np.ndarray,
    quad: bool,
    w_obs: np.ndarray | None = None,
    return_infl: bool = False,
):
    n_full = len(x)
    idx = s_mask > 0.5
    kb = 3 if quad else 2
    p_tot = kb + 3
    if idx.sum() < 10:
        if return_infl:
            return np.zeros(p_tot), np.zeros((n_full, kb)), False
        return np.zeros(p_tot), False
    Xs = x[idx]
    Bs = bx_fn(Xs, quad)
    Ls = L[idx]
    ys = y_opp[idx]
    ws = np.ones(len(Xs)) if w_obs is None else w_obs[idx]
    w_sum = max(float(np.sum(ws)), 1.0)
    lam_so = 1e-4 / max(float(len(Xs)), 1.0)
    Ds = (ys.sum(axis=1) > 0).astype(float)
    Dmat = np.stack((np.ones_like(Ls), np.broadcast_to(Xs[:, None], Ls.shape), Ls), axis=2)

    def ll_and_sc(th):
        h = Bs @ th[:kb]
        pp = expit(h)
        ld = np.einsum("nrk,k->nr", Dmat, th[kb:])
        p = expit(ld)
        ly = (ys * log_expit(ld) + (1.0 - ys) * log_expit(-ld)).sum(axis=1)
        l1 = log_expit(h) + ly
        l0 = np.where(Ds > 0, -np.inf, log_expit(-h))
        ll = np.logaddexp(l1, l0)
        post = np.exp(l1 - ll)
        sc = np.column_stack([(post - pp)[:, None] * Bs, post[:, None] * np.einsum("nr,nrk->nk", ys - p, Dmat)])
        return ll, sc

    def fg(th):
        ll, sc = ll_and_sc(th)
        nll = -float(np.sum(ws * ll) / w_sum) + 0.5 * lam_so * float(np.sum(th ** 2))
        grad = -((ws[:, None] * sc).sum(axis=0) / w_sum) + lam_so * th
        return nll, grad

    init = np.zeros(p_tot)
    init[kb:] = [-0.25, 0.25, 0.85]
    bnds = [(-8.0, 8.0)] * kb + [(-6.0, 6.0), (-4.0, 4.0), (0.05, 3.5)]
    res = minimize(fg, init, jac=True, method="L-BFGS-B", bounds=bnds, options=dict(maxiter=240, ftol=1e-12, gtol=1e-9))
    th_hat = res.x.copy()
    _, gv_fin = fg(th_hat)
    lo_b = np.array([b[0] for b in bnds])
    hi_b = np.array([b[1] for b in bnds])
    pg_fin = np.where((th_hat <= lo_b + 1e-6) & (gv_fin > 0), 0.0, np.where((th_hat >= hi_b - 1e-6) & (gv_fin < 0), 0.0, gv_fin))
    at_b = any(abs(v - lo) < 1e-4 or abs(v - hi) < 1e-4 for v, (lo, hi) in zip(th_hat, bnds))
    ok = bool((res.success or float(np.max(np.abs(pg_fin))) < 1e-7) and (not at_b))
    if not return_infl:
        return th_hat, ok

    _, sc_hat = ll_and_sc(th_hat)
    cols = []
    for j in range(p_tot):
        h = 1e-5 * (1.0 + abs(th_hat[j]))
        tp = th_hat.copy(); tp[j] += h
        tm = th_hat.copy(); tm[j] -= h
        cols.append((fg(tp)[1] - fg(tm)[1]) / (2.0 * h))
    H_full = 0.5 * (np.column_stack(cols) + np.column_stack(cols).T)
    cond_H = float(np.linalg.cond(H_full))
    if not np.isfinite(cond_H) or cond_H > 1e10:
        ok = False
        invH = np.linalg.pinv(H_full + 1e-8 * np.eye(p_tot))
    else:
        invH = np.linalg.inv(H_full)
    sc_cent = sc_hat - (ws[:, None] * sc_hat).sum(axis=0) / w_sum
    psi_beta = np.zeros((n_full, kb))
    psi_beta[idx] = ((sc_cent @ invH.T) * (n_full / w_sum))[:, :kb]
    return th_hat, psi_beta, ok



def prune_redundant_columns(M: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Return ordered column indices forming a linearly independent active basis.
    Preserves [0, ..., d-1] unchanged when M already has full column rank, and drops
    collinear or constant feature columns (such as degenerate U_{ir} == const).
    """
    M2 = M.reshape(-1, M.shape[-1])
    if len(M2) == 0:
        return np.arange(M.shape[-1], dtype=int)
    scale = max(float(np.sqrt(len(M2))), 1.0)
    keep: list[int] = []
    basis_cols: list[np.ndarray] = []
    for j in range(M2.shape[1]):
        v = M2[:, j].astype("float64", copy=True)
        for q in basis_cols:
            v = v - float(q @ v) * q
        nrm = float(np.linalg.norm(v))
        if nrm > tol * scale:
            keep.append(j)
            basis_cols.append(v / nrm)
    return np.asarray(keep, dtype=int)


def fit_iv_working_and_infl(
    d: dict,
    tr_mask: np.ndarray,
    quad: bool,
    warm_so: np.ndarray,
    w_obs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Fit working opportunistic likelihood on tr_mask & (a == 0) and return
    (beta_iv, psi_beta_on_full_n, ok_iv).
    """
    n_full = len(d["x"])
    idx = tr_mask & (d["a"] < 0.5)
    x_f, w_f, u_f = d["x"][idx], d["w"][idx], d["u"][idx]
    s_f = d["s"][idx]
    L_f, y_f = d["L"][idx], d["y_opp"][idx]
    w_sub = np.ones(len(x_f)) if w_obs is None else w_obs[idx]
    W_sub = max(float(np.sum(w_sub)), 1.0)
    lam_iv = 1e-4 / max(float(len(x_f)), 1.0)

    B_raw = bx_fn(x_f, quad)
    kb_orig = B_raw.shape[1]
    keep_B = prune_redundant_columns(B_raw)
    B = B_raw if len(keep_B) == kb_orig else B_raw[:, keep_B]
    kb = B.shape[1]

    Q_raw = np.column_stack([B_raw, w_f])
    keep_Q = prune_redundant_columns(Q_raw)
    Q = Q_raw if len(keep_Q) == Q_raw.shape[1] else Q_raw[:, keep_Q]
    ka = Q.shape[1]

    n_s = len(x_f)
    vis_mask = s_f > 0.5
    E_raw = np.stack([
        np.ones((n_s, 2)),
        np.broadcast_to(x_f[:, None], (n_s, 2)),
        np.broadcast_to(w_f[:, None], (n_s, 2)),
        u_f,
    ], axis=2)
    keep_E = prune_redundant_columns(E_raw[vis_mask] if vis_mask.any() else E_raw)
    E = E_raw if len(keep_E) == E_raw.shape[2] else E_raw[:, :, keep_E]
    ke = E.shape[2]

    Dmat_raw = np.stack([
        np.ones((n_s, 2)),
        np.broadcast_to(x_f[:, None], (n_s, 2)),
        L_f,
    ], axis=2)
    keep_D = prune_redundant_columns(Dmat_raw[vis_mask] if vis_mask.any() else Dmat_raw)
    Dmat = Dmat_raw if len(keep_D) == Dmat_raw.shape[2] else Dmat_raw[:, :, keep_D]
    kd = Dmat.shape[2]
    has_log_e_col = bool(len(keep_D) > 0 and keep_D[-1] == Dmat_raw.shape[2] - 1)
    Hf = (y_f.sum(axis=1) > 0)

    iB = slice(0, kb)
    iA = slice(kb, kb + ka)
    igs = kb + ka
    iE = slice(igs + 1, igs + 1 + ke)
    ige = iE.stop
    isig = ige + 1
    iD = slice(isig + 1, isig + 1 + kd)
    p_tot = iD.stop

    E_vis = E[vis_mask]
    L_vis = L_f[vis_mask]
    y_vis = y_f[vis_mask]
    Dmat_vis = Dmat[vis_mask]

    def ll_and_scores(th):
        h = B @ th[iB]
        psi = expit(h)
        al = Q @ th[iA]
        pi0, pi1 = expit(al), expit(al + th[igs])
        sel0 = s_f * log_expit(al) + (1.0 - s_f) * log_expit(-al)
        sel1 = s_f * log_expit(al + th[igs]) + (1.0 - s_f) * log_expit(-al - th[igs])
        sig2 = np.exp(2.0 * th[isig])
        c = th[isig] + 0.5 * np.log(2.0 * np.pi)
        ef0 = np.zeros(n_s)
        ef1 = np.zeros(n_s)
        ly = np.zeros(n_s)
        if len(L_vis) > 0:
            mu_v = np.einsum("nrk,k->nr", E_vis, th[iE])
            e0_v = L_vis - mu_v
            e1_v = e0_v - th[ige]
            ef0[vis_mask] = -2.0 * c - 0.5 * (e0_v ** 2).sum(axis=1) / sig2
            ef1[vis_mask] = -2.0 * c - 0.5 * (e1_v ** 2).sum(axis=1) / sig2
            ld_v = np.einsum("nrk,k->nr", Dmat_vis, th[iD])
            p_v = expit(ld_v)
            ly[vis_mask] = (y_vis * log_expit(ld_v) + (1.0 - y_vis) * log_expit(-ld_v)).sum(axis=1)
        l1 = log_expit(h) + sel1 + ef1 + ly
        l0 = np.where(Hf, -np.inf, log_expit(-h) + sel0 + ef0)
        ll = np.logaddexp(l1, l0)
        post = np.exp(l1 - ll)

        sc = np.zeros((n_s, p_tot))
        sc[:, iB] = (post - psi)[:, None] * B
        sc[:, iA] = (post * (s_f - pi1) + (1.0 - post) * (s_f - pi0))[:, None] * Q
        sc[:, igs] = post * (s_f - pi1)
        if len(L_vis) > 0:
            pv = post[vis_mask]
            er_v = (pv[:, None] * e1_v + (1.0 - pv[:, None]) * e0_v) / sig2
            sc[vis_mask, iE] = np.einsum("nr,nrk->nk", er_v, E_vis)
            sc[vis_mask, ige] = pv * e1_v.sum(axis=1) / sig2
            sc[vis_mask, isig] = (pv * (e1_v ** 2).sum(axis=1) + (1.0 - pv) * (e0_v ** 2).sum(axis=1)) / sig2 - 2.0
            sc[vis_mask, iD] = pv[:, None] * np.einsum("nr,nrk->nk", y_vis - p_v, Dmat_vis)
        return ll, sc

    def obj(th):
        ll, sc = ll_and_scores(th)
        nll = -float(np.sum(w_sub * ll) / W_sub) + 0.5 * lam_iv * float(np.sum(th ** 2))
        grad = -((w_sub[:, None] * sc).sum(axis=0) / W_sub) + lam_iv * th
        return nll, grad

    init = np.zeros(p_tot)
    init[iB] = warm_so[:kb_orig][keep_B]
    init[iA], _, _ = fit_logit(Q, s_f, w_obs=w_sub)
    vis = s_f > 0.5
    if vis.sum() >= 6 and ke > 0:
        Ev = E[vis].reshape(-1, ke)
        Lv = L_f[vis].reshape(-1)
        init[iE] = np.linalg.lstsq(Ev, Lv, rcond=None)[0]
        init[isig] = np.log(max(0.15, float(np.std(Lv - Ev @ init[iE]))))
    init[igs] = 0.6
    init[ige] = 0.5
    init[iD] = warm_so[kb_orig:][keep_D]

    bnds = [(-8.0, 8.0)] * p_tot
    bnds[igs] = (-5.0, 5.0)
    bnds[ige] = (-3.5, 3.5)
    bnds[isig] = (-2.5, 1.8)
    if has_log_e_col:
        bnds[iD.stop - 1] = (0.05, 3.5)
    res = minimize(obj, init, jac=True, method="L-BFGS-B", bounds=bnds, options=dict(maxiter=280, ftol=1e-13, gtol=1e-9))
    th_hat = res.x.copy()
    lo_a = np.array([b[0] for b in bnds])
    hi_a = np.array([b[1] for b in bnds])
    for _ in range(2):
        cv, gv = obj(th_hat)
        pg = np.where((th_hat <= lo_a + 1e-7) & (gv > 0), 0.0, np.where((th_hat >= hi_a - 1e-7) & (gv < 0), 0.0, gv))
        if float(np.max(np.abs(pg))) < 1e-12:
            break
        fr = ~(((th_hat <= lo_a + 1e-7) & (gv > 0)) | ((th_hat >= hi_a - 1e-7) & (gv < 0)))
        if not fr.any():
            break
        fi = np.where(fr)[0]
        cols_n = []
        g0_fr = gv[fr]
        for jj in fi:
            h_n = 2e-5 * (1.0 + abs(th_hat[jj]))
            tp = th_hat.copy(); tp[jj] += h_n
            cols_n.append((obj(tp)[1][fr] - g0_fr) / h_n)
        H_n = 0.5 * (np.column_stack(cols_n) + np.column_stack(cols_n).T)
        st_f = np.linalg.solve(H_n + 1e-11 * np.eye(len(fi)), gv[fr])
        step_n = np.zeros(p_tot); step_n[fr] = st_f
        al = 1.0
        while al >= 1e-6:
            cand = np.clip(th_hat - al * step_n, lo_a, hi_a)
            if obj(cand)[0] <= cv - 1e-4 * float(gv @ (th_hat - cand)):
                th_hat = cand
                break
            al *= 0.5
        else:
            break
    _, gv_fin = obj(th_hat)
    pg_fin = np.where((th_hat <= lo_a + 1e-6) & (gv_fin > 0), 0.0, np.where((th_hat >= hi_a - 1e-6) & (gv_fin < 0), 0.0, gv_fin))
    at_b_iv = any(abs(v - lo) < 1e-4 or abs(v - hi) < 1e-4 for v, (lo, hi) in zip(th_hat, bnds))
    ok_iv = bool((res.success or float(np.max(np.abs(pg_fin))) < 1e-7) and (not at_b_iv))

    _, sc_hat = ll_and_scores(th_hat)
    free = ~(((th_hat <= lo_a + 1e-6) & (gv_fin > 0)) | ((th_hat >= hi_a - 1e-6) & (gv_fin < 0)))
    psi_beta = np.zeros((n_full, kb_orig))
    if free.any():
        f_idx = np.where(free)[0]
        cols = []
        for j in f_idx:
            h = 1e-5 * (1.0 + abs(th_hat[j]))
            tp = th_hat.copy(); tp[j] += h
            tm = th_hat.copy(); tm[j] -= h
            cols.append((obj(tp)[1][free] - obj(tm)[1][free]) / (2.0 * h))
        H_free = np.column_stack(cols)
        H_free = 0.5 * (H_free + H_free.T)
        cond_H = float(np.linalg.cond(H_free))
        if not np.isfinite(cond_H) or cond_H > 1e10:
            ok_iv = False
        try:
            invH_f = np.linalg.inv(H_free)
        except np.linalg.LinAlgError:
            ok_iv = False
            invH_f = np.linalg.pinv(H_free + 1e-8 * np.eye(len(f_idx)))
        sc_cent = sc_hat[:, free] - (w_sub[:, None] * sc_hat[:, free]).sum(axis=0) / W_sub
        infl_free = (sc_cent @ invH_f.T) * (n_full / W_sub)
        infl_all = np.zeros((n_s, p_tot))
        infl_all[:, free] = infl_free
        if kb == kb_orig:
            psi_beta[idx] = infl_all[:, iB]
        else:
            psi_beta[np.ix_(idx, keep_B)] = infl_all[:, iB]
    beta_out = th_hat[iB] if kb == kb_orig else np.zeros(kb_orig, dtype="float64")
    if kb != kb_orig:
        beta_out[keep_B] = th_hat[iB]
    return beta_out, psi_beta, ok_iv


def solve_sieve_offset(Phi: np.ndarray, eta_off: np.ndarray, y_tilde: np.ndarray, c_lam: float = C_LAM, M_bound: float = M_BOUND, w_obs: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    n, K = Phi.shape
    w = np.ones(n, dtype=float) if w_obs is None else np.asarray(w_obs, dtype=float)
    lam = c_lam / max(n, 1)
    delta = np.zeros(K)

    def loss_and_grad(d: np.ndarray):
        eta = eta_off + Phi @ d
        loss = float(np.sum(w * (np.logaddexp(0.0, eta) - y_tilde * eta)) / n + 0.5 * lam * np.sum(d ** 2))
        p = expit(eta)
        unpen_g = (Phi.T @ (w * (p - y_tilde))) / n
        pen_g = unpen_g + lam * d
        return loss, pen_g, unpen_g, p

    for _ in range(60):
        cur_loss, grad, _, p = loss_and_grad(delta)
        if float(np.max(np.abs(grad))) < 1e-10:
            break
        H = (Phi.T * (w * p * (1.0 - p))) @ Phi / n + lam * np.eye(K)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H + 1e-10 * np.eye(K), grad, rcond=None)[0]
        al = 1.0
        accepted = False
        while al >= 1e-6:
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
            proj_g = np.where((delta <= -M_bound + 1e-7) & (grad > 0), 0.0,
                     np.where((delta >= M_bound - 1e-7) & (grad < 0), 0.0, grad))
            if float(np.max(np.abs(proj_g))) < 1e-7:
                break

    _, pen_g, unpen_g, _ = loss_and_grad(delta)
    proj_g = np.where((delta <= -M_bound + 1e-7) & (pen_g > 0), 0.0,
             np.where((delta >= M_bound - 1e-7) & (pen_g < 0), 0.0, pen_g))
    opt_ok = bool(float(np.max(np.abs(proj_g))) < 1e-7)
    boundary_hit = bool(np.max(np.abs(delta)) >= M_bound - 1e-4)
    pen_grad_inf = float(np.max(np.abs(pen_g)))
    interior_root = bool(opt_ok and (not boundary_hit) and (pen_grad_inf < 1e-7))
    return delta, dict(opt_ok=opt_ok, boundary_hit=boundary_hit, interior_root=interior_root, lam=lam)


def assemble_ivdr_stacked_infl(
    arm: dict,
    rho_mode: str,
    use_both_det: bool,
    delta_hat: np.ndarray,
    eta_off_n: np.ndarray,
    fold: np.ndarray,
    include_beta_iv: bool = True,
    m_oof_override: np.ndarray | None = None,
    infl_beta_override: list[np.ndarray] | None = None,
    in_m_key: str = "in_m_iv",
) -> np.ndarray:
    """Exact analytical stacked M-estimation influence score L_extra (n x K)."""
    d = arm["d"]
    Phi = arm["Phi"]
    n, K = Phi.shape
    a = d["a"]
    y1a, y2a = d["y1a"], d["y2a"]
    B = arm["B"]
    X1_q = arm["X1_q"]
    X2_use = arm["X2_q"] if use_both_det else arm["X2_l"]
    H_use = arm["H_both_ok"] if use_both_det else arm["H_p1_only"]
    rho_use = arm["rho_true"] if rho_mode == "true" else arm["rho_const"]
    m_oof = arm["m_iv_oof"] if m_oof_override is None else m_oof_override
    infl_b_list = arm["infl_beta_list"] if infl_beta_override is None else infl_beta_override
    psi_hat_n = expit(eta_off_n + Phi @ delta_hat)

    L_extra = np.zeros((n, K))
    for j in (0, 1):
        va = fold == j
        fs = arm["fold_nuis"][j]
        p1_va, in1, p1_raw = fs["p1_c"], fs["in1"], fs["p1_raw"]
        if use_both_det:
            p2_va, in2, p2_raw, psi_th2 = fs["p2q_c"], fs["in2q"], fs["p2q_raw"], fs["psi_th2q"]
        else:
            p2_va, in2, p2_raw, psi_th2 = fs["p2l_c"], fs["in2l"], fs["p2l_raw"], fs["psi_th2l"]

        dp1 = p1_raw * (1.0 - p1_raw) * in1
        dp2 = p2_raw * (1.0 - p2_raw) * in2
        w_ratio = a[va] / rho_use[va]
        dyt_deta1 = -(dp1 / (p1_va ** 2)) * (y1a[va] - (y1a[va] * y2a[va]) / p2_va) * w_ratio
        dyt_deta2 = -(dp2 / (p2_va ** 2)) * (y2a[va] - (y1a[va] * y2a[va]) / p1_va) * w_ratio
        G_th1 = (Phi[va].T * dyt_deta1) @ X1_q[va] / n
        G_th2 = (Phi[va].T * dyt_deta2) @ X2_use[va] / n
        L_extra += fs["psi_th1"] @ G_th1.T + psi_th2 @ G_th2.T

        if rho_mode == "const" and fs["in_rho"]:
            dyt_drho = -(a[va] / (rho_use[va] ** 2)) * (H_use[va] - m_oof[va])
            G_rho = (Phi[va].T @ dyt_drho) / n
            L_extra += np.outer(fs["psi_rho"], G_rho)

        if include_beta_iv:
            m_va = m_oof[va]
            in_m = fs.get(in_m_key, fs["in_m_iv"])
            dyt_db_va = (m_va * (1.0 - m_va) * in_m) * (1.0 - a[va] / rho_use[va])
            G_b_yt = (Phi[va].T * dyt_db_va) @ B[va] / n
            G_b_off = -(Phi.T * (psi_hat_n * (1.0 - psi_hat_n) * 0.5)) @ B / n
            G_b_tot = G_b_yt + G_b_off
            L_extra += infl_b_list[j] @ G_b_tot.T

    return L_extra




# CI_WIDTH_INSTRUMENTATION_V1: no RNG draws and no mutations of original arrays.
def _ci_mesh_width(eta, se, critical):
    return float(np.mean(expit(eta + critical * se) - expit(eta - critical * se)))


def _ci_conditional_summary(records, suffix, pw_key, unif_key, pw_weights=None):
    valid = [record for record in records if record["valid_ci"]]
    count, attempts = len(valid), len(records)
    missing = float("nan")
    if count:
        pw_width = float(np.mean([r["pw_width_" + suffix] for r in valid]))
        unif_width = float(np.mean([r["unif_width_" + suffix] for r in valid]))
        pw_values = [float(r[pw_key]) if pw_weights is None
                     else float(np.sum(pw_weights * r[pw_key])) for r in valid]
        pw_cond = float(np.mean(pw_values))
        unif_cond = float(np.mean([r[unif_key] for r in valid]))
    else:
        pw_width = unif_width = pw_cond = unif_cond = missing
    return dict(pw_width=pw_width, unif_width=unif_width,
                pw_cov_cond=pw_cond, unif_cov_cond=unif_cond,
                ci_valid_count=count, ci_attempts=attempts,
                valid_ci_rate=count / attempts if attempts else missing)


def eval_sieve_curve(Phi, Phi_q, Phi_s, Phi_plot, eta_off, eta_off_q, eta_off_s, eta_off_plot, y_tilde, nuis_ok: bool, arm_stack_cfg, xi, c_lam: float = C_LAM, w_obs: np.ndarray | None = None, prob_guard_ok: bool = True):
    n, K = Phi.shape
    w_vec = np.ones(n, dtype=float) if w_obs is None else np.asarray(w_obs, dtype=float)
    delta, info = solve_sieve_offset(Phi, eta_off, y_tilde, c_lam=c_lam, w_obs=w_vec)
    eta_n = eta_off + Phi @ delta
    psi_n = expit(eta_n)
    eta_q = eta_off_q + Phi_q @ delta
    psi_q = expit(eta_q)
    eta_s = eta_off_s + Phi_s @ delta
    eta_pl = eta_off_plot + Phi_plot @ delta
    psi_pl = expit(eta_pl)

    w = w_vec * psi_n * (1.0 - psi_n)
    Q = (Phi.T * w) @ Phi / n + info["lam"] * np.eye(K)
    cond_Q = float(np.linalg.cond(Q))
    stage1_fit_ok = bool(nuis_ok)
    full_nuis_ok = bool(stage1_fit_ok and prob_guard_ok)
    sieve_ok = bool(info["interior_root"] and np.isfinite(cond_Q) and cond_Q <= 1e10)
    valid_ci = bool(full_nuis_ok and sieve_ok)
    if not valid_ci:
        return dict(
            psi_q=psi_q, psi_pl=psi_pl, nuis_ok=full_nuis_ok,
            stage1_fit_fail=bool(not stage1_fit_ok),
            prob_guard_hit=bool(not prob_guard_ok),
            valid_ci=False, boundary_hit=bool(info["boundary_hit"] or not sieve_ok),
            pw_pl=0.0, unif_pl=0.0, pw_width_pl=float("nan"), unif_width_pl=float("nan"),
            pw_st=0.0, unif_st=0.0,
            pw_width_st=float("nan"), unif_width_st=float("nan"),
            lo_unif_pl=np.zeros_like(psi_pl), hi_unif_pl=np.ones_like(psi_pl),
        )

    Q_inv = np.linalg.inv(Q)
    L_base = Phi * (w_vec * (y_tilde - psi_n))[:, None] - info["lam"] * delta[None, :]
    IF_delta_pl = L_base @ Q_inv.T
    IF_delta_pl = IF_delta_pl - IF_delta_pl.mean(axis=0)
    V_pl = (IF_delta_pl.T @ IF_delta_pl) / (n ** 2)
    se_q_pl = np.sqrt(np.maximum(np.sum((Phi_q @ V_pl) * Phi_q, axis=1), 1e-14))
    se_s_pl = np.sqrt(np.maximum(np.sum((Phi_s @ V_pl) * Phi_s, axis=1), 1e-14))
    pw_pl = float(np.sum(W_QUAD * (np.abs(eta_q - LOGIT_PSI0_QUAD) <= 1.96 * se_q_pl)))
    boot_eta_s_pl = Phi_s @ ((IF_delta_pl.T @ xi) / n)
    c_u_pl = float(np.quantile(np.max(np.abs(boot_eta_s_pl) / se_s_pl[:, None], axis=0), 0.95))
    unif_pl = float(np.all(np.abs(eta_s - LOGIT_PSI0_SUP) <= c_u_pl * se_s_pl))
    res = dict(psi_q=psi_q, psi_pl=psi_pl, nuis_ok=full_nuis_ok, stage1_fit_fail=False, prob_guard_hit=False, valid_ci=True, boundary_hit=info["boundary_hit"],
               pw_pl=pw_pl, unif_pl=unif_pl,
               pw_width_pl=_ci_mesh_width(eta_s, se_s_pl, 1.96),
               unif_width_pl=_ci_mesh_width(eta_s, se_s_pl, c_u_pl),
               pw_st=0.0, unif_st=0.0, pw_width_st=float("nan"), unif_width_st=float("nan"))
    if arm_stack_cfg is not None:
        if len(arm_stack_cfg) == 6:
            arm, rho_mode, use_both_det, fold, include_beta, m_override = arm_stack_cfg
            infl_b_override, in_m_k = None, "in_m_iv"
        else:
            arm, rho_mode, use_both_det, fold, include_beta, m_override, infl_b_override, in_m_k = arm_stack_cfg
        extra_infl = assemble_ivdr_stacked_infl(
            arm, rho_mode, use_both_det, delta, eta_off, fold,
            include_beta_iv=include_beta, m_oof_override=m_override,
            infl_beta_override=infl_b_override, in_m_key=in_m_k,
        )
        L_st = L_base + extra_infl
        IF_delta = L_st @ Q_inv.T
        if include_beta:
            b_list = arm["infl_beta_list"] if infl_b_override is None else infl_b_override
            psi_b_sum = 0.5 * (b_list[0] + b_list[1])
            M_comb = np.column_stack([psi_b_sum, IF_delta])
            Basis_q = np.column_stack([arm["B_q"], Phi_q])
            Basis_s = np.column_stack([arm["B_g"], Phi_s])
            Basis_pl = np.column_stack([arm["B_pl"], Phi_plot])
            M_comb = M_comb - M_comb.mean(axis=0)
            V_st = (M_comb.T @ M_comb) / (n ** 2)
            se_q_st = np.sqrt(np.maximum(np.sum((Basis_q @ V_st) * Basis_q, axis=1), 1e-14))
            se_s_st = np.sqrt(np.maximum(np.sum((Basis_s @ V_st) * Basis_s, axis=1), 1e-14))
            se_pl_st = np.sqrt(np.maximum(np.sum((Basis_pl @ V_st) * Basis_pl, axis=1), 1e-14))
            boot_eta_s = Basis_s @ ((M_comb.T @ xi) / n)
        else:
            IF_delta = IF_delta - IF_delta.mean(axis=0)
            V_st = (IF_delta.T @ IF_delta) / (n ** 2)
            se_q_st = np.sqrt(np.maximum(np.sum((Phi_q @ V_st) * Phi_q, axis=1), 1e-14))
            se_s_st = np.sqrt(np.maximum(np.sum((Phi_s @ V_st) * Phi_s, axis=1), 1e-14))
            se_pl_st = np.sqrt(np.maximum(np.sum((Phi_plot @ V_st) * Phi_plot, axis=1), 1e-14))
            boot_eta_s = Phi_s @ ((IF_delta.T @ xi) / n)
        pw_st = float(np.sum(W_QUAD * (np.abs(eta_q - LOGIT_PSI0_QUAD) <= 1.96 * se_q_st)))
        c_u_st = float(np.quantile(np.max(np.abs(boot_eta_s) / se_s_st[:, None], axis=0), 0.95))
        unif_st = float(np.all(np.abs(eta_s - LOGIT_PSI0_SUP) <= c_u_st * se_s_st))
        res.update(
            pw_st=pw_st, unif_st=unif_st,
            pw_width_st=_ci_mesh_width(eta_s, se_s_st, 1.96),
            unif_width_st=_ci_mesh_width(eta_s, se_s_st, c_u_st),
            lo_unif_pl=expit(eta_pl - c_u_st * se_pl_st),
            hi_unif_pl=expit(eta_pl + c_u_st * se_pl_st),
            se_s_st=se_s_st, delta=delta,
        )
    return res


def fit_arm_nuis(d: dict, quad: bool, fold: np.ndarray, K: int = 4, w_tr_nuis: np.ndarray | None = None) -> dict:
    x = d["x"]
    n = len(x)
    w_tr = np.ones(n) if w_tr_nuis is None else w_tr_nuis
    B = bx_fn(x, quad)
    B_q = bx_fn(X_QUAD, quad)
    B_g = bx_fn(X_SUP, quad)
    B_pl = bx_fn(X_PLOT, quad)
    Phi = sieve_basis(x, K)
    X1_q = bx_fn(x, True)
    X2_q = bx_fn(x, True)
    X2_l = bx_fn(x, False)

    m_iv_oof = np.zeros(n)
    m_so_oof = np.zeros(n)
    betas_iv, betas_so = [], []
    infl_beta_list = []
    infl_beta_so_list = []
    H_both_ok = np.zeros(n)
    H_p1_only = np.zeros(n)
    rho_const_oof = np.zeros(n)
    fold_nuis = []

    det_both_ok_flag = True
    det_p1_ok_flag = True
    so_ok_flag = True
    iv_ok_flag = True
    so_ok_folds = []
    iv_ok_folds = []
    in_m_so_folds = []
    in_m_iv_folds = []
    prob_rho_ok = True
    prob_det_both_ok = True
    prob_det_p1_ok = True

    for j in (0, 1):
        tr, va = fold != j, fold == j
        th_so, infl_b_so, ok_so = fit_so_curve(x, d["L"], d["y_opp"], tr & (d["s"] > 0.5), quad, w_obs=w_tr, return_infl=True)
        so_ok_flag = bool(so_ok_flag and ok_so)
        so_ok_folds.append(bool(ok_so))
        b_so = th_so[:B.shape[1]]
        betas_so.append(b_so)
        infl_beta_so_list.append(infl_b_so)
        a_p, _ = shrinking_bounds(int((tr & (d["a"] > 0.5)).sum()), k_visits=2)
        _, a_rho = shrinking_bounds(int(tr.sum()), k_visits=2)

        m_so_raw = expit(B[va] @ b_so)
        in_m_so = (m_so_raw > 1e-4) & (m_so_raw < 1.0 - 1e-4)
        in_m_so_folds.append(bool(in_m_so.all()))
        m_so_oof[va] = np.clip(m_so_raw, 1e-4, 1.0 - 1e-4)

        b_iv, infl_b, ok_iv = fit_iv_working_and_infl(d, tr, quad, th_so, w_obs=w_tr)
        iv_ok_flag = bool(iv_ok_flag and ok_iv)
        iv_ok_folds.append(bool(ok_iv))
        betas_iv.append(b_iv)
        infl_beta_list.append(infl_b)
        m_raw = expit(B[va] @ b_iv)
        in_m_iv = (m_raw > 1e-4) & (m_raw < 1.0 - 1e-4)
        in_m_iv_folds.append(bool(in_m_iv.all()))
        m_iv_oof[va] = np.clip(m_raw, 1e-4, 1.0 - 1e-4)

        w_tr_sum = float(np.sum(w_tr[tr]))
        rho_raw = float(np.sum(w_tr[tr] * d["a"][tr]) / max(w_tr_sum, 1.0))
        in_rho = bool(a_rho < rho_raw < 1.0 - a_rho)
        prob_rho_ok = bool(prob_rho_ok and in_rho)
        rho_const_oof[va] = np.clip(rho_raw, a_rho, 1.0 - a_rho)
        psi_rho = np.zeros(n)
        psi_rho[tr] = (d["a"][tr] - rho_raw) * (n / max(w_tr_sum, 1.0))

        m_tr1 = tr & (d["a"] > 0.5) & (d["y2a"] > 0.5)
        m_tr2 = tr & (d["a"] > 0.5) & (d["y1a"] > 0.5)
        th1_q, invH1_q, ok1_q = fit_logit(X1_q[m_tr1], d["y1a"][m_tr1], w_obs=w_tr[m_tr1])
        th2_q, invH2_q, ok2_q = fit_logit(X2_q[m_tr2], d["y2a"][m_tr2], w_obs=w_tr[m_tr2])
        th2_l, invH2_l, ok2_l = fit_logit(X2_l[m_tr2], d["y2a"][m_tr2], w_obs=w_tr[m_tr2])
        det_both_ok_flag = bool(det_both_ok_flag and ok1_q and ok2_q)
        det_p1_ok_flag = bool(det_p1_ok_flag and ok1_q and ok2_l)

        p1_raw = expit(X1_q[va] @ th1_q)
        p2q_raw = expit(X2_q[va] @ th2_q)
        p2l_raw = expit(X2_l[va] @ th2_l)
        in1 = (p1_raw > a_p) & (p1_raw < 1.0 - a_p)
        in2q = (p2q_raw > a_p) & (p2q_raw < 1.0 - a_p)
        in2l = (p2l_raw > a_p) & (p2l_raw < 1.0 - a_p)
        prob_det_both_ok = bool(prob_det_both_ok and in1.all() and in2q.all())
        prob_det_p1_ok = bool(prob_det_p1_ok and in1.all() and in2l.all())
        p1_c = np.clip(p1_raw, a_p, 1.0 - a_p)
        p2q_c = np.clip(p2q_raw, a_p, 1.0 - a_p)
        p2l_c = np.clip(p2l_raw, a_p, 1.0 - a_p)

        y1v, y2v = d["y1a"][va], d["y2a"][va]
        H_both_ok[va] = y1v / p1_c + y2v / p2q_c - (y1v * y2v) / (p1_c * p2q_c)
        H_p1_only[va] = y1v / p1_c + y2v / p2l_c - (y1v * y2v) / (p1_c * p2l_c)

        w1_sum = max(float(np.sum(w_tr[m_tr1])), 1.0)
        w2_sum = max(float(np.sum(w_tr[m_tr2])), 1.0)
        psi_th1 = np.zeros((n, len(th1_q)))
        if m_tr1.sum() > 0:
            psi_th1[m_tr1] = ((d["y1a"][m_tr1] - expit(X1_q[m_tr1] @ th1_q))[:, None] * X1_q[m_tr1]) @ invH1_q.T * (n / w1_sum)
        psi_th2q = np.zeros((n, len(th2_q)))
        psi_th2l = np.zeros((n, len(th2_l)))
        if m_tr2.sum() > 0:
            psi_th2q[m_tr2] = ((d["y2a"][m_tr2] - expit(X2_q[m_tr2] @ th2_q))[:, None] * X2_q[m_tr2]) @ invH2_q.T * (n / w2_sum)
            psi_th2l[m_tr2] = ((d["y2a"][m_tr2] - expit(X2_l[m_tr2] @ th2_l))[:, None] * X2_l[m_tr2]) @ invH2_l.T * (n / w2_sum)

        fold_nuis.append(dict(
            p1_raw=p1_raw, p1_c=p1_c, in1=in1, psi_th1=psi_th1,
            p2q_raw=p2q_raw, p2q_c=p2q_c, in2q=in2q, psi_th2q=psi_th2q,
            p2l_raw=p2l_raw, p2l_c=p2l_c, in2l=in2l, psi_th2l=psi_th2l,
            psi_rho=psi_rho, in_rho=in_rho, in_m_iv=in_m_iv, in_m_so=in_m_so,
        ))

    b_iv_bar = 0.5 * (betas_iv[0] + betas_iv[1])
    b_so_bar = 0.5 * (betas_so[0] + betas_so[1])
    return dict(
        d=d, B=B, B_q=B_q, B_g=B_g, B_pl=B_pl, Phi=Phi,
        X1_q=X1_q, X2_q=X2_q, X2_l=X2_l,
        m_iv_oof=m_iv_oof, m_so_oof=m_so_oof,
        eta_iv_n=B @ b_iv_bar, eta_iv_q=B_q @ b_iv_bar, eta_iv_g=B_g @ b_iv_bar, eta_iv_pl=B_pl @ b_iv_bar,
        eta_so_n=B @ b_so_bar, eta_so_q=B_q @ b_so_bar, eta_so_g=B_g @ b_so_bar, eta_so_pl=B_pl @ b_so_bar,
        H_both_ok=H_both_ok, H_p1_only=H_p1_only,
        rho_true=rho0_fn(x), rho_const=rho_const_oof,
        infl_beta_list=infl_beta_list,
        infl_beta_so_list=infl_beta_so_list,
        fold_nuis=fold_nuis,
        det_both_ok_flag=det_both_ok_flag,
        det_p1_ok_flag=det_p1_ok_flag,
        so_ok_flag=so_ok_flag,
        iv_ok_flag=iv_ok_flag,
        betas_iv=betas_iv,
        betas_so=betas_so,
        so_ok_folds=so_ok_folds,
        iv_ok_folds=iv_ok_folds, in_m_so_folds=in_m_so_folds, in_m_iv_folds=in_m_iv_folds, prob_rho_ok=prob_rho_ok, prob_det_both_ok=prob_det_both_ok, prob_det_p1_ok=prob_det_p1_ok,
    )


def fit_isdm_study3(d: dict, use_both_det: bool) -> tuple[np.ndarray, np.ndarray, bool, bool, bool]:
    """Joint-likelihood integrated occupancy (Doser et al., 2022) on Study 3."""
    x = d["x"]
    n = len(x)
    Phi = sieve_basis(x, 4)
    K = 4
    X1 = bx_fn(x, True)
    X2 = bx_fn(x, True) if use_both_det else bx_fn(x, False)
    k1, k2 = X1.shape[1], X2.shape[1]

    a_mask = d["a"] > 0.5
    s_mask = d["s"] > 0.5

    Phi_a = Phi[a_mask]
    X1_a = X1[a_mask]
    X2_a = X2[a_mask]
    y1a = d["y1a"][a_mask]
    y2a = d["y2a"][a_mask]
    Da = ((y1a + y2a) > 0).astype(float)

    Phi_s = Phi[s_mask]
    Xs = x[s_mask]
    Ls = d["L"][s_mask]
    ys = d["y_opp"][s_mask]
    Ds = (ys.sum(axis=1) > 0).astype(float)
    Dmat = np.stack((np.ones_like(Ls), np.broadcast_to(Xs[:, None], Ls.shape), Ls), axis=2)

    lam = C_LAM / max(n, 1)
    lam_det = 1e-6 / max(n, 1)
    iD = slice(0, K)
    iA1 = slice(K, K + k1)
    iA2 = slice(K + k1, K + k1 + k2)
    iO = slice(K + k1 + k2, K + k1 + k2 + 3)
    p_tot = K + k1 + k2 + 3
    inv_n = 1.0 / n

    def nll_grad(th):
        delta = th[iD]
        t1 = th[iA1]
        t2 = th[iA2]
        to = th[iO]

        ha = Phi_a @ delta
        psia = expit(ha)
        la1 = X1_a @ t1
        la2 = X2_a @ t2
        pa1, pa2 = expit(la1), expit(la2)
        lya = y1a * log_expit(la1) + (1.0 - y1a) * log_expit(-la1) + y2a * log_expit(la2) + (1.0 - y2a) * log_expit(-la2)
        l1a = log_expit(ha) + lya
        lla = np.logaddexp(l1a, np.where(Da > 0, -np.inf, log_expit(-ha)))
        posta = np.exp(l1a - lla)

        hs = Phi_s @ delta
        psis = expit(hs)
        ld = np.einsum("nrk,k->nr", Dmat, to)
        po = expit(ld)
        lyo = (ys * log_expit(ld) + (1.0 - ys) * log_expit(-ld)).sum(axis=1)
        l1s = log_expit(hs) + lyo
        lls = np.logaddexp(l1s, np.where(Ds > 0, -np.inf, log_expit(-hs)))
        posts = np.exp(l1s - lls)

        g_d = (Phi_a.T @ (posta - psia) + Phi_s.T @ (posts - psis)) * inv_n
        g_a1 = (X1_a.T @ (posta * (y1a - pa1))) * inv_n
        g_a2 = (X2_a.T @ (posta * (y2a - pa2))) * inv_n
        g_o = np.einsum("nr,nrk->k", posts[:, None] * (ys - po), Dmat) * inv_n

        pen = 0.5 * lam * float(np.dot(delta, delta)) + 0.5 * lam_det * float(np.dot(th[K:], th[K:]))
        nll = -float(lla.sum() + lls.sum()) * inv_n + pen
        grad = np.empty(p_tot)
        grad[iD] = -g_d + lam * delta
        grad[iA1] = -g_a1 + lam_det * t1
        grad[iA2] = -g_a2 + lam_det * t2
        grad[iO] = -g_o + lam_det * to
        return nll, grad

    init = np.zeros(p_tot)
    init[iA1] = [0.5, 0.0] + ([0.0] if k1 == 3 else [])
    init[iA2] = [0.5, 0.0] + ([0.0] if k2 == 3 else [])
    init[iO] = [-0.25, 0.25, 0.85]
    bnds = [(-12.0, 12.0)] * K + [(-7.0, 7.0)] * (k1 + k2) + [(-6.0, 6.0), (-4.0, 4.0), (0.05, 3.5)]
    res = minimize(nll_grad, init, jac=True, method="L-BFGS-B", bounds=bnds, options=dict(maxiter=280, ftol=1e-12, gtol=1e-8))
    th_hat = res.x
    _, grad_hat = nll_grad(th_hat)
    lo_b = np.array([b[0] for b in bnds])
    hi_b = np.array([b[1] for b in bnds])
    proj_g = np.where((th_hat <= lo_b + 1e-6) & (grad_hat > 0), 0.0, np.where((th_hat >= hi_b - 1e-6) & (grad_hat < 0), 0.0, grad_hat))
    opt_ok = bool(res.success or float(np.max(np.abs(proj_g))) < 1e-6)
    at_b = any(abs(v - lo) < 1e-4 or abs(v - hi) < 1e-4 for v, (lo, hi) in zip(th_hat, bnds))
    interior_ok = bool(opt_ok and (not at_b))

    delta, t1, t2, to = th_hat[iD], th_hat[iA1], th_hat[iA2], th_hat[iO]
    ha = Phi_a @ delta; psia = expit(ha)
    la1, la2 = X1_a @ t1, X2_a @ t2
    pa1, pa2 = expit(la1), expit(la2)
    lya = y1a * log_expit(la1) + (1.0 - y1a) * log_expit(-la1) + y2a * log_expit(la2) + (1.0 - y2a) * log_expit(-la2)
    l1a = log_expit(ha) + lya
    lla = np.logaddexp(l1a, np.where(Da > 0, -np.inf, log_expit(-ha)))
    posta = np.exp(l1a - lla)

    hs = Phi_s @ delta; psis = expit(hs)
    ld = np.einsum("nrk,k->nr", Dmat, to); po = expit(ld)
    lyo = (ys * log_expit(ld) + (1.0 - ys) * log_expit(-ld)).sum(axis=1)
    l1s = log_expit(hs) + lyo
    lls = np.logaddexp(l1s, np.where(Ds > 0, -np.inf, log_expit(-hs)))
    posts = np.exp(l1s - lls)

    sc_hat = np.zeros((n, p_tot))
    sc_hat[a_mask, iD] = (posta - psia)[:, None] * Phi_a
    sc_hat[a_mask, iA1] = (posta * (y1a - pa1))[:, None] * X1_a
    sc_hat[a_mask, iA2] = (posta * (y2a - pa2))[:, None] * X2_a
    sc_hat[s_mask, iD] = (posts - psis)[:, None] * Phi_s
    sc_hat[s_mask, iO] = posts[:, None] * np.einsum("nr,nrk->nk", ys - po, Dmat)

    cols = []
    for j in range(p_tot):
        h = 1e-5 * (1.0 + abs(th_hat[j]))
        tp = th_hat.copy(); tp[j] += h
        tm = th_hat.copy(); tm[j] -= h
        cols.append((nll_grad(tp)[1] - nll_grad(tm)[1]) / (2.0 * h))
    H = 0.5 * (np.column_stack(cols) + np.column_stack(cols).T)
    cond_H = float(np.linalg.cond(H))
    cov_ok = bool(np.isfinite(cond_H) and cond_H <= 1e10)
    if cov_ok:
        H_inv = np.linalg.inv(H)
        sc_c = sc_hat - sc_hat.mean(axis=0)
        IF_delta = (sc_c @ H_inv.T)[:, iD]
    else:
        IF_delta = np.full((n, K), np.nan)
    return delta, IF_delta, opt_ok, interior_ok, cov_ok


def run_one_rep(args):
    n, seed = args
    rng = np.random.default_rng(seed)
    xi = rng.standard_normal((n, 250))
    d_valid = gen_arm_data(n, True, rng)
    d_wrong = gen_arm_data(n, False, rng)
    rng_mild = np.random.default_rng(seed + 555555)
    d_mild = gen_arm_data_mild(n, rng_mild)

    fold = np.arange(n) % 2
    K = 4
    Phi_q = sieve_basis(X_QUAD, K)
    Phi_s = sieve_basis(X_SUP, K)
    Phi_pl = sieve_basis(X_PLOT, K)

    arm_ok = fit_arm_nuis(d_valid, True, fold, K=K)
    arm_mild = fit_arm_nuis(d_mild, False, fold, K=K)
    arm_bad = fit_arm_nuis(d_wrong, False, fold, K=K)

    _isdm_cache = {}
    def eval_scenario(arm: dict, rho_mode: str, use_both_det: bool):
        d = arm["d"]
        Phi = arm["Phi"]
        a = d["a"]
        H = arm["H_both_ok"] if use_both_det else arm["H_p1_only"]
        rho_use = arm["rho_true"] if rho_mode == "true" else arm["rho_const"]
        det_ok = arm["det_both_ok_flag"] if use_both_det else arm["det_p1_ok_flag"]
        prob_ao_ok = bool((arm["prob_det_both_ok"] if use_both_det else arm["prob_det_p1_ok"]) and (True if rho_mode == "true" else arm["prob_rho_ok"]))
        prob_so_ok = bool(prob_ao_ok and all(arm["in_m_so_folds"]))
        prob_iv_ok = bool(prob_ao_ok and all(arm["in_m_iv_folds"]))

        yt_ao = (a / rho_use) * H
        yt_sodr = arm["m_so_oof"] + (a / rho_use) * (H - arm["m_so_oof"])
        yt_ivdr = arm["m_iv_oof"] + (a / rho_use) * (H - arm["m_iv_oof"])

        r_ao = eval_sieve_curve(
            Phi, Phi_q, Phi_s, Phi_pl,
            np.zeros(n), np.zeros(len(X_QUAD)), np.zeros(len(X_SUP)), np.zeros(len(X_PLOT)),
            yt_ao, det_ok, (arm, rho_mode, use_both_det, fold, False, np.zeros(n)), xi, c_lam=C_LAM, prob_guard_ok=prob_ao_ok
        )
        r_sodr = eval_sieve_curve(
            Phi, Phi_q, Phi_s, Phi_pl,
            arm["eta_so_n"], arm["eta_so_q"], arm["eta_so_g"], arm["eta_so_pl"],
            yt_sodr, bool(det_ok and arm["so_ok_flag"]),
            (arm, rho_mode, use_both_det, fold, True, arm["m_so_oof"], arm["infl_beta_so_list"], "in_m_so"),
            xi, c_lam=C_LAM, prob_guard_ok=prob_so_ok
        )
        r_ivdr = eval_sieve_curve(
            Phi, Phi_q, Phi_s, Phi_pl,
            arm["eta_iv_n"], arm["eta_iv_q"], arm["eta_iv_g"], arm["eta_iv_pl"],
            yt_ivdr, bool(det_ok and arm["iv_ok_flag"]), (arm, rho_mode, use_both_det, fold, True, None), xi, c_lam=C_LAM, prob_guard_ok=prob_iv_ok
        )
        r_ivdr["m_iv_pl"] = expit(arm["eta_iv_pl"])
        r_ivdr["m_iv_q"] = expit(arm["eta_iv_q"])
        r_sodr_unpen = eval_sieve_curve(
            Phi, Phi_q, Phi_s, Phi_pl,
            arm["eta_so_n"], arm["eta_so_q"], arm["eta_so_g"], arm["eta_so_pl"],
            yt_sodr, bool(det_ok and arm["so_ok_flag"]), None, xi, c_lam=0.0, prob_guard_ok=prob_so_ok
        )
        _ck = (id(d), bool(use_both_det))
        if _ck not in _isdm_cache:
            _isdm_cache[_ck] = fit_isdm_study3(d, use_both_det)
        d_isdm, IF_isdm, opt_i, int_i, cov_i = _isdm_cache[_ck]
        isdm_bnd = bool(opt_i and (not int_i))
        isdm_val = bool(opt_i and int_i and cov_i)
        def _ev_if_s3(d_v, IF_m, nuis_f, bnd_f, val_f):
            eq_v, es_v, epl_v = Phi_q @ d_v, Phi_s @ d_v, Phi_pl @ d_v
            pq_v, ppl_v = expit(eq_v), expit(epl_v)
            if not (val_f and np.all(np.isfinite(IF_m))):
                return dict(psi_q=pq_v, psi_pl=ppl_v, nuis_ok=nuis_f, stage1_fit_fail=bool(not nuis_f), prob_guard_hit=False, valid_ci=False, boundary_hit=bnd_f,
                            pw_st=0.0, unif_st=0.0, pw_width_st=float("nan"), unif_width_st=float("nan"))
            IF_m = IF_m - IF_m.mean(axis=0)
            V_if = (IF_m.T @ IF_m) / (n ** 2)
            seq = np.sqrt(np.maximum(np.sum((Phi_q @ V_if) * Phi_q, axis=1), 1e-14))
            ses = np.sqrt(np.maximum(np.sum((Phi_s @ V_if) * Phi_s, axis=1), 1e-14))
            pw_v = float(np.sum(W_QUAD * (np.abs(eq_v - LOGIT_PSI0_QUAD) <= 1.96 * seq)))
            cu_v = float(np.quantile(np.max(np.abs(Phi_s @ ((IF_m.T @ xi) / n)) / ses[:, None], axis=0), 0.95))
            un_v = float(np.all(np.abs(es_v - LOGIT_PSI0_SUP) <= cu_v * ses))
            return dict(psi_q=pq_v, psi_pl=ppl_v, nuis_ok=nuis_f, stage1_fit_fail=False, prob_guard_hit=False, valid_ci=True, boundary_hit=bnd_f,
                        pw_st=pw_v, unif_st=un_v, pw_width_st=_ci_mesh_width(es_v, ses, 1.96), unif_width_st=_ci_mesh_width(es_v, ses, cu_v))
        r_isdm = _ev_if_s3(d_isdm, IF_isdm, True, isdm_bnd, isdm_val)
        vd_ok, pool_sel = False, False
        if r_ao["valid_ci"] and isdm_val:
            d_ao_v = r_ao["delta"]
            psi_ao_n = expit(Phi @ d_ao_v)
            Q_ao = (Phi.T * (psi_ao_n * (1.0 - psi_ao_n))) @ Phi / n + (C_LAM / max(n, 1)) * np.eye(K)
            extra_ao = assemble_ivdr_stacked_infl(arm, rho_mode, use_both_det, d_ao_v, np.zeros(n), fold, include_beta_iv=False, m_oof_override=np.zeros(n))
            IF_ao_vec = (Phi * (yt_ao - psi_ao_n)[:, None] - (C_LAM / max(n, 1)) * d_ao_v[None, :] + extra_ao) @ np.linalg.inv(Q_ao).T
            diff_d = d_isdm - d_ao_v
            IF_diff = IF_isdm - IF_ao_vec
            IF_diff = IF_diff - IF_diff.mean(axis=0)
            V_diff = (IF_diff.T @ IF_diff) / (n ** 2)
            cond_vd = float(np.linalg.cond(V_diff))
            if np.isfinite(cond_vd) and cond_vd <= 1e10:
                vd_ok = True
                pool_sel = bool(float(diff_d @ np.linalg.inv(V_diff) @ diff_d) <= float(chi2.ppf(0.95, df=K)))
        else:
            d_ao_v, _ = solve_sieve_offset(Phi, np.zeros(n), yt_ao, c_lam=C_LAM)
            IF_ao_vec = np.full((n, K), np.nan)
        r_pt = _ev_if_s3(d_isdm if pool_sel else d_ao_v, IF_isdm if pool_sel else IF_ao_vec,
                         bool(det_ok and isdm_val and vd_ok), isdm_bnd if pool_sel else r_ao["boundary_hit"],
                         bool(det_ok and isdm_val and vd_ok and r_ao["valid_ci"]))
        r_pt["pool_sel"] = bool(pool_sel)
        # Box-reset variants: deterministic zero-offset reset (eta_off=0, m_oof=0.5) on boundary-hit folds
        def _eval_box_reset(betas_f, ok_folds, in_m_folds, infl_list, in_m_k):
            fold_active = [bool(ok_folds[j] and in_m_folds[j]) for j in (0, 1)]
            if all(fold_active):
                return dict(r_ivdr if in_m_k == "in_m_iv" else r_sodr)
            b_rst = [betas_f[j] if fold_active[j] else np.zeros_like(betas_f[j]) for j in (0, 1)]
            infl_rst = [infl_list[j] if fold_active[j] else np.zeros_like(infl_list[j]) for j in (0, 1)]
            m_rst = np.zeros(n)
            for j in (0, 1):
                va = fold == j
                m_rst[va] = np.clip(expit(arm["B"][va] @ b_rst[j]), 1e-4, 1.0 - 1e-4) if fold_active[j] else 0.5
            b_bar_r = 0.5 * (b_rst[0] + b_rst[1])
            yt_r = m_rst + (a / rho_use) * (H - m_rst)
            rr_b = eval_sieve_curve(
                Phi, Phi_q, Phi_s, Phi_pl,
                arm["B"] @ b_bar_r, arm["B_q"] @ b_bar_r, arm["B_g"] @ b_bar_r, arm["B_pl"] @ b_bar_r,
                yt_r, bool(det_ok),
                (arm, rho_mode, use_both_det, fold, True, m_rst, infl_rst, in_m_k),
                xi, c_lam=C_LAM, prob_guard_ok=prob_ao_ok,
            )
            rr_b.pop("se_s_st", None)
            rr_b.pop("delta", None)
            return rr_b

        r_ivdr_br = _eval_box_reset(arm["betas_iv"], arm["iv_ok_folds"], arm["in_m_iv_folds"], arm["infl_beta_list"], "in_m_iv")
        r_sodr_br = _eval_box_reset(arm["betas_so"], arm["so_ok_folds"], arm["in_m_so_folds"], arm["infl_beta_so_list"], "in_m_so")

        for rr in (r_ao, r_sodr, r_ivdr):
            rr.pop("se_s_st", None)
            rr.pop("delta", None)
        return dict(
            ISDM=r_isdm, PT_ISDM=r_pt, AO=r_ao,
            SO_DR=r_sodr, IV_DR=r_ivdr, SO_DR_UNPEN=r_sodr_unpen,
            IV_DR_BR=r_ivdr_br, SO_DR_BR=r_sodr_br,
        )

    return {
        "All correct": eval_scenario(arm_ok, "true", True),
        "Case A-mild": eval_scenario(arm_mild, "true", False),
        "Case A": eval_scenario(arm_bad, "true", False),
        "Case B": eval_scenario(arm_ok, "const", False),
        "Both wrong": eval_scenario(arm_bad, "const", False),
    }


def compute_population_benchmarks() -> dict:
    """Exact Gauss-Legendre population KL pseudo-true SO-Q/SO-L IAB and site-selection shifts."""
    def v_pdf(v: np.ndarray) -> np.ndarray:
        a_u, sig = 1.275, 0.55
        return (erf((v + a_u) / (np.sqrt(2.0) * sig)) - erf((v - a_u) / (np.sqrt(2.0) * sig))) / (4.0 * a_u)

    vq, wvq = np.polynomial.legendre.leggauss(64)
    v_grid = 4.5 * vq
    v_w = 4.5 * wvq * v_pdf(v_grid)

    xq64, wx64 = np.polynomial.legendre.leggauss(64)
    xg = 1.5 * xq64
    wxg = wx64 / 2.0
    wq32, ww32 = np.polynomial.legendre.leggauss(32)
    wg = 1.5 * wq32
    wwg = ww32 / 2.0

    psi0_64 = psi0_fn(xg)
    rho0_64 = rho0_fn(xg)
    lin_64 = -0.20 + 0.40 * xg[:, None] - 0.30 * (xg[:, None] ** 2 - 0.75) + 1.15 * wg[None, :]
    pi0_xw = expit(lin_64)
    pi1_xw = expit(lin_64 + 1.25)

    # Pure site-selection shifts:
    # (1) Conditional on (X_i, W_i) among S_i = 1: a_0(x, w) = P_0(Z_i=1 | X_i=x, W_i=w, S_i=1)
    a0_xw = (psi0_64[:, None] * pi1_xw) / (psi0_64[:, None] * pi1_xw + (1.0 - psi0_64[:, None]) * pi0_xw)
    shift_x_cond_w = np.sum(wwg[None, :] * np.abs(a0_xw - psi0_64[:, None]), axis=1)
    mean_shift_cond_xw = float(np.sum(wxg * shift_x_cond_w))
    min_shift_x = float(np.min(shift_x_cond_w))
    max_shift_x = float(np.max(shift_x_cond_w))

    # (2) Marginalised over W_i among S_i = 1: a_0^{marg}(x) = P_0(Z_i=1 | X_i=x, S_i=1)
    pi0_x = np.sum(wwg[None, :] * pi0_xw, axis=1)
    pi1_x = np.sum(wwg[None, :] * pi1_xw, axis=1)
    a0_marg_x = (psi0_64 * pi1_x) / (psi0_64 * pi1_x + (1.0 - psi0_64) * pi0_x)
    mean_shift_marg_x = float(np.sum(wxg * np.abs(a0_marg_x - psi0_64)))

    # Population KL pseudo-true unanchored opportunistic likelihood (SO) under valid DGP:
    w_z0_xw = (1.0 - rho0_64[:, None]) * (1.0 - psi0_64[:, None]) * pi0_xw * wxg[:, None] * wwg[None, :]
    w_z1_xw = (1.0 - rho0_64[:, None]) * psi0_64[:, None] * pi1_xw * wxg[:, None] * wwg[None, :]
    mu0_xw = 0.15 + 0.30 * xg[:, None] + 0.25 * wg[None, :]
    mu1_xw = mu0_xw + 0.90
    L0_xwv = mu0_xw[:, :, None] + v_grid[None, None, :]
    L1_xwv = mu1_xw[:, :, None] + v_grid[None, None, :]
    p0_xwv = expit(-0.25 + 0.30 * xg[:, None, None] + 0.90 * L1_xwv)
    q0_xwv = 1.0 - p0_xwv

    def _solve_pop_so(quad: bool) -> tuple[float, float]:
        Bx = bx_fn(xg, quad)
        kb = Bx.shape[1]

        def neg_pop_ll(th: np.ndarray) -> float:
            h = Bx @ th[:kb]
            psi = expit(h)
            log_psi = log_expit(h)
            ld0 = th[kb] + th[kb + 1] * xg[:, None, None] + th[kb + 2] * L0_xwv
            qt0 = expit(-ld0)
            ll_z0_xw = np.zeros((64, 32))
            for ix in range(64):
                qt0_ix = qt0[ix]
                mix0 = psi[ix] * (qt0_ix[:, :, None] * qt0_ix[:, None, :]) + (1.0 - psi[ix])
                ll_z0_xw[ix] = np.einsum("v,u,wvu->w", v_w, v_w, np.log(np.maximum(mix0, 1e-300)))
            ll_z0 = np.sum(w_z0_xw * ll_z0_xw)

            ld1 = th[kb] + th[kb + 1] * xg[:, None, None] + th[kb + 2] * L1_xwv
            lp1 = log_expit(ld1)
            lq1 = log_expit(-ld1)
            qt1 = expit(-ld1)
            term_single = 2.0 * np.sum((p0_xwv * lp1 + q0_xwv * lq1) * v_w[None, None, :], axis=2)
            Eq0 = np.sum(q0_xwv * v_w[None, None, :], axis=2)
            term_pos_logpsi = (1.0 - Eq0 ** 2) * log_psi[:, None]
            Eq0_lq = np.sum(q0_xwv * lq1 * v_w[None, None, :], axis=2)
            term_sub = -2.0 * Eq0 * Eq0_lq
            term_zero = np.zeros((64, 32))
            for ix in range(64):
                q0_w = q0_xwv[ix] * v_w[None, :]
                qt1_ix = qt1[ix]
                mix1 = psi[ix] * (qt1_ix[:, :, None] * qt1_ix[:, None, :]) + (1.0 - psi[ix])
                term_zero[ix] = np.einsum("wv,wu,wvu->w", q0_w, q0_w, np.log(np.maximum(mix1, 1e-300)))
            ll_z1 = np.sum(w_z1_xw * (term_single + term_pos_logpsi + term_sub + term_zero))
            return -float((ll_z0 + ll_z1) / np.sum(w_z0_xw + w_z1_xw))

        init = np.zeros(kb + 3)
        init[kb:] = [-0.25, 0.25, 0.85]
        bnds = [(-8.0, 8.0)] * kb + [(-6.0, 6.0), (-4.0, 4.0), (0.05, 3.5)]
        res = minimize(neg_pop_ll, init, method="L-BFGS-B", bounds=bnds, options=dict(ftol=1e-12, gtol=1e-9, maxiter=300))
        psi_star = expit(bx_fn(X_QUAD, quad) @ res.x[:kb])
        iab_s = float(np.sum(W_QUAD * np.abs(psi_star - PSI0_QUAD)))
        rimse_s = float(np.sqrt(np.sum(W_QUAD * (psi_star - PSI0_QUAD) ** 2)))
        return iab_s, rimse_s

    iab_so_q, rimse_so_q = _solve_pop_so(True)
    iab_so_l, rimse_so_l = _solve_pop_so(False)
    return dict(
        so_quad_pseudo_true_iab=round(iab_so_q, 4),
        so_quad_pseudo_true_rimse=round(rimse_so_q, 4),
        so_linear_pseudo_true_iab=round(iab_so_l, 4),
        so_linear_pseudo_true_rimse=round(rimse_so_l, 4),
        mean_abs_site_selection_shift_cond_xw=round(mean_shift_cond_xw, 4),
        pointwise_site_selection_shift_min_x=round(min_shift_x, 4),
        pointwise_site_selection_shift_max_x=round(max_shift_x, 4),
        mean_abs_site_selection_shift_marg_x=round(mean_shift_marg_x, 4),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--out", "--out-file", dest="out_file", type=Path, default=None)
    parser.add_argument("--reps", type=int, default=500)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--population-only", action="store_true", help="Compute deterministic population quadrature benchmarks and exit.")
    args_cli = parser.parse_args()

    out_root = args_cli.out_dir or (default_project_root() / "experiment/i1_i2")
    out_root.mkdir(parents=True, exist_ok=True)
    out_path = args_cli.out_file if args_cli.out_file else (out_root / "iv_dr_fusion_func_mc.json")
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    pop_bench = compute_population_benchmarks()
    if args_cli.population_only:
        print(json.dumps({"study": "Study 3 (Cross-Axis Fusion)", "population_benchmarks": pop_bench}, indent=2))
        return

    t0 = time.time()
    n_reps = args_cli.reps
    scenarios = ["All correct", "Case A-mild", "Case A", "Case B", "Both wrong"]
    rows_out = []
    plot_curves = {}
    edi_pool_rates = {}

    for n in (2000, 8000):
        tasks = [(n, 2026114000 + n + r) for r in range(n_reps)]
        agg_keys = ("ISDM", "PT_ISDM", "AO", "SO_DR", "IV_DR", "IV_DR_BR", "SO_DR_BR", "SO_DR_UNPEN")
        agg = {sc: {k: [] for k in agg_keys} for sc in scenarios}
        with ProcessPoolExecutor(max_workers=max(1, args_cli.workers or os.cpu_count() or 2)) as ex:
            for out in ex.map(run_one_rep, tasks, chunksize=10):
                for sc in scenarios:
                    for m in agg_keys:
                        agg[sc][m].append(out[sc][m])

        for sc in scenarios:
            edi_pool_rates[f"n{n}_{sc}"] = round(
                float(np.mean([1.0 if r.get("pool_sel", False) else 0.0 for r in agg[sc]["PT_ISDM"]])), 4
            )
            for m_key, m_disp, suf in [
                ("ISDM", "ISDM", "st"),
                ("PT_ISDM", "PT-ISDM", "st"),
                ("PT_ISDM", "EDI", "st"),
                ("AO", "AO", "st"),
                ("SO_DR", "SO-DR", "st"),
                ("SO_DR", "SO-DR (plug-in)", "pl"),
                ("SO_DR_UNPEN", "SO-DR (unpen. unstacked)", "pl"),
                ("SO_DR_BR", "SO-DR (fallback)", "st"),
                ("IV_DR_BR", "IV-DR (fallback)", "st"),
            ]:
                recs = agg[sc][m_key]
                C = np.array([r["psi_q"] for r in recs])
                iab = float(np.sum(W_QUAD * np.abs(C.mean(axis=0) - PSI0_QUAD)))
                rimse = float(np.sqrt(np.sum(W_QUAD * np.mean((C - PSI0_QUAD[None, :]) ** 2, axis=0))))
                val_cnt = int(sum(1 for r in recs if r["valid_ci"]))
                nuis_fail = int(sum(1 for r in recs if not r["nuis_ok"]))
                s1_fail = int(sum(1 for r in recs if r.get("stage1_fit_fail", False)))
                pg_cnt = int(sum(1 for r in recs if r.get("prob_guard_hit", False)))
                bnd_cnt = int(sum(1 for r in recs if r["boundary_hit"]))
                pw_k = "pw_" + suf
                unif_k = "unif_" + suf
                pw = float(np.mean([r[pw_k] for r in recs]))
                unif = float(np.mean([r[unif_k] for r in recs]))
                rows_out.append(dict(n=n, scenario=sc, method=m_disp, iab=round(iab, 4), rimse=round(rimse, 4),
                                     valid_ci=f"{val_cnt}/{n_reps}", nuis_failures=nuis_fail, stage1_fit_failures=s1_fail, prob_guard_hits=pg_cnt, boundary_hits=bnd_cnt,
                                     pw_cov=round(pw, 3), unif_cov=round(unif, 3),
                                     mc_se_nominal95=round(float(np.sqrt(0.95 * 0.05 / max(n_reps, 1))), 4),
                                     **_ci_conditional_summary(recs, suf, pw_k, unif_k)))

            recs_iv = agg[sc]["IV_DR"]
            C_iv = np.array([r["psi_q"] for r in recs_iv])
            iab_iv = float(np.sum(W_QUAD * np.abs(C_iv.mean(axis=0) - PSI0_QUAD)))
            rimse_iv = float(np.sqrt(np.sum(W_QUAD * np.mean((C_iv - PSI0_QUAD[None, :]) ** 2, axis=0))))
            C_miv = np.array([r["m_iv_q"] for r in recs_iv])
            iab_miv = float(np.sum(W_QUAD * np.abs(C_miv.mean(axis=0) - PSI0_QUAD)))
            val_iv = int(sum(1 for r in recs_iv if r["valid_ci"]))
            nuis_fail_iv = int(sum(1 for r in recs_iv if not r["nuis_ok"]))
            s1_fail_iv = int(sum(1 for r in recs_iv if r.get("stage1_fit_fail", False)))
            pg_iv = int(sum(1 for r in recs_iv if r.get("prob_guard_hit", False)))
            bnd_iv = int(sum(1 for r in recs_iv if r["boundary_hit"]))
            rows_out.append(
                dict(n=n, scenario=sc, method="IV-DR (plug-in)", iab=round(iab_iv, 4), rimse=round(rimse_iv, 4),
                     valid_ci=f"{val_iv}/{n_reps}", nuis_failures=nuis_fail_iv, stage1_fit_failures=s1_fail_iv, prob_guard_hits=pg_iv, boundary_hits=bnd_iv,
                     pw_cov=round(float(np.mean([r["pw_pl"] for r in recs_iv])), 3),
                     unif_cov=round(float(np.mean([r["unif_pl"] for r in recs_iv])), 3),
                     working_m_iv_iab=round(iab_miv, 4),
                     **_ci_conditional_summary(recs_iv, "pl", "pw_pl", "unif_pl"))
            )
            rows_out.append(
                dict(n=n, scenario=sc, method="IV-DR (stacked)", iab=round(iab_iv, 4), rimse=round(rimse_iv, 4),
                     valid_ci=f"{val_iv}/{n_reps}", nuis_failures=nuis_fail_iv, stage1_fit_failures=s1_fail_iv, prob_guard_hits=pg_iv, boundary_hits=bnd_iv,
                     pw_cov=round(float(np.mean([r["pw_st"] for r in recs_iv])), 3),
                     unif_cov=round(float(np.mean([r["unif_st"] for r in recs_iv])), 3),
                     working_m_iv_iab=round(iab_miv, 4),
                     **_ci_conditional_summary(recs_iv, "st", "pw_st", "unif_st"))
            )

            if n == 8000 and sc in ("Case A-mild", "Case A", "Case B"):
                iv_pl = np.array([r["psi_pl"] for r in recs_iv])
                plot_curves[sc] = dict(
                    x=X_PLOT.round(4).tolist(),
                    psi0=PSI0_PLOT.round(4).tolist(),
                    mean_m_iv=np.mean([r["m_iv_pl"] for r in recs_iv], axis=0).round(4).tolist(),
                    mean_isdm=np.mean([r["psi_pl"] for r in agg[sc]["ISDM"]], axis=0).round(4).tolist(),
                    mean_pt_isdm=np.mean([r["psi_pl"] for r in agg[sc]["PT_ISDM"]], axis=0).round(4).tolist(),
                    mean_edi=np.mean([r["psi_pl"] for r in agg[sc]["PT_ISDM"]], axis=0).round(4).tolist(),
                    mean_ao=np.mean([r["psi_pl"] for r in agg[sc]["AO"]], axis=0).round(4).tolist(),
                    mean_sodr=np.mean([r["psi_pl"] for r in agg[sc]["SO_DR"]], axis=0).round(4).tolist(),
                    mean_ivdr=iv_pl.mean(axis=0).round(4).tolist(),
                    band_q025=np.quantile(iv_pl, 0.025, axis=0).round(4).tolist(),
                    band_q975=np.quantile(iv_pl, 0.975, axis=0).round(4).tolist(),
                )

    out_path.write_text(json.dumps(dict(
        provenance=dict(
            script=Path(__file__).name,
            script_sha256=script_sha,
            shipped_script_sha256=script_sha,
            utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            python=sys.version.split()[0],
            c_lam=C_LAM,
            M_bound=M_BOUND,
            quad_grid="256-node Gauss-Legendre on (-1.5, 1.5)",
            sup_grid="257-node endpoint-inclusive uniform grid on [-1.5, 1.5]",
        ),
        replications=n_reps, quad_grid_nodes=len(X_QUAD), sup_grid_nodes=len(X_SUP),
        elapsed_sec=round(time.time() - t0, 2),
        rows=rows_out, plot_curves=plot_curves,
        pt_isdm_pool_rates=edi_pool_rates,
        edi_pool_rates=edi_pool_rates,
        metadata=dict(population_benchmarks=pop_bench),
    ), indent=2), encoding="utf-8")
    print(f"FUSION FUNC DONE in {time.time()-t0:.1f}s -> {out_path}")
    for r in rows_out:
        print(" ", r)


if __name__ == "__main__":
    main()
