#!/usr/bin/env python3
"""Simulation Study 1: Bivariate conditional occupancy surface psi_0(x) = P(Z=1 | X=x)
estimation across endogenous selection (gamma_S in {0, 1, 2}) and endogenous effort
(gamma_E in {-0.8, 0.0, 0.8}), comparing Offset-Calibrated Orthogonal Logistic Sieve IV-DR
against NSDM, SO-E, SO-L, IPW-L, ISDM, PT-ISDM, AO, and infeasible latent-state Oracle.

Simulation design and methodological guarantees:
  1. Strongly convex vanishing-ridge L2 penalty lam_n = c_lam / n (c_lam = 0.5, matching manuscript)
     on ALL sieve coordinates (including intercept) over [-M_bound, M_bound]^K.
  2. Strict training-fold isolation: working IV optimization in each fold is initialized
     strictly from a fold-internal SO-L warm start on tr & (~a), with zero full-sample leakage.
  3. Complete failure propagation across all nuisance fits (`nuis_ok`), main optimizer (`opt_ok`),
     interior check (`interior_ok`), and covariance invertibility (`cov_ok`) into `ci_valid`,
     reporting both unconditional operational coverage and conditional coverage among valid CIs.
  4. Separate 21x21 Gauss-Legendre quadrature nodes for L_2(P_X) integration (IAB, RIMSE,
     integrated Pointwise CP) and 21x21 endpoint-inclusive uniform grid [-1, 1]^2 for the
     simultaneous confidence band supremum (Uniform CP), plus full SHA256 run provenance.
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
import itertools
import json
from pathlib import Path
import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit
from scipy.stats import chi2

C_LAM = 0.5
M_BOUND = 12.0
BETA = np.array([-0.4, 0.9, -0.6, 0.5])
ALPHA = np.array([-0.6, 0.35, -0.25, 1.0, 0.5])
ETA = np.array([0.1, 0.2, -0.15, 0.3, 0.7, 0.35])
DET = np.array([-0.5, 0.25, 0.9])
SIGMA = 0.6
RHO_0 = 0.20
THETA_A1 = np.array([0.85, 0.35, -0.20])
THETA_A2 = np.array([0.90, -0.25, 0.30])

# 21x21 Gauss-Legendre quadrature grid on (-1, 1)^2 for exact L_2(P_X) integrals
qnodes, qw = np.polynomial.legendre.leggauss(21)
QX = np.array(list(itertools.product(qnodes, qnodes)))
QWEIGHT = np.outer(qw, qw).ravel() / 4.0

# 21x21 endpoint-inclusive uniform grid on [-1, 1]^2 for simultaneous band supremum
snodes = np.linspace(-1.0, 1.0, 21)
SX = np.array(list(itertools.product(snodes, snodes)))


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


def bx(x: np.ndarray) -> np.ndarray:
    return np.column_stack((np.ones(len(x)), x[:, 0], x[:, 1], x[:, 0] * x[:, 1]))


def sieve2d(x: np.ndarray) -> np.ndarray:
    """Degree-2 bivariate Legendre sieve basis (K=6) on [-1, 1]^2."""
    x1, x2 = x[:, 0], x[:, 1]
    return np.column_stack((
        np.ones(len(x)),
        x1,
        x2,
        x1 * x2,
        0.5 * (3.0 * x1 ** 2 - 1.0),
        0.5 * (3.0 * x2 ** 2 - 1.0),
    ))


def bx_lin(x: np.ndarray) -> np.ndarray:
    return np.column_stack((np.ones(len(x)), x[:, 0], x[:, 1]))


def shrinking_bounds(m_tr: int, k_visits: int = 2) -> tuple[float, float]:
    """Shrinking probability bounds (a_{p,m}, a_{rho,m}) in Supplementary eq. (eq:shrinking-overlap)."""
    m_eff = max(int(m_tr), 2)
    a_p = min(0.01 * float(np.log(m_eff)) / (m_eff ** (1.0 / (2.0 * k_visits))), 0.25)
    a_rho = min(0.01 * float(np.log(m_eff)) / float(np.sqrt(m_eff)), 0.25)
    return float(a_p), float(a_rho)


def aq(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.column_stack((np.ones(len(x)), x[:, 0], x[:, 1], w, x[:, 0] * w))


def eq(x: np.ndarray, w: np.ndarray, u: np.ndarray) -> np.ndarray:
    n, r = u.shape
    return np.stack([
        np.ones((n, r)),
        np.broadcast_to(x[:, 0, None], (n, r)),
        np.broadcast_to(x[:, 1, None], (n, r)),
        np.broadcast_to(w[:, None], (n, r)),
        u,
        x[:, 0, None] * u,
    ], axis=2)


B_QUAD = bx(QX)
PHI_QUAD = sieve2d(QX)
LOGIT_PSI0_QUAD = B_QUAD @ BETA
PSI0_QUAD = expit(LOGIT_PSI0_QUAD)

B_SUP = bx(SX)
PHI_SUP = sieve2d(SX)
LOGIT_PSI0_SUP = B_SUP @ BETA


def generate_dataset(n: int, gs: float, ge: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, (n, 2))
    w = rng.uniform(-1.0, 1.0, n)
    z = rng.binomial(1, expit(bx(x) @ BETA))

    a = rng.random(n) < RHO_0
    if a.sum() < 40:
        a[rng.choice(n, 40, replace=False)] = True

    rmax = 3
    r = rng.choice([1, 2, 3], size=n)
    mask = np.arange(rmax)[None, :] < r[:, None]
    u = rng.uniform(-1.0, 1.0, (n, rmax))

    ps = expit(aq(x, w) @ ALPHA + gs * z)
    s = (rng.random(n) < ps) & (~a)

    err = rng.normal(0.0, SIGMA, size=(n, rmax))
    log_e = np.einsum("nrk,k->nr", eq(x, w, u), ETA) + ge * z[:, None] + err
    p_opp = expit(DET[0] + DET[1] * x[:, 0, None] + DET[2] * log_e)
    y_opp = ((rng.random((n, rmax)) < p_opp) & (z[:, None] == 1) & mask & s[:, None]).astype(float)

    Xa = bx_lin(x)
    y1a = ((rng.random(n) < expit(Xa @ THETA_A1)) & (z == 1) & a).astype(float)
    y2a = ((rng.random(n) < expit(Xa @ THETA_A2)) & (z == 1) & a).astype(float)

    return dict(x=x, w=w, u=u, log_e=log_e, y_opp=y_opp, mask=mask & s[:, None], s=s, a=a, y1a=y1a, y2a=y2a, z=z)


def fit_logistic_newton(X: np.ndarray, y: np.ndarray, M_th: float = 8.0, ridge: float = 1e-6) -> tuple[np.ndarray, np.ndarray, bool, bool]:
    n, k = X.shape
    if n < k + 2:
        return np.zeros(k), np.eye(k), False, False
    lam = ridge / max(n, 1)
    th = np.zeros(k)
    grad = np.zeros(k)
    for _ in range(45):
        eta = X @ th
        p = expit(eta)
        grad = -(X.T @ (y - p)) / n + lam * th
        if float(np.max(np.abs(grad))) < 1e-10:
            break
        H = (X.T * (p * (1.0 - p))) @ X / n + lam * np.eye(k)
        step = np.linalg.solve(H, grad)
        cur = float(np.mean(np.logaddexp(0.0, eta) - y * eta) + 0.5 * lam * np.sum(th ** 2))
        al = 1.0
        accepted = False
        while al >= 1e-6:
            cand = np.clip(th - al * step, -M_th, M_th)
            ec = X @ cand
            if float(np.mean(np.logaddexp(0.0, ec) - y * ec) + 0.5 * lam * np.sum(cand ** 2)) <= cur - 1e-4 * float(grad @ (th - cand)):
                th = cand
                accepted = True
                break
            al *= 0.5
        if not accepted:
            break
        if np.max(np.abs(th)) >= M_th - 1e-7:
            p = expit(X @ th)
            grad = -(X.T @ (y - p)) / n + lam * th
            pg = np.where((th <= -M_th + 1e-7) & (grad > 0), 0.0,
                 np.where((th >= M_th - 1e-7) & (grad < 0), 0.0, grad))
            if float(np.max(np.abs(pg))) < 1e-8:
                break
    p = expit(X @ th)
    grad = -(X.T @ (y - p)) / n + lam * th
    H = (X.T * (p * (1.0 - p))) @ X / n + lam * np.eye(k)
    interior_ok = bool(np.max(np.abs(th)) < M_th - 1e-4)
    proj_th = np.where((th <= -M_th + 1e-7) & (grad > 0), 0.0, np.where((th >= M_th - 1e-7) & (grad < 0), 0.0, grad))
    return th, np.linalg.inv(H), bool(float(np.max(np.abs(proj_th))) < 1e-7), interior_ok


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
    interior_ok = bool(opt_ok and (not boundary_hit) and (float(np.max(np.abs(pen_g))) < 1e-7))
    return delta, dict(
        opt_ok=opt_ok,
        interior_ok=interior_ok,
        boundary_hit=boundary_hit,
        pen_grad_inf=float(np.max(np.abs(pen_g))),
        unpen_grad_inf=float(np.max(np.abs(unpen_g))),
        lam=lam,
    )


def parametric_curve_cov(theta_b: np.ndarray, V_b: np.ndarray, rng_b: np.random.Generator, nuis_ok: bool, opt_ok: bool, interior_ok: bool, cov_ok: bool) -> dict:
    bq_mat = PHI_QUAD if len(theta_b) == PHI_QUAD.shape[1] else B_QUAD
    bs_mat = PHI_SUP if len(theta_b) == PHI_SUP.shape[1] else B_SUP
    eta_q = bq_mat @ theta_b
    psi_q = expit(eta_q)
    eta_s = bs_mat @ theta_b
    ci_valid = bool(nuis_ok and opt_ok and interior_ok and cov_ok and np.all(np.isfinite(V_b)))
    if not ci_valid:
        return dict(
            psi_g=psi_q, nuis_ok=nuis_ok, opt_ok=opt_ok, interior_ok=interior_ok, cov_ok=cov_ok, ci_valid=False,
            pw_cov_cond=np.nan, unif_cov_cond=np.nan, pw_cov_uncond=0.0, unif_cov_uncond=0.0,
            pw_width=np.nan,
            unif_width=np.nan,
            width_mesh="uniform sup grid",
        )
    se_q = np.sqrt(np.maximum(np.sum((bq_mat @ V_b) * bq_mat, axis=1), 1e-14))
    se_s = np.sqrt(np.maximum(np.sum((bs_mat @ V_b) * bs_mat, axis=1), 1e-14))
    pw = float(np.sum(QWEIGHT * (np.abs(eta_q - LOGIT_PSI0_QUAD) <= 1.96 * se_q)))
    try:
        L = np.linalg.cholesky(V_b + 1e-12 * np.eye(len(theta_b)))
        draws_s = bs_mat @ (L @ rng_b.standard_normal((len(theta_b), 250)))
        c_u = float(np.quantile(np.max(np.abs(draws_s) / se_s[:, None], axis=0), 0.95))
        unif = float(np.all(np.abs(eta_s - LOGIT_PSI0_SUP) <= c_u * se_s))
    except np.linalg.LinAlgError:
        return dict(
            psi_g=psi_q, nuis_ok=nuis_ok, opt_ok=opt_ok, interior_ok=interior_ok, cov_ok=False, ci_valid=False,
            pw_cov_cond=np.nan, unif_cov_cond=np.nan, pw_cov_uncond=0.0, unif_cov_uncond=0.0,
            pw_width=np.nan,
            unif_width=np.nan,
            width_mesh="uniform sup grid",
        )
    return dict(
        psi_g=psi_q, nuis_ok=nuis_ok, opt_ok=opt_ok, interior_ok=interior_ok, cov_ok=cov_ok, ci_valid=True,
        pw_cov_cond=pw, unif_cov_cond=unif, pw_cov_uncond=pw, unif_cov_uncond=unif,
        pw_width=float(np.mean(expit(eta_s + 1.96 * se_s) - expit(eta_s - 1.96 * se_s))),
        unif_width=float(np.mean(expit(eta_s + c_u * se_s) - expit(eta_s - c_u * se_s))),
        width_mesh="uniform sup grid",
    )


def sandwich_V_beta(theta: np.ndarray, score_fn, k_beta: int = 4, idx_offset: int = 0) -> tuple[np.ndarray, bool]:
    sc = score_fn(theta)
    n = len(sc)
    p = len(theta)
    base = sc.mean(axis=0)
    cols = []
    for j in range(p):
        h = 1e-5 * (1.0 + abs(theta[j]))
        tp = theta.copy(); tp[j] += h
        tm = theta.copy(); tm[j] -= h
        cols.append((score_fn(tp).mean(axis=0) - score_fn(tm).mean(axis=0)) / (2.0 * h))
    J = np.column_stack(cols)
    cond = float(np.linalg.cond(J))
    if not np.isfinite(cond) or cond > 1e10:
        return np.full((k_beta, k_beta), np.nan), False
    J_inv = np.linalg.inv(J)
    sc_c = sc - base
    Omega = (sc_c.T @ sc_c) / n
    V_full = (J_inv @ Omega @ J_inv.T) / n
    sl = slice(idx_offset, idx_offset + k_beta)
    return V_full[sl, sl], True


def fit_so_subset(x_sub: np.ndarray, mask_sub: np.ndarray, y_sub: np.ndarray, t_sub: np.ndarray, raw: bool, weights=None, use_sieve6: bool = True):
    """Fit SO-E or SO-L strictly on the supplied subset (K=6 sieve2d by default)."""
    Bs = sieve2d(x_sub) if use_sieve6 else bx(x_sub)
    k_occ = Bs.shape[1]
    Ds = (y_sub.sum(axis=1) > 0).astype(float)
    eff_cov = np.exp(t_sub) if raw else t_sub
    Dmat = np.stack((np.ones_like(t_sub), np.broadcast_to(x_sub[:, 0, None], t_sub.shape), eff_cov), axis=2)
    ww = np.ones(len(Bs)) if weights is None else weights

    def sc_ll(th):
        h = Bs @ th[:k_occ]
        pp = expit(h)
        ld = np.einsum("nrk,k->nr", Dmat, th[k_occ:])
        p = expit(ld)
        ly = ((y_sub * log_expit(ld) + (1.0 - y_sub) * log_expit(-ld)) * mask_sub).sum(axis=1)
        l1 = log_expit(h) + ly
        l0 = np.where(Ds > 0, -np.inf, log_expit(-h))
        ll = np.logaddexp(l1, l0)
        post = np.exp(l1 - ll)
        sc = np.column_stack(((post - pp)[:, None] * Bs, post[:, None] * np.einsum("nr,nrk->nk", (y_sub - p) * mask_sub, Dmat)))
        return ll * ww, sc * ww[:, None]

    init = np.r_[np.zeros(k_occ), -0.5, 0.0, 0.5 if raw else 0.8]
    bnds = [(-10.0, 10.0)] * k_occ + [(-10.0, 10.0), (-5.0, 5.0), (0.001, 4.0)]
    rr = minimize(lambda t: (-float(sc_ll(t)[0].mean()), -sc_ll(t)[1].mean(axis=0)),
                  init, jac=True, method="L-BFGS-B", bounds=bnds, options=dict(maxiter=300))
    at_b = any(abs(v - lo) < 1e-4 or abs(v - hi) < 1e-4 for v, (lo, hi) in zip(rr.x, bnds))
    return rr, sc_ll, bool(rr.success), (not at_b)




def fit_isdm_study1(d: dict) -> tuple[np.ndarray, np.ndarray, bool, bool, bool]:
    """Joint-likelihood integrated occupancy (Doser et al., 2022) on Study 1."""
    x = d["x"]
    n = len(x)
    Phi = sieve2d(x)
    K = Phi.shape[1]
    Xa = bx_lin(x)
    a_mask, s_mask = d["a"], d["s"]
    Phi_a, Xa_a = Phi[a_mask], Xa[a_mask]
    y1a, y2a = d["y1a"][a_mask], d["y2a"][a_mask]
    Da = ((y1a + y2a) > 0).astype(float)
    Phi_s, Xs, ms, ys, ts = Phi[s_mask], x[s_mask], d["mask"][s_mask], d["y_opp"][s_mask], d["log_e"][s_mask]
    Ds = (ys.sum(axis=1) > 0).astype(float)
    Dmat = np.stack((np.ones_like(ts), np.broadcast_to(Xs[:, 0, None], ts.shape), ts), axis=2)
    Dmat_ms = Dmat * ms[:, :, None]
    lam, lam_det = C_LAM / max(n, 1), 1e-6 / max(n, 1)
    iD, iA1, iA2, iO = slice(0, K), slice(K, K + 3), slice(K + 3, K + 6), slice(K + 6, K + 9)
    p_tot, inv_n = K + 9, 1.0 / n

    def nll_grad(th):
        delta, t1, t2, to = th[iD], th[iA1], th[iA2], th[iO]
        ha = Phi_a @ delta; psia = expit(ha)
        la1, la2 = Xa_a @ t1, Xa_a @ t2
        pa1, pa2 = expit(la1), expit(la2)
        lya = y1a * log_expit(la1) + (1.0 - y1a) * log_expit(-la1) + y2a * log_expit(la2) + (1.0 - y2a) * log_expit(-la2)
        l1a = log_expit(ha) + lya
        lla = np.logaddexp(l1a, np.where(Da > 0, -np.inf, log_expit(-ha)))
        posta = np.exp(l1a - lla)
        hs = Phi_s @ delta; psis = expit(hs)
        ld = np.einsum("nrk,k->nr", Dmat, to); po = expit(ld)
        lyo = ((ys * log_expit(ld) + (1.0 - ys) * log_expit(-ld)) * ms).sum(axis=1)
        l1s = log_expit(hs) + lyo
        lls = np.logaddexp(l1s, np.where(Ds > 0, -np.inf, log_expit(-hs)))
        posts = np.exp(l1s - lls)
        g_d = (Phi_a.T @ (posta - psia) + Phi_s.T @ (posts - psis)) * inv_n
        g_a1 = (Xa_a.T @ (posta * (y1a - pa1))) * inv_n
        g_a2 = (Xa_a.T @ (posta * (y2a - pa2))) * inv_n
        g_o = np.einsum("nr,nrk->k", posts[:, None] * (ys - po), Dmat_ms) * inv_n
        pen = 0.5 * lam * float(np.dot(delta, delta)) + 0.5 * lam_det * float(np.dot(th[K:], th[K:]))
        nll = -float(lla.sum() + lls.sum()) * inv_n + pen
        grad = np.empty(p_tot)
        grad[iD] = -g_d + lam * delta
        grad[iA1] = -g_a1 + lam_det * t1
        grad[iA2] = -g_a2 + lam_det * t2
        grad[iO] = -g_o + lam_det * to
        return nll, grad

    init = np.zeros(p_tot)
    init[K:] = [0.8, 0.0, 0.0, 0.8, 0.0, 0.0, -0.5, 0.0, 0.8]
    bnds = [(-12.0, 12.0)] * K + [(-8.0, 8.0)] * 6 + [(-10.0, 10.0), (-5.0, 5.0), (0.001, 4.0)]
    res = minimize(nll_grad, init, jac=True, method="L-BFGS-B", bounds=bnds, options=dict(maxiter=300, ftol=1e-12, gtol=1e-8))
    th_hat = res.x
    _, grad_hat = nll_grad(th_hat)
    lo_b, hi_b = np.array([b[0] for b in bnds]), np.array([b[1] for b in bnds])
    proj_g = np.where((th_hat <= lo_b + 1e-6) & (grad_hat > 0), 0.0, np.where((th_hat >= hi_b - 1e-6) & (grad_hat < 0), 0.0, grad_hat))
    opt_ok = bool(res.success or float(np.max(np.abs(proj_g))) < 1e-6)
    at_b = any(abs(v - lo) < 1e-4 or abs(v - hi) < 1e-4 for v, (lo, hi) in zip(th_hat, bnds))
    interior_ok = bool(opt_ok and (not at_b))

    delta, t1, t2, to = th_hat[iD], th_hat[iA1], th_hat[iA2], th_hat[iO]
    ha = Phi_a @ delta; psia = expit(ha); la1, la2 = Xa_a @ t1, Xa_a @ t2; pa1, pa2 = expit(la1), expit(la2)
    lya = y1a * log_expit(la1) + (1.0 - y1a) * log_expit(-la1) + y2a * log_expit(la2) + (1.0 - y2a) * log_expit(-la2)
    l1a = log_expit(ha) + lya; lla = np.logaddexp(l1a, np.where(Da > 0, -np.inf, log_expit(-ha))); posta = np.exp(l1a - lla)
    hs = Phi_s @ delta; psis = expit(hs); ld = np.einsum("nrk,k->nr", Dmat, to); po = expit(ld)
    lyo = ((ys * log_expit(ld) + (1.0 - ys) * log_expit(-ld)) * ms).sum(axis=1)
    l1s = log_expit(hs) + lyo; lls = np.logaddexp(l1s, np.where(Ds > 0, -np.inf, log_expit(-hs))); posts = np.exp(l1s - lls)
    sc_hat = np.zeros((n, p_tot))
    sc_hat[a_mask, iD] = (posta - psia)[:, None] * Phi_a
    sc_hat[a_mask, iA1] = (posta * (y1a - pa1))[:, None] * Xa_a
    sc_hat[a_mask, iA2] = (posta * (y2a - pa2))[:, None] * Xa_a
    sc_hat[s_mask, iD] = (posts - psis)[:, None] * Phi_s
    sc_hat[s_mask, iO] = posts[:, None] * np.einsum("nr,nrk->nk", ys - po, Dmat_ms)
    cols = []
    for j in range(p_tot):
        h = 1e-5 * (1.0 + abs(th_hat[j]))
        tp = th_hat.copy(); tp[j] += h
        tm = th_hat.copy(); tm[j] -= h
        cols.append((nll_grad(tp)[1] - nll_grad(tm)[1]) / (2.0 * h))
    H = 0.5 * (np.column_stack(cols) + np.column_stack(cols).T)
    cond_H = float(np.linalg.cond(H))
    cov_ok = bool(np.isfinite(cond_H) and cond_H <= 1e10)
    IF_delta = ((sc_hat - sc_hat.mean(axis=0)) @ np.linalg.inv(H).T)[:, iD] if cov_ok else np.full((n, K), np.nan)
    return delta, IF_delta, opt_ok, interior_ok, cov_ok


def fit_all_curves(d: dict, seed: int, c_lam: float = C_LAM) -> dict:
    rng_b = np.random.default_rng(seed + 999999)
    x = d["x"]
    n = len(x)
    opp_idx = ~d["a"]
    sel_idx = d["s"]
    out = {}

    # 1. NSDM (6-term degree-2 Legendre basis matching sieve estimators)
    Xs = x[sel_idx]
    Bs = sieve2d(Xs)
    k_occ_comp = Bs.shape[1]
    Ds = (d["y_opp"][sel_idx].sum(axis=1) > 0).astype(float)
    th_nsdm, _, opt_nsdm, int_nsdm = fit_logistic_newton(Bs, Ds)
    V_nsdm, cov_nsdm = sandwich_V_beta(th_nsdm, lambda t: (Ds - expit(Bs @ t))[:, None] * Bs, k_occ_comp, 0)
    out["NSDM"] = parametric_curve_cov(th_nsdm, V_nsdm, rng_b, True, opt_nsdm, int_nsdm, cov_nsdm)

    # 2. SO-E & 3. SO-L (6-term degree-2 Legendre basis)
    mask_s = d["mask"][sel_idx]
    ys = d["y_opp"][sel_idx]
    ts = d["log_e"][sel_idx]
    for raw, lbl in [(True, "SO-E"), (False, "SO-L")]:
        rr, sc_ll, opt_o, int_o = fit_so_subset(Xs, mask_s, ys, ts, raw=raw, use_sieve6=True)
        Vb, cov_o = sandwich_V_beta(rr.x, lambda t, f=sc_ll: f(t)[1], k_occ_comp, 0)
        out[lbl] = parametric_curve_cov(rr.x[:k_occ_comp], Vb, rng_b, True, opt_o, int_o, cov_o)

    # 4. IPW-L (6-term basis & shrinking propensity bounds)
    Xo, Wo = x[opp_idx], d["w"][opp_idx]
    Qo = aq(Xo, Wo)
    _, a_rho_opp = shrinking_bounds(len(Qo), k_visits=2)
    so_bin = d["s"][opp_idx].astype(float)
    th_prop, _, opt_pr, int_pr = fit_logistic_newton(Qo, so_bin)
    pp_hat_all = expit(Qo @ th_prop)
    in_prop_opp = bool(np.all((pp_hat_all > a_rho_opp) & (pp_hat_all < 1.0 - a_rho_opp)))
    nuis_ipw = bool(opt_pr and int_pr and in_prop_opp)
    sel_in_opp = d["s"][opp_idx]
    prop_sel = np.clip(pp_hat_all[sel_in_opp], a_rho_opp, 1.0 - a_rho_opp)
    ww_ipw = 1.0 / ((1.0 - RHO_0) * prop_sel)
    rr_ipw, _, opt_ipw, int_ipw = fit_so_subset(Xs, mask_s, ys, ts, raw=False, weights=ww_ipw, use_sieve6=True)
    ka = Qo.shape[1]
    th_st = np.r_[th_prop, rr_ipw.x]

    def ipw_sc(v):
        pp_raw = expit(Qo @ v[:ka])
        pp = np.clip(pp_raw, a_rho_opp, 1.0 - a_rho_opp)
        sc0 = (so_bin - pp_raw)[:, None] * Qo
        w_cur = 1.0 / ((1.0 - RHO_0) * pp[sel_in_opp])
        Dmat = np.stack((np.ones_like(ts), np.broadcast_to(Xs[:, 0, None], ts.shape), ts), axis=2)
        vt = v[ka:]
        h = Bs @ vt[:k_occ_comp]
        ld = np.einsum("nrk,k->nr", Dmat, vt[k_occ_comp:])
        ly = ((ys * log_expit(ld) + (1.0 - ys) * log_expit(-ld)) * mask_s).sum(axis=1)
        l1 = log_expit(h) + ly
        l0 = np.where(Ds > 0, -np.inf, log_expit(-h))
        ll = np.logaddexp(l1, l0)
        post = np.exp(l1 - ll)
        sc_sub = np.column_stack(((post - expit(h))[:, None] * Bs, post[:, None] * np.einsum("nr,nrk->nk", (ys - expit(ld)) * mask_s, Dmat))) * w_cur[:, None]
        sc1 = np.zeros((len(Qo), len(vt)))
        sc1[sel_in_opp] = sc_sub
        return np.column_stack((sc0, sc1))

    Vb_ipw, cov_ipw = sandwich_V_beta(th_st, ipw_sc, k_occ_comp, ka)
    out["IPW-L"] = parametric_curve_cov(rr_ipw.x[:k_occ_comp], Vb_ipw, rng_b, nuis_ipw, opt_ipw, int_ipw, cov_ipw)

    # 4b. IPW (raw duration specification E_ir = exp(log_e), isolated RNG stream so rng_b is unchanged)
    rng_ipw_raw = np.random.default_rng(seed + 777777)
    rr_ipw_raw, _, opt_ipw_r, int_ipw_r = fit_so_subset(Xs, mask_s, ys, ts, raw=True, weights=ww_ipw, use_sieve6=True)
    th_st_r = np.r_[th_prop, rr_ipw_raw.x]

    def ipw_sc_raw(v):
        pp_raw = expit(Qo @ v[:ka])
        pp = np.clip(pp_raw, a_rho_opp, 1.0 - a_rho_opp)
        sc0 = (so_bin - pp_raw)[:, None] * Qo
        w_cur = 1.0 / ((1.0 - RHO_0) * pp[sel_in_opp])
        Dmat_r = np.stack((np.ones_like(ts), np.broadcast_to(Xs[:, 0, None], ts.shape), np.exp(ts)), axis=2)
        vt = v[ka:]
        h = Bs @ vt[:k_occ_comp]
        ld = np.einsum("nrk,k->nr", Dmat_r, vt[k_occ_comp:])
        ly = ((ys * log_expit(ld) + (1.0 - ys) * log_expit(-ld)) * mask_s).sum(axis=1)
        l1 = log_expit(h) + ly
        l0 = np.where(Ds > 0, -np.inf, log_expit(-h))
        ll = np.logaddexp(l1, l0)
        post = np.exp(l1 - ll)
        sc_sub = np.column_stack(((post - expit(h))[:, None] * Bs, post[:, None] * np.einsum("nr,nrk->nk", (ys - expit(ld)) * mask_s, Dmat_r))) * w_cur[:, None]
        sc1 = np.zeros((len(Qo), len(vt)))
        sc1[sel_in_opp] = sc_sub
        return np.column_stack((sc0, sc1))

    Vb_ipw_r, cov_ipw_r = sandwich_V_beta(th_st_r, ipw_sc_raw, k_occ_comp, ka)
    out["IPW"] = parametric_curve_cov(rr_ipw_raw.x[:k_occ_comp], Vb_ipw_r, rng_ipw_raw, nuis_ipw, opt_ipw_r, int_ipw_r, cov_ipw_r)

    # 5 & 6. Two-fold cross-fitted Sieve AO and Offset-Tilted Sieve IV-DR
    fold = np.arange(n) % 2
    B_all = bx(x)
    Phi_all = sieve2d(x)
    Q_all = aq(x, d["w"])
    E_all = eq(x, d["w"], d["u"])
    Xa_all = bx_lin(x)
    K = Phi_all.shape[1]

    m_iv_oof = np.zeros(n)
    H_oof = np.zeros(n)
    betas_iv = []
    extra_det_infl = np.zeros((n, K))
    extra_iv_infl = np.zeros((n, K))
    iv_query_infl = np.zeros_like(B_all)
    anc_nuis_ok = True
    iv_nuis_ok = True

    def fit_iv_working(tr_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        idx = tr_mask & (~d["a"])
        sel_tr = idx & d["s"]
        # Strictly fold-internal SO-L warm start on tr_mask & (~a) & s (zero full-sample leakage!)
        if sel_tr.sum() >= 10:
            rr_ws, _, _, _ = fit_so_subset(x[sel_tr], d["mask"][sel_tr], d["y_opp"][sel_tr], d["log_e"][sel_tr], raw=False, use_sieve6=False)
            warm_tr = rr_ws.x
        else:
            warm_tr = np.array([0.0, 0.0, 0.0, 0.0, -0.5, 0.0, 0.8])

        Bf, Qf, Ef = B_all[idx], Q_all[idx], E_all[idx]
        sf = d["s"][idx].astype(float)
        mf, yf, tf = d["mask"][idx], d["y_opp"][idx], d["log_e"][idx]
        Df = np.stack((np.ones_like(tf), np.broadcast_to(x[idx, 0, None], tf.shape), tf), axis=2)
        Hf = yf.sum(axis=1) > 0
        iB, iA, igs = slice(0, 4), slice(4, 9), 9
        iE, ige, isig, iD = slice(10, 16), 16, 17, slice(18, 21)

        def nll_grad(theta, return_scores=False):
            h = Bf @ theta[iB]
            psi = expit(h)
            al = Qf @ theta[iA]
            pi0, pi1 = expit(al), expit(al + theta[igs])
            sel0 = sf * log_expit(al) + (1.0 - sf) * log_expit(-al)
            sel1 = sf * log_expit(al + theta[igs]) + (1.0 - sf) * log_expit(-al - theta[igs])
            mu = np.einsum("nrk,k->nr", Ef, theta[iE])
            sig2 = np.exp(2.0 * theta[isig])
            eps0 = tf - mu
            eps1 = eps0 - theta[ige]
            c = theta[isig] + 0.5 * np.log(2.0 * np.pi)
            ef0 = ((-c - 0.5 * eps0 ** 2 / sig2) * mf).sum(axis=1)
            ef1 = ((-c - 0.5 * eps1 ** 2 / sig2) * mf).sum(axis=1)
            ld = np.einsum("nrk,k->nr", Df, theta[iD])
            p = expit(ld)
            ly = ((yf * log_expit(ld) + (1.0 - yf) * log_expit(-ld)) * mf).sum(axis=1)
            l1 = log_expit(h) + sel1 + ef1 + ly
            l0 = np.where(Hf, -np.inf, log_expit(-h) + sel0 + ef0)
            ll = np.logaddexp(l1, l0)
            post = np.exp(l1 - ll)
            sc = np.zeros((len(Bf), 21))
            sc[:, iB] = (post - psi)[:, None] * Bf
            sc[:, iA] = (post * (sf - pi1) + (1.0 - post) * (sf - pi0))[:, None] * Qf
            sc[:, igs] = post * (sf - pi1)
            er = (post[:, None] * eps1 + (1.0 - post[:, None]) * eps0) * mf / sig2
            sc[:, iE] = np.einsum("nr,nrk->nk", er, Ef)
            sc[:, ige] = post * (eps1 * mf).sum(axis=1) / sig2
            sc[:, isig] = ((post[:, None] * eps1 ** 2 + (1.0 - post[:, None]) * eps0 ** 2) * mf).sum(axis=1) / sig2 - mf.sum(axis=1)
            sc[:, iD] = post[:, None] * np.einsum("nr,nrk->nk", (yf - p) * mf, Df)
            if return_scores:
                return sc
            lam_iv = 1e-4 / max(float(len(Bf)), 1.0)
            return -float(ll.mean()) + 0.5 * lam_iv * float(np.sum(theta ** 2)), -sc.mean(axis=0) + lam_iv * theta

        init = np.zeros(21)
        init[iB] = warm_tr[:4]
        init[iA], _, _, _ = fit_logistic_newton(Qf, sf)
        if mf.any():
            init[iE] = np.linalg.lstsq(Ef[mf], tf[mf], rcond=None)[0]
            init[isig] = np.log(max(0.15, float(np.std(tf[mf] - Ef[mf] @ init[iE]))))
        init[iD] = warm_tr[4:]
        bnds = [(-10.0, 10.0)] * 21
        bnds[igs], bnds[ige], bnds[isig] = (-6.0, 6.0), (-4.5, 4.5), (-3.0, 2.0)
        bnds[19], bnds[20] = (-5.0, 5.0), (0.001, 4.0)
        res_iv = minimize(nll_grad, init, jac=True, method="L-BFGS-B", bounds=bnds, options=dict(maxiter=300))
        at_b_iv = any(abs(v - lo) < 1e-4 or abs(v - hi) < 1e-4 for v, (lo, hi) in zip(res_iv.x, bnds))
        b_iv_ok = bool(res_iv.success and (not at_b_iv))
        theta = res_iv.x
        site_if = np.zeros((n, B_all.shape[1]))
        if b_iv_ok:
            jac = np.empty((len(theta), len(theta)))
            for col in range(len(theta)):
                step = 1e-5 * (1 + abs(theta[col]))
                plus, minus = theta.copy(), theta.copy()
                plus[col] += step
                minus[col] -= step
                jac[:, col] = (nll_grad(plus)[1] - nll_grad(minus)[1]) / (2 * step)
            hess = (jac + jac.T) / 2
            cond = np.linalg.cond(hess)
            if not np.isfinite(cond) or cond > 1e10 or np.linalg.eigvalsh(hess)[0] <= 0:
                b_iv_ok = False
            else:
                score = nll_grad(theta, return_scores=True)
                score -= score.mean(axis=0)
                site_if[idx] = np.linalg.solve(hess, score.T).T[:, iB] * (n / len(Bf))
        return theta[iB], site_if, b_iv_ok

    a_flt = d["a"].astype(float)
    for j in (0, 1):
        tr, va = fold != j, fold == j
        b_iv, beta_if, ok_iv_f = fit_iv_working(tr)
        iv_nuis_ok = iv_nuis_ok and ok_iv_f
        betas_iv.append(b_iv)
        raw = expit(B_all[va] @ b_iv)
        in_m_iv = (raw > 1e-4) & (raw < 1 - 1e-4)
        iv_nuis_ok = bool(iv_nuis_ok and in_m_iv.all())
        m_iv_oof[va] = np.clip(raw, 1e-4, 1 - 1e-4)
        dm = raw * (1 - raw) * in_m_iv
        loading = (Phi_all[va].T * ((1 - a_flt[va] / RHO_0) * dm)) @ B_all[va] / n
        extra_iv_infl += beta_if @ loading.T
        iv_query_infl += 0.5 * beta_if

        anc1 = tr & d["a"] & (d["y2a"] > 0.5)
        anc2 = tr & d["a"] & (d["y1a"] > 0.5)
        if anc1.sum() >= 6:
            th1, invH1, opt1, int1 = fit_logistic_newton(Xa_all[anc1], d["y1a"][anc1])
            anc_nuis_ok = anc_nuis_ok and opt1 and int1
        else:
            th1, invH1 = np.zeros(3), np.eye(3)
            anc_nuis_ok = False
        if anc2.sum() >= 6:
            th2, invH2, opt2, int2 = fit_logistic_newton(Xa_all[anc2], d["y2a"][anc2])
            anc_nuis_ok = anc_nuis_ok and opt2 and int2
        else:
            th2, invH2 = np.zeros(3), np.eye(3)
            anc_nuis_ok = False

        m_ref_tr = int((tr & d["a"]).sum())
        a_p, _ = shrinking_bounds(m_ref_tr, k_visits=2)
        p1_raw = expit(Xa_all[va] @ th1)
        p2_raw = expit(Xa_all[va] @ th2)
        in1 = (p1_raw > a_p) & (p1_raw < 1.0 - a_p)
        in2 = (p2_raw > a_p) & (p2_raw < 1.0 - a_p)
        anc_nuis_ok = bool(anc_nuis_ok and in1.all() and in2.all())
        p1_va = np.clip(p1_raw, a_p, 1.0 - a_p)
        p2_va = np.clip(p2_raw, a_p, 1.0 - a_p)
        y1v, y2v = d["y1a"][va], d["y2a"][va]
        H_oof[va] = y1v / p1_va + y2v / p2_va - (y1v * y2v) / (p1_va * p2_va)

        dp1 = p1_raw * (1.0 - p1_raw) * in1
        dp2 = p2_raw * (1.0 - p2_raw) * in2
        dyt_d1 = -(dp1 / (p1_va ** 2)) * (y1v - (y1v * y2v) / p2_va) * (a_flt[va] / RHO_0)
        dyt_d2 = -(dp2 / (p2_va ** 2)) * (y2v - (y1v * y2v) / p1_va) * (a_flt[va] / RHO_0)
        G1 = (Phi_all[va].T * dyt_d1) @ Xa_all[va] / n
        G2 = (Phi_all[va].T * dyt_d2) @ Xa_all[va] / n
        psi_th1 = np.zeros((n, 3))
        psi_th2 = np.zeros((n, 3))
        if anc1.sum() >= 6:
            psi_th1[anc1] = ((d["y1a"][anc1] - expit(Xa_all[anc1] @ th1))[:, None] * Xa_all[anc1]) @ invH1.T * (n / float(anc1.sum()))
        if anc2.sum() >= 6:
            psi_th2[anc2] = ((d["y2a"][anc2] - expit(Xa_all[anc2] @ th2))[:, None] * Xa_all[anc2]) @ invH2.T * (n / float(anc2.sum()))
        extra_det_infl += psi_th1 @ G1.T + psi_th2 @ G2.T

    xi = rng_b.standard_normal((n, 250))

    def eval_sieve_curve(eta_off_n, eta_off_q, eta_off_s, y_tilde, nuis_ok_flag: bool, extra_infl=None, w_obs=None, c_lam_use=None, offset_if=None):
        w_vec = np.ones(n, dtype=float) if w_obs is None else np.asarray(w_obs, dtype=float)
        c_use = c_lam if c_lam_use is None else float(c_lam_use)
        delta, info = solve_sieve_offset(Phi_all, eta_off_n, y_tilde, c_lam=c_use, w_obs=w_vec)
        eta_n = eta_off_n + Phi_all @ delta
        psi_n = expit(eta_n)
        eta_q = eta_off_q + PHI_QUAD @ delta
        psi_q = expit(eta_q)
        eta_s = eta_off_s + PHI_SUP @ delta
        w = w_vec * psi_n * (1.0 - psi_n)
        Q = (Phi_all.T * w) @ Phi_all / n + info["lam"] * np.eye(K)
        cond_Q = float(np.linalg.cond(Q))
        cov_ok = bool(np.isfinite(cond_Q) and cond_Q <= 1e10)
        ci_valid = bool(nuis_ok_flag and info["opt_ok"] and info["interior_ok"] and cov_ok)
        if not ci_valid:
            return dict(
                psi_g=psi_q, nuis_ok=nuis_ok_flag, opt_ok=info["opt_ok"], interior_ok=info["interior_ok"], cov_ok=cov_ok, ci_valid=False,
                pw_cov_cond=np.nan, unif_cov_cond=np.nan, pw_cov_uncond=0.0, unif_cov_uncond=0.0,
                pw_width=np.nan,
                unif_width=np.nan,
                width_mesh="uniform sup grid",
            )
        Q_inv = np.linalg.inv(Q)
        L = Phi_all * (w_vec * (y_tilde - psi_n))[:, None] - info["lam"] * delta[None, :]
        if extra_infl is not None:
            L = L + extra_infl
        influence = L @ Q_inv.T
        basis_q, basis_s = PHI_QUAD, PHI_SUP
        if offset_if is not None:
            offset_projection = Q_inv @ ((Phi_all.T * w) @ B_all / n)
            influence = np.column_stack((influence, offset_if))
            basis_q = np.column_stack((PHI_QUAD, bx(QX) - PHI_QUAD @ offset_projection))
            basis_s = np.column_stack((PHI_SUP, bx(SX) - PHI_SUP @ offset_projection))
        influence -= influence.mean(axis=0)
        V = influence.T @ influence / n**2
        se_q = np.sqrt(np.maximum(np.sum((basis_q @ V) * basis_q, axis=1), 1e-14))
        se_s = np.sqrt(np.maximum(np.sum((basis_s @ V) * basis_s, axis=1), 1e-14))
        pw = float(np.sum(QWEIGHT * (np.abs(eta_q - LOGIT_PSI0_QUAD) <= 1.96 * se_q)))
        boot_eta_s = basis_s @ (influence.T @ xi / n)
        c_u = float(np.quantile(np.max(np.abs(boot_eta_s) / se_s[:, None], axis=0), 0.95))
        unif = float(np.all(np.abs(eta_s - LOGIT_PSI0_SUP) <= c_u * se_s))
        return dict(
            psi_g=psi_q, nuis_ok=nuis_ok_flag, opt_ok=info["opt_ok"], interior_ok=info["interior_ok"], cov_ok=cov_ok, ci_valid=True,
            pw_cov_cond=pw, unif_cov_cond=unif, pw_cov_uncond=pw, unif_cov_uncond=unif,
            pw_width=float(np.mean(expit(eta_s + 1.96 * se_s) - expit(eta_s - 1.96 * se_s))),
            unif_width=float(np.mean(expit(eta_s + c_u * se_s) - expit(eta_s - c_u * se_s))),
            width_mesh="uniform sup grid",
        )

    yt_ao = (a_flt / RHO_0) * H_oof
    out["AO"] = eval_sieve_curve(np.zeros(n), np.zeros(len(QX)), np.zeros(len(SX)), yt_ao, anc_nuis_ok, extra_det_infl)
    yt_aoc = 0.5 + (a_flt / RHO_0) * (H_oof - 0.5)
    out["AO-c"] = eval_sieve_curve(np.zeros(n), np.zeros(len(QX)), np.zeros(len(SX)), yt_aoc, anc_nuis_ok, extra_det_infl)

    # ISDM (Doser et al., 2022) and PT-ISDM (Hausman pre-test ISDM)
    d_ao_vec, info_ao_vec = solve_sieve_offset(Phi_all, np.zeros(n), yt_ao, c_lam=c_lam)
    psi_ao_n = expit(Phi_all @ d_ao_vec)
    Q_ao = (Phi_all.T * (psi_ao_n * (1.0 - psi_ao_n))) @ Phi_all / n + info_ao_vec["lam"] * np.eye(K)
    IF_ao = (Phi_all * (yt_ao - psi_ao_n)[:, None] - info_ao_vec["lam"] * d_ao_vec[None, :] + extra_det_infl) @ np.linalg.inv(Q_ao).T if out["AO"]["cov_ok"] else np.full((n, K), np.nan)
    d_isdm, IF_isdm, opt_i, int_i, cov_i = fit_isdm_study1(d)

    def _eval_if(d_vec, IF_mat, nuis_f, opt_f, int_f, cov_f):
        eq_v, es_v = PHI_QUAD @ d_vec, PHI_SUP @ d_vec
        pq_v = expit(eq_v)
        valid_f = bool(nuis_f and opt_f and int_f and cov_f and np.all(np.isfinite(IF_mat)))
        if not valid_f:
            return dict(psi_g=pq_v, nuis_ok=nuis_f, opt_ok=opt_f, interior_ok=int_f, cov_ok=cov_f, ci_valid=False,
                        pw_cov_cond=np.nan, unif_cov_cond=np.nan, pw_cov_uncond=0.0, unif_cov_uncond=0.0,
                        pw_width=np.nan, unif_width=np.nan, width_mesh="uniform sup grid")
        IF_mat = IF_mat - IF_mat.mean(axis=0)
        V_m = (IF_mat.T @ IF_mat) / (n ** 2)
        seq = np.sqrt(np.maximum(np.sum((PHI_QUAD @ V_m) * PHI_QUAD, axis=1), 1e-14))
        ses = np.sqrt(np.maximum(np.sum((PHI_SUP @ V_m) * PHI_SUP, axis=1), 1e-14))
        pw_v = float(np.sum(QWEIGHT * (np.abs(eq_v - LOGIT_PSI0_QUAD) <= 1.96 * seq)))
        cu_v = float(np.quantile(np.max(np.abs(PHI_SUP @ ((IF_mat.T @ xi) / n)) / ses[:, None], axis=0), 0.95))
        un_v = float(np.all(np.abs(es_v - LOGIT_PSI0_SUP) <= cu_v * ses))
        return dict(psi_g=pq_v, nuis_ok=nuis_f, opt_ok=opt_f, interior_ok=int_f, cov_ok=cov_f, ci_valid=True,
                    pw_cov_cond=pw_v, unif_cov_cond=un_v, pw_cov_uncond=pw_v, unif_cov_uncond=un_v,
                    pw_width=float(np.mean(expit(es_v + 1.96 * ses) - expit(es_v - 1.96 * ses))),
                    unif_width=float(np.mean(expit(es_v + cu_v * ses) - expit(es_v - cu_v * ses))),
                    width_mesh="uniform sup grid")

    out["ISDM"] = _eval_if(d_isdm, IF_isdm, True, opt_i, int_i, cov_i)
    vd_ok, pool_sel = False, False
    if out["AO"]["ci_valid"] and out["ISDM"]["ci_valid"]:
        diff_d = d_isdm - d_ao_vec
        IF_diff = IF_isdm - IF_ao
        IF_diff = IF_diff - IF_diff.mean(axis=0)
        V_diff = (IF_diff.T @ IF_diff) / (n ** 2)
        cond_vd = float(np.linalg.cond(V_diff))
        if np.isfinite(cond_vd) and cond_vd <= 1e10:
            vd_ok = True
            pool_sel = bool(float(diff_d @ np.linalg.inv(V_diff) @ diff_d) <= float(chi2.ppf(0.95, df=K)))
    out["PT-ISDM"] = _eval_if(
        d_isdm if pool_sel else d_ao_vec,
        IF_isdm if pool_sel else IF_ao,
        bool(anc_nuis_ok and opt_i and int_i and cov_i and vd_ok),
        opt_i if pool_sel else info_ao_vec["opt_ok"],
        int_i if pool_sel else info_ao_vec["interior_ok"],
        cov_i if pool_sel else out["AO"]["cov_ok"],
    )
    out["PT-ISDM"]["pool_sel"] = bool(pool_sel)
    out["EDI"] = dict(out["PT-ISDM"])

    b_bar = 0.5 * (betas_iv[0] + betas_iv[1])
    eta_bar_n = B_all @ b_bar
    eta_bar_q = B_QUAD @ b_bar
    eta_bar_s = B_SUP @ b_bar
    yt_ivdr = m_iv_oof + (a_flt / RHO_0) * (H_oof - m_iv_oof)
    out["IV-DR"] = eval_sieve_curve(eta_bar_n, eta_bar_q, eta_bar_s, yt_ivdr, anc_nuis_ok and iv_nuis_ok, extra_det_infl + extra_iv_infl, offset_if=iv_query_infl)

    out["Oracle"] = eval_sieve_curve(np.zeros(n), np.zeros(len(QX)), np.zeros(len(SX)), d["z"].astype(float), True, None)
    return out


def _worker(task):
    n, gs, ge, seed = task
    d = generate_dataset(n, gs, ge, seed)
    return (gs, ge, fit_all_curves(d, seed, c_lam=C_LAM))


def compute_population_benchmarks() -> dict:
    """Exact 2D Gauss-Legendre population variance ratio and closed-form rho_0 efficiency curve."""
    gn, gw = np.polynomial.legendre.leggauss(64)
    w1 = 0.5 * gw
    pts = np.array([(a, b) for a in gn for b in gn], dtype=float)
    w2d = np.outer(w1, w1).ravel()
    psi0 = expit(bx(pts) @ BETA)
    Xa = bx_lin(pts)
    p1 = expit(Xa @ THETA_A1)
    p2 = expit(Xa @ THETA_A2)
    # Var_0(H_{p_0^A} | X, A=1) = psi_0(1 - psi_0) + psi_0 (1 - p1)(1 - p2) / (p1 p2)
    v_a = psi0 * (1.0 - psi0) + psi0 * (1.0 - p1) * (1.0 - p2) / (p1 * p2)
    e_psi0 = float(np.sum(w2d * psi0))
    e_psi0_sq = float(np.sum(w2d * (psi0 ** 2)))
    e_va = float(np.sum(w2d * v_a))
    ratio_r = e_psi0_sq / e_va
    rho_grid = [0.05, 0.20, 0.50, 0.80, 0.95]
    rimse_red_pct = {
        f"{rho:.2f}": round(100.0 * (1.0 - (1.0 + (1.0 - rho) * ratio_r) ** (-0.5)), 1)
        for rho in rho_grid
    }
    var_ratios = {
        f"{rho:.2f}": round(1.0 + (1.0 - rho) * ratio_r, 3)
        for rho in rho_grid
    }
    rimse_infl_pct = {
        f"{rho:.2f}": round(100.0 * ((1.0 + (1.0 - rho) * ratio_r) ** 0.5 - 1.0), 1)
        for rho in rho_grid
    }
    return dict(
        e_psi0_sq=round(e_psi0_sq, 4),
        e_var_h_anchor=round(e_va, 4),
        ratio_psi0_sq_over_var_h=round(ratio_r, 4),
        rho0_var_ratio_ao_over_ivdr=var_ratios,
        rho0_rimse_reduction_ivdr_vs_ao_pct=rimse_red_pct,
        rho0_rimse_inflation_ao_vs_ivdr_pct=rimse_infl_pct,
        rho0_rimse_reduction_pct=rimse_red_pct,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--out", "--out-file", dest="out_file", type=Path, default=None)
    parser.add_argument("--reps-per-cell", "--reps", dest="reps_per_cell", type=int, default=200)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--population-only", action="store_true", help="Compute deterministic population quadrature benchmarks and exit.")
    args_cli = parser.parse_args()

    out_root = args_cli.out_dir or (default_project_root() / "experiment/i1_i2")
    out_root.mkdir(parents=True, exist_ok=True)
    out_path = args_cli.out_file if args_cli.out_file else (out_root / "iv_dr_factorial_func_mc.json")
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    pop_bench = compute_population_benchmarks()
    if args_cli.population_only:
        print(json.dumps({"study": "Study 1 (Factorial)", "population_benchmarks": pop_bench}, indent=2))
        return

    t0 = time.time()
    n = 3000
    n_reps = args_cli.reps_per_cell
    gs_vals = [0.0, 1.0, 2.0]
    ge_vals = [-0.8, 0.0, 0.8]
    methods = ["NSDM", "SO-E", "SO-L", "IPW", "IPW-L", "ISDM", "PT-ISDM", "EDI", "AO", "AO-c", "IV-DR", "Oracle"]

    tasks = []
    idx = 0
    for gs in gs_vals:
        for ge in ge_vals:
            for _ in range(n_reps):
                tasks.append((n, gs, ge, 2026113000 + idx))
                idx += 1

    cell_recs = {(gs, ge): {m: [] for m in methods} for gs in gs_vals for ge in ge_vals}
    with ProcessPoolExecutor(max_workers=max(1, args_cli.workers or os.cpu_count() or 2)) as ex:
        for gs, ge, res in ex.map(_worker, tasks, chunksize=8):
            for m in methods:
                cell_recs[(gs, ge)][m].append(res[m])

    stratified = []
    edi_pool_rates_by_cell = {}
    for gs in gs_vals:
        for ge in ge_vals:
            edi_recs = cell_recs[(gs, ge)]["PT-ISDM"]
            edi_pool_rates_by_cell[f"{gs}_{ge}"] = round(
                float(np.mean([1.0 if r.get("pool_sel", False) else 0.0 for r in edi_recs])), 4
            )
            for m in methods:
                recs = cell_recs[(gs, ge)][m]
                C = np.array([r["psi_g"] for r in recs])
                mean_c = C.mean(axis=0)
                iab = float(np.sum(QWEIGHT * np.abs(mean_c - PSI0_QUAD)))
                rimse = float(np.sqrt(np.sum(QWEIGHT * np.mean((C - PSI0_QUAD[None, :]) ** 2, axis=0))))
                nuis_cnt = int(sum(1 for r in recs if r["nuis_ok"]))
                opt_cnt = int(sum(1 for r in recs if r["opt_ok"]))
                int_cnt = int(sum(1 for r in recs if r["interior_ok"]))
                cov_cnt = int(sum(1 for r in recs if r["cov_ok"]))
                valids = [r for r in recs if r["ci_valid"]]
                pw_cond = float(np.mean([r["pw_cov_cond"] for r in valids])) if valids else float("nan")
                unif_cond = float(np.mean([r["unif_cov_cond"] for r in valids])) if valids else float("nan")
                pw_w = float(np.mean([r["pw_width"] for r in valids])) if valids else float("nan")
                unif_w = float(np.mean([r["unif_width"] for r in valids])) if valids else float("nan")
                pw_uncond = float(np.mean([r["pw_cov_uncond"] for r in recs]))
                unif_uncond = float(np.mean([r["unif_cov_uncond"] for r in recs]))
                stratified.append(dict(
                    gamma_s=gs, gamma_e=ge, method=m, n=n, replications=n_reps,
                    iab=iab, rimse=rimse,
                    nuis_ok=nuis_cnt, opt_converged=opt_cnt, interior_ok=int_cnt, cov_invertible=cov_cnt, ci_valid=len(valids),
                    pw_cov_cond=pw_cond, unif_cov_cond=unif_cond,
                    pw_cov_uncond=pw_uncond, unif_cov_uncond=unif_uncond,
                    pw_width=pw_w, unif_width=unif_w,
                    ci_valid_count=len(valids), ci_attempts=n_reps,
                    valid_ci_rate=len(valids) / max(n_reps, 1),
                ))

    pooled = {}
    for m in methods:
        m_rows = [r for r in stratified if r["method"] == m]
        iab_m = float(np.mean([r["iab"] for r in m_rows]))
        rimse_m = float(np.sqrt(np.mean([r["rimse"] ** 2 for r in m_rows])))
        tot_att = sum(r["replications"] for r in m_rows)
        tot_nuis = sum(r["nuis_ok"] for r in m_rows)
        tot_opt = sum(r["opt_converged"] for r in m_rows)
        tot_int = sum(r["interior_ok"] for r in m_rows)
        tot_cov = sum(r["cov_invertible"] for r in m_rows)
        tot_val = sum(r["ci_valid"] for r in m_rows)
        pw_cond_pool = float(sum(r["pw_cov_cond"] * r["ci_valid"] for r in m_rows if np.isfinite(r["pw_cov_cond"])) / max(tot_val, 1))
        unif_cond_pool = float(sum(r["unif_cov_cond"] * r["ci_valid"] for r in m_rows if np.isfinite(r["unif_cov_cond"])) / max(tot_val, 1))
        pw_w_pool = float(sum(r["pw_width"] * r["ci_valid"] for r in m_rows if np.isfinite(r["pw_width"])) / max(tot_val, 1))
        unif_w_pool = float(sum(r["unif_width"] * r["ci_valid"] for r in m_rows if np.isfinite(r["unif_width"])) / max(tot_val, 1))
        pw_uncond_pool = float(np.mean([r["pw_cov_uncond"] for r in m_rows]))
        unif_uncond_pool = float(np.mean([r["unif_cov_uncond"] for r in m_rows]))
        pooled[m] = dict(
            IAB=round(iab_m, 4),
            RIMSE=round(rimse_m, 4),
            opt_rate=round(tot_opt / tot_att, 3),
            interior_rate=round(tot_int / tot_att, 3),
            valid_ci_rate=round(tot_val / tot_att, 3),
            valid_cis=f"{tot_val}/{tot_att}",
            ci_valid_count=tot_val,
            ci_attempts=tot_att,
            pw_width=round(pw_w_pool, 6),
            unif_width=round(unif_w_pool, 6),
            failure_breakdown=dict(
                attempted=tot_att,
                nuis_failed=tot_att - tot_nuis,
                opt_failed=tot_att - tot_opt,
                boundary_hit=tot_att - tot_int,
                singular_cov=tot_att - tot_cov,
                valid_ci=tot_val,
            ),
            pw_coverage_uncond=round(pw_uncond_pool, 3),
            unif_coverage_uncond=round(unif_uncond_pool, 3),
            pw_coverage_cond=round(pw_cond_pool, 3),
            unif_coverage_cond=round(unif_cond_pool, 3),
            pw_coverage=round(pw_uncond_pool, 3),
            unif_coverage=round(unif_uncond_pool, 3),
            mc_se_nominal95=round(float(np.sqrt(0.95 * 0.05 / max(tot_att, 1))), 4),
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
            quad_grid="21x21 Gauss-Legendre on (-1, 1)^2",
            sup_grid="21x21 endpoint-inclusive uniform grid on [-1, 1]^2",
            strict_fold_isolation=True,
        ),
        n=n, rho_0=RHO_0, sieve_K=6,
        quad_grid_nodes=len(QX), sup_grid_nodes=len(SX),
        replications_per_cell=n_reps, elapsed_sec=round(time.time() - t0, 2),
        pooled=pooled, stratified=stratified,
        pt_isdm_pool_rates_by_cell=edi_pool_rates_by_cell,
        edi_pool_rates_by_cell=edi_pool_rates_by_cell,
        metadata=dict(population_benchmarks=pop_bench),
    ), indent=2), encoding="utf-8")
    print(f"FACTORIAL FUNC DONE in {time.time()-t0:.1f}s -> {out_path}")
    for m in methods:
        print(f"  {m:8s}: {pooled[m]}")


if __name__ == "__main__":
    main()
