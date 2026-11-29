#!/usr/bin/env python3
"""Supplementary simulation audits for r60 (Round-7 clean localized B-spline & fairness edition):
1. Growing-sieve nonparametric inference (b_{K_n} > 0, K_n in {4, 6, 8} across n in {750, 2600, 6500})
   using L_2(P_X)-orthonormalised clamped cubic B-splines (satisfying Assumption A9's zeta_{K_n} = O(K_n^{1/2})),
   the full Eq. (3) parametric opportunistic IV likelihood, estimated selective anchor propensity rho_hat_{-j}(x),
   and complete stacked influence scores on a non-polynomial occupancy curve, alongside a
   selective-anchor projection-bias stress check.
2. General-k co-located anchor visits (k in {2, 3, 4} across p_0 in {0.70, 0.50, 0.30}),
   reporting valid-fit rates, unconditional and conditional 95% pointwise and simultaneous coverage,
   2k-configuration multiple robustness under (k-1) misspecified visits, the p_0 = 1/2 variance phase
   transition of Theorem 3, pairwise subset-averaged bar_H^{(2)}, and detectability-adaptive switching.
3. Comparator fairness and boundary-mitigation ablations:
   - Study 1 IPW-L (log effort) versus IPW (raw effort);
   - Study 1 all-21-parameter versus 4-occupancy-parameter interiority gate on IV-DR;
   - Study 3 n=2000 Case A & Case B deterministic zero-offset fallback (eta_IV = 0 when a fold's
     first-stage working optimizer hits a boundary, requiring NO knowledge of rho_0) versus strict gating.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
from scipy.optimize import linprog, minimize
from functools import lru_cache
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import BSpline
from scipy.special import expit, logit

PKG_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PKG_ROOT / "code/simulation"))
import iv_dr_factorial_mc_job as s1  # noqa: E402
import iv_dr_fusion_mc_job as s3  # noqa: E402

C_LAM = 0.5
M_BOUND = 12.0
NW = max(1, os.cpu_count() or 2)

NODES_256, WEIGHTS_256 = leggauss(256)
X_QUAD = 1.5 * NODES_256
W_QUAD = 0.5 * WEIGHTS_256
X_SUP = np.linspace(-1.5, 1.5, 257)

_BSPLINE_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _raw_cubic_bspline(x: np.ndarray, K: int) -> tuple[np.ndarray, np.ndarray]:
    deg = 3
    n_int = K - (deg + 1)
    assert n_int >= 0, f"Cubic B-spline requires K >= 4, got {K}"
    interior = np.linspace(-1.5, 1.5, n_int + 2)[1:-1] if n_int > 0 else np.array([], dtype="float64")
    knots = np.concatenate([np.repeat(-1.5, deg + 1), interior, np.repeat(1.5, deg + 1)])
    xv = np.clip(np.asarray(x, dtype="float64"), -1.5, 1.5)
    B = BSpline.design_matrix(xv, knots, deg).toarray()
    return B, knots


def phi_cubic_bspline(x: np.ndarray, K: int) -> np.ndarray:
    """Clamped cubic B-spline basis on [-1.5, 1.5] orthonormalised under Unif(-1.5, 1.5)."""
    if K not in _BSPLINE_CACHE:
        Bq, knots = _raw_cubic_bspline(X_QUAD, K)
        gram = (Bq.T * W_QUAD) @ Bq
        L_chol = np.linalg.cholesky(gram)
        R_orth = np.linalg.inv(L_chol).T  # Bq @ R_orth has identity Gram matrix!
        _BSPLINE_CACHE[K] = (knots, R_orth)
    _, R_orth = _BSPLINE_CACHE[K]
    Bx, _ = _raw_cubic_bspline(x, K)
    return Bx @ R_orth


def eta0_nonpoly(x: np.ndarray) -> np.ndarray:
    return -0.20 + 0.55 * np.sin(np.pi * x / 1.5) + 0.35 * np.exp(-(x ** 2))


def eta0_unimodal_sharp(x: np.ndarray) -> np.ndarray:
    return -0.25 + 0.55 * np.sin(np.pi * x / 1.5) + 1.15 * np.exp(-1.8 * (x ** 2))


def shrinking_bounds(m_tr: int, k_visits: int = 2) -> tuple[float, float]:
    """Shrinking probability bounds (a_{p,m}, a_{rho,m}) in Supplementary eq. (eq:shrinking-overlap)."""
    m_eff = max(int(m_tr), 2)
    a_p = min(0.01 * float(np.log(m_eff)) / (m_eff ** (1.0 / (2.0 * k_visits))), 0.25)
    a_rho = min(0.01 * float(np.log(m_eff)) / float(np.sqrt(m_eff)), 0.25)
    return float(a_p), float(a_rho)


def fit_logit_newton(X: np.ndarray, y: np.ndarray, ridge: float = 1e-4) -> tuple[np.ndarray, np.ndarray, bool]:
    n, d = X.shape
    if n < d + 2:
        return np.zeros(d), np.eye(d), False
    lam = ridge / float(n)
    th = np.zeros(d, dtype="float64")
    for _ in range(35):
        eta = np.clip(X @ th, -30.0, 30.0)
        p = expit(eta)
        g = -(X.T @ (y - p)) / n + lam * th
        if float(np.max(np.abs(g))) < 1e-9:
            break
        H = (X.T * (p * (1.0 - p))) @ X / n + lam * np.eye(d)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return th, np.eye(d), False
        th = np.clip(th - step, -8.0, 8.0)
    eta = np.clip(X @ th, -30.0, 30.0)
    p = expit(eta)
    H = (X.T * (p * (1.0 - p))) @ X / n + lam * np.eye(d)
    cond = float(np.linalg.cond(H))
    if (not np.isfinite(cond)) or cond > 1e9 or np.max(np.abs(th)) >= 7.99:
        return th, np.eye(d), False
    return th, np.linalg.inv(H), True


def solve_sieve_box(Phi: np.ndarray, eta_off: np.ndarray, y_tilde: np.ndarray, c_lam: float = C_LAM, w_obs: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    n, K = Phi.shape
    w = np.ones(n, dtype="float64") if w_obs is None else np.asarray(w_obs, dtype="float64")
    lam = c_lam / float(n)
    delta = np.zeros(K, dtype="float64")

    def loss_grad(d):
        eta = np.clip(eta_off + Phi @ d, -35.0, 35.0)
        loss = float(np.sum(w * (np.logaddexp(0.0, eta) - y_tilde * eta)) / n + 0.5 * lam * np.sum(d ** 2))
        p = expit(eta)
        grad = (Phi.T @ (w * (p - y_tilde))) / n + lam * d
        return loss, grad, p

    for _ in range(50):
        cur_l, g, p = loss_grad(delta)
        proj_g = np.where((delta <= -M_BOUND + 1e-7) & (g > 0), 0.0,
                 np.where((delta >= M_BOUND - 1e-7) & (g < 0), 0.0, g))
        if float(np.max(np.abs(proj_g))) < 1e-9:
            break
        H = (Phi.T * (w * p * (1.0 - p))) @ Phi / n + lam * np.eye(K)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H + 1e-10 * np.eye(K), g, rcond=None)[0]
        al = 1.0
        while al >= 1e-6:
            cand = np.clip(delta - al * step, -M_BOUND, M_BOUND)
            cl, _, _ = loss_grad(cand)
            if cl <= cur_l - 1e-4 * float(g @ (delta - cand)):
                delta = cand
                break
            al *= 0.5
        else:
            break
    _, g_fin, _ = loss_grad(delta)
    proj_g = np.where((delta <= -M_BOUND + 1e-7) & (g_fin > 0), 0.0,
             np.where((delta >= M_BOUND - 1e-7) & (g_fin < 0), 0.0, g_fin))
    interior = bool(np.max(np.abs(delta)) < M_BOUND - 1e-4 and np.max(np.abs(proj_g)) < 1e-7)
    return delta, dict(lam=lam, interior=interior, boundary=bool(np.max(np.abs(delta)) >= M_BOUND - 1e-4))


def eval_band_metrics(
    delta: np.ndarray,
    info: dict,
    nuis_ok: bool,
    Phi_n: np.ndarray,
    Phi_q: np.ndarray,
    Phi_s: np.ndarray,
    eta_bar_n: np.ndarray,
    eta_bar_q: np.ndarray,
    eta_bar_s: np.ndarray,
    yt: np.ndarray,
    extra_infl_delta: np.ndarray,
    psi_beta_avg: np.ndarray | None,
    res_basis_q: np.ndarray | None,
    res_basis_s: np.ndarray | None,
    eta0_q: np.ndarray,
    eta0_s: np.ndarray,
    rng: np.random.Generator,
    w_obs: np.ndarray | None = None,
    projection_target=None,
):
    n, K = Phi_n.shape
    w_vec = np.ones(n, dtype="float64") if w_obs is None else np.asarray(w_obs, dtype="float64")
    psi_n = expit(eta_bar_n + Phi_n @ delta)
    Q = (Phi_n.T * (w_vec * psi_n * (1.0 - psi_n))) @ Phi_n / n + info["lam"] * np.eye(K)
    valid = bool(nuis_ok and info["interior"] and np.linalg.cond(Q) <= 1e10)
    if not valid:
        result = (False, 0.0, 0.0, float("nan"), float("nan"))
        return result if projection_target is None else result + (0.0, 0.0)
    Q_inv = np.linalg.inv(Q)
    L_del = Phi_n * (w_vec * (yt - psi_n))[:, None] - info["lam"] * delta[None, :] + extra_infl_delta
    IF_del = L_del @ Q_inv.T
    xi = rng.standard_normal((n, 250))
    if psi_beta_avg is not None and res_basis_q is not None and res_basis_s is not None:
        M_comb = np.column_stack([IF_del, psi_beta_avg])
        Bq_tot = np.column_stack([Phi_q, res_basis_q])
        Bs_tot = np.column_stack([Phi_s, res_basis_s])
        M_comb = M_comb - M_comb.mean(axis=0)
        V_tot = (M_comb.T @ M_comb) / (n ** 2)
        se_q = np.sqrt(np.maximum(np.sum((Bq_tot @ V_tot) * Bq_tot, axis=1), 1e-14))
        se_s = np.sqrt(np.maximum(np.sum((Bs_tot @ V_tot) * Bs_tot, axis=1), 1e-14))
        boot_s = Bs_tot @ ((M_comb.T @ xi) / n)
    else:
        IF_del = IF_del - IF_del.mean(axis=0)
        V_tot = (IF_del.T @ IF_del) / (n ** 2)
        se_q = np.sqrt(np.maximum(np.sum((Phi_q @ V_tot) * Phi_q, axis=1), 1e-14))
        se_s = np.sqrt(np.maximum(np.sum((Phi_s @ V_tot) * Phi_s, axis=1), 1e-14))
        boot_s = Phi_s @ ((IF_del.T @ xi) / n)
    c_u = float(np.quantile(np.max(np.abs(boot_s) / se_s[:, None], axis=0), 0.95))
    eta_q = eta_bar_q + Phi_q @ delta
    eta_s = eta_bar_s + Phi_s @ delta
    pw_c = float(np.sum(W_QUAD * (np.abs(eta_q - eta0_q) <= 1.96 * se_q)))
    un_c = float(np.all(np.abs(eta_s - eta0_s) <= c_u * se_s))
    w_pw = float(np.mean(expit(eta_s + 1.96 * se_s) - expit(eta_s - 1.96 * se_s)))
    w_un = float(np.mean(expit(eta_s + c_u * se_s) - expit(eta_s - c_u * se_s)))
    result = (True, pw_c, un_c, w_pw, w_un)
    if projection_target is None:
        return result
    proj_q, proj_s = projection_target
    pw_proj = float(W_QUAD @ (np.abs(eta_q - proj_q) <= 1.96 * se_q))
    uniform_proj = float(np.all(np.abs(eta_s - proj_s) <= c_u * se_s))
    return result + (pw_proj, uniform_proj)


def grid_best_logit_error(phi, truth_logit, offset=None):
    """Exact grid LP with the paper's half box for these fitted coordinates."""
    residual = truth_logit if offset is None else truth_logit - offset
    k = phi.shape[1]
    ones = np.ones(len(phi))
    upper = np.vstack((np.column_stack((phi, -ones)), np.column_stack((-phi, -ones))))
    res = linprog(np.r_[np.zeros(k), 1.0], A_ub=upper, b_ub=np.r_[residual, -residual],
                  bounds=[(-M_BOUND / 2, M_BOUND / 2)] * k + [(0, None)], method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return float(res.fun)


@lru_cache(maxsize=1)
def panel_b_targets():
    """Frame KL projection for IV-DR and AO on span(Phi_4)."""
    phi = phi_cubic_bspline(X_QUAD, 4)
    sup = phi_cubic_bspline(X_SUP, 4)
    truth = expit(eta0_unimodal_sharp(X_QUAD))

    def objective(delta):
        eta = phi @ delta
        loss = W_QUAD @ (np.logaddexp(0.0, eta) - truth * eta)
        return float(loss), phi.T @ (W_QUAD * (expit(eta) - truth))

    res = minimize(objective, np.zeros(4), jac=True, method="BFGS", options={"gtol": 1e-11})
    if np.max(np.abs(res.jac)) > 1e-8 or np.max(np.abs(res.x)) >= M_BOUND:
        raise RuntimeError("Population projection failed score or box check")
    offset_map = np.linalg.solve(
        phi.T @ (W_QUAD[:, None] * phi),
        phi.T @ (W_QUAD[:, None] * s3.bx_fn(X_QUAD, True)),
    )
    if np.max(np.abs(res.x) + 8 * np.abs(offset_map).sum(axis=1)) >= M_BOUND:
        raise RuntimeError("Frame projection may depend on the offset box")
    return (phi @ res.x, sup @ res.x)


def _p1_worker(args):
    n, K, rep, sharp_selective = args
    eta_fn = eta0_unimodal_sharp if sharp_selective else eta0_nonpoly
    eta0_q = eta_fn(X_QUAD)
    eta0_s = eta_fn(X_SUP)
    Phi_q = phi_cubic_bspline(X_QUAD, K)
    Phi_s = phi_cubic_bspline(X_SUP, K)
    bx_q = s3.bx_fn(X_QUAD, True)
    bx_s = s3.bx_fn(X_SUP, True)

    rng = np.random.default_rng((20286000 if sharp_selective else 20266000) + 10000 * K + rep)
    x = rng.uniform(-1.5, 1.5, n)
    z = rng.binomial(1, expit(eta_fn(x)))
    rho_true = expit((-0.75 + 1.45 * x) if sharp_selective else (-0.35 + 0.55 * x))
    a = rng.random(n) < rho_true
    y1a = np.where(a & (z == 1), rng.binomial(1, expit(0.65 + 0.35 * x)), 0).astype("float64")
    y2a = np.where(a & (z == 1), rng.binomial(1, expit(0.70 - 0.30 * x)), 0).astype("float64")

    w_iv = rng.uniform(-1.5, 1.5, n)
    pi_z = expit(-0.20 + 0.40 * x - 0.30 * (x ** 2 - 0.75) + 1.15 * w_iv + 1.25 * z)
    s_opp = ((rng.random(n) < pi_z) & (~a)).astype("float64")
    u_iv = rng.uniform(-1.5, 1.5, (n, 2))
    L_mat = 0.15 + 0.30 * x[:, None] + 0.25 * w_iv[:, None] + 0.85 * u_iv + 0.90 * z[:, None] + rng.normal(0.0, 0.55, (n, 2))
    y_opp = ((rng.random((n, 2)) < expit(-0.25 + 0.30 * x[:, None] + 0.90 * L_mat)) & (z[:, None] == 1) & (s_opp[:, None] > 0.5)).astype("float64")
    arm_dict = dict(x=x, w=w_iv, u=u_iv, a=a.astype("float64"), s=s_opp, L=L_mat, y_opp=y_opp)

    fold = np.arange(n) % 2
    Phi_n = phi_cubic_bspline(x, K)
    X_det = np.column_stack([np.ones(n), x])
    bx_n = s3.bx_fn(x, True)

    H_oof = np.zeros(n)
    m_oof = np.zeros(n)
    rho_oof = np.zeros(n)
    eta_folds_n, eta_folds_q, eta_folds_s = [], [], []
    extra_infl = np.zeros((n, K))
    extra_infl_ao = np.zeros((n, K))
    psi_beta_avg = np.zeros((n, 3))
    nuis_ok = True
    det_ok = True
    rho_det_ok = True

    for j in (0, 1):
        tr, va = fold != j, fold == j
        warm_so, _ = s3.fit_so_curve(x, L_mat, y_opp, tr & (s_opp > 0.5) & (~a), quad=True)
        b_iv, psi_b_tr, ok_iv = s3.fit_iv_working_and_infl(arm_dict, tr, quad=True, warm_so=warm_so)
        nuis_ok = nuis_ok and ok_iv
        eta_folds_n.append(bx_n @ b_iv)
        eta_folds_q.append(bx_q @ b_iv)
        eta_folds_s.append(bx_s @ b_iv)
        a_p, a_rho = shrinking_bounds(int((tr & a).sum()), k_visits=2)
        _, a_rho_all = shrinking_bounds(int(tr.sum()), k_visits=2)
        m_raw = expit(bx_n[va] @ b_iv)
        in_m_iv = (m_raw > 1e-4) & (m_raw < 1.0 - 1e-4)
        m_oof[va] = np.clip(m_raw, 1e-4, 1.0 - 1e-4)

        th_rho, invH_rho, ok_rho = fit_logit_newton(X_det[tr], a[tr].astype("float64"))
        nuis_ok = nuis_ok and ok_rho
        r_raw = expit(X_det[va] @ th_rho)
        in_r = (r_raw > a_rho_all) & (r_raw < 1.0 - a_rho_all)
        r_va = np.clip(r_raw, a_rho_all, 1.0 - a_rho_all)
        rho_oof[va] = r_va

        anc1 = tr & a & (y2a > 0.5)
        anc2 = tr & a & (y1a > 0.5)
        th1, invH1, ok1 = fit_logit_newton(X_det[anc1], y1a[anc1])
        th2, invH2, ok2 = fit_logit_newton(X_det[anc2], y2a[anc2])
        det_ok = det_ok and ok1 and ok2

        p1_raw = expit(X_det[va] @ th1)
        p2_raw = expit(X_det[va] @ th2)
        in1 = (p1_raw > a_p) & (p1_raw < 1.0 - a_p)
        in2 = (p2_raw > a_p) & (p2_raw < 1.0 - a_p)
        p1 = np.clip(p1_raw, a_p, 1.0 - a_p)
        p2 = np.clip(p2_raw, a_p, 1.0 - a_p)
        rho_det_ok = bool(rho_det_ok and ok_rho and ok1 and ok2 and in_r.all() and in1.all() and in2.all())
        nuis_ok = bool(nuis_ok and ok1 and ok2 and in_m_iv.all() and in_r.all() and in1.all() and in2.all())
        y1v, y2v = y1a[va], y2a[va]
        Hv = y1v / p1 + y2v / p2 - (y1v * y2v) / (p1 * p2)
        H_oof[va] = Hv

        av = a[va].astype("float64")
        dyt_d1_base = -(p1_raw * (1.0 - p1_raw) * in1 / (p1 ** 2)) * (y1v - (y1v * y2v) / p2)
        dyt_d2_base = -(p2_raw * (1.0 - p2_raw) * in2 / (p2 ** 2)) * (y2v - (y1v * y2v) / p1)
        dyt_d1 = dyt_d1_base * (av / r_va)
        dyt_d2 = dyt_d2_base * (av / r_va)
        dyt_dr = -(av / (r_va ** 2)) * (Hv - m_oof[va]) * (r_raw * (1.0 - r_raw) * in_r)
        dyt_dr_ao = -(av / (r_va ** 2)) * Hv * (r_raw * (1.0 - r_raw) * in_r)
        dyt_dm = (1.0 - av / r_va) * (m_raw * (1.0 - m_raw) * in_m_iv)
        G1 = (Phi_n[va].T * dyt_d1) @ X_det[va] / n
        G2 = (Phi_n[va].T * dyt_d2) @ X_det[va] / n
        Gr = (Phi_n[va].T * dyt_dr) @ X_det[va] / n
        Gr_ao = (Phi_n[va].T * dyt_dr_ao) @ X_det[va] / n
        Gm = (Phi_n[va].T * dyt_dm) @ bx_n[va] / n
        if ok1:
            psi1 = np.zeros((n, 2))
            psi1[anc1] = ((y1a[anc1] - expit(X_det[anc1] @ th1))[:, None] * X_det[anc1]) @ invH1.T * (n / float(anc1.sum()))
            extra_infl += psi1 @ G1.T
            extra_infl_ao += psi1 @ G1.T
        if ok2:
            psi2 = np.zeros((n, 2))
            psi2[anc2] = ((y2a[anc2] - expit(X_det[anc2] @ th2))[:, None] * X_det[anc2]) @ invH2.T * (n / float(anc2.sum()))
            extra_infl += psi2 @ G2.T
            extra_infl_ao += psi2 @ G2.T
        if ok_rho:
            psir = np.zeros((n, 2))
            psir[tr] = ((a[tr].astype("float64") - expit(X_det[tr] @ th_rho))[:, None] * X_det[tr]) @ invH_rho.T * (n / float(tr.sum()))
            extra_infl += psir @ Gr.T
            extra_infl_ao += psir @ Gr_ao.T
        if ok_iv:
            extra_infl += psi_b_tr @ Gm.T
            psi_beta_avg += 0.5 * psi_b_tr

    a_flt = a.astype("float64")
    eta_bar_n = 0.5 * (eta_folds_n[0] + eta_folds_n[1])
    eta_bar_q = 0.5 * (eta_folds_q[0] + eta_folds_q[1])
    eta_bar_s = 0.5 * (eta_folds_s[0] + eta_folds_s[1])
    yt = m_oof + (a_flt / rho_oof) * (H_oof - m_oof)

    delta, info = solve_sieve_box(Phi_n, eta_bar_n, yt)
    psi_q = expit(eta_bar_q + Phi_q @ delta)
    psi_tmp = expit(eta_bar_n + Phi_n @ delta)
    Q_tmp = (Phi_n.T * (psi_tmp * (1.0 - psi_tmp))) @ Phi_n / n + info["lam"] * np.eye(K)
    W_bx = (Phi_n.T * (psi_tmp * (1.0 - psi_tmp))) @ bx_n / n
    proj_coef = np.linalg.solve(Q_tmp, W_bx)
    res_bq = bx_q - Phi_q @ proj_coef
    res_bs = bx_s - Phi_s @ proj_coef

    frame_target = panel_b_targets() if sharp_selective else None
    iv_metrics = eval_band_metrics(
        delta, info, nuis_ok, Phi_n, Phi_q, Phi_s,
        eta_bar_n, eta_bar_q, eta_bar_s, yt, extra_infl,
        psi_beta_avg, res_bq, res_bs, eta0_q, eta0_s, rng, projection_target=frame_target,
    )

    # Always compute weighted zero-offset AO comparator alongside IV-DR

    yt_ao = (a_flt / rho_oof) * H_oof
    d_ao, info_ao = solve_sieve_box(Phi_n, np.zeros(n), yt_ao)
    psi_q_ao = expit(Phi_q @ d_ao)
    ao_metrics = eval_band_metrics(
        d_ao, info_ao, rho_det_ok, Phi_n, Phi_q, Phi_s,
        np.zeros(n), np.zeros(len(X_QUAD)), np.zeros(len(X_SUP)), yt_ao, extra_infl_ao,
        None, None, None, eta0_q, eta0_s, (rng if sharp_selective else np.random.default_rng(90000000 + 10000 * K + rep)), projection_target=frame_target,
    )
    return (
        (psi_q, *iv_metrics),
        (psi_q_ao, *ao_metrics),
    )


def _summarize_curve_tuples(res_tuples, psi0_q, n_reps):
    C_mat = np.asarray([r[0] for r in res_tuples])
    val_cnt = sum(1 for r in res_tuples if r[1])
    pw_list = [r[2] for r in res_tuples]
    unif_list = [r[3] for r in res_tuples]
    w_pw_list = [r[4] for r in res_tuples if r[1]]
    w_unif_list = [r[5] for r in res_tuples if r[1]]
    iab = float(np.sum(W_QUAD * np.abs(C_mat.mean(axis=0) - psi0_q)))
    rimse = float(np.sqrt(np.sum(W_QUAD * np.mean((C_mat - psi0_q[None, :]) ** 2, axis=0))))
    return dict(
        iab=round(iab, 4), rimse=round(rimse, 4),
        valid_frac=round(val_cnt / float(n_reps), 3),
        pw_width=round(float(np.mean(w_pw_list)), 3) if w_pw_list else None,
        unif_width=round(float(np.mean(w_unif_list)), 3) if w_unif_list else None,
        pw_cp_uncond=round(float(np.mean(pw_list)), 3),
        unif_cp_uncond=round(float(np.mean(unif_list)), 3),
        pw_cp_cond=round(float(np.sum(pw_list) / max(val_cnt, 1)), 3),
        unif_cp_cond=round(float(np.sum(unif_list) / max(val_cnt, 1)), 3),
    )


def run_part1_growing_sieve(n_reps: int = 300) -> tuple[list[dict], dict]:
    eta0_q = eta0_nonpoly(X_QUAD)
    psi0_q = expit(eta0_q)
    eta0_s = eta0_nonpoly(X_SUP)
    out = []
    for n, K in [(750, 4), (2600, 6), (6500, 8)]:
        Phi_s = phi_cubic_bspline(X_SUP, K)
        zeta_K = float(np.max(np.linalg.norm(Phi_s, axis=1)))
        coef_ls = np.linalg.lstsq(Phi_s, eta0_s, rcond=None)[0]
        b_K = float(np.max(np.abs(eta0_s - Phi_s @ coef_ls)))
        tasks = [(n, K, r, False) for r in range(n_reps)]
        with ProcessPoolExecutor(max_workers=NW) as ex:
            res = list(ex.map(_p1_worker, tasks, chunksize=8))
        ivdr_sum = _summarize_curve_tuples([r[0] for r in res], psi0_q, n_reps)
        ao_sum = _summarize_curve_tuples([r[1] for r in res], psi0_q, n_reps)
        out.append(dict(
            n=n, K_n=K, basis="orthonormalised_clamped_cubic_bspline",
            zeta_Kn=round(zeta_K, 4), zero_offset_ols_grid_residual=round(b_K, 4), zero_offset_best_grid_error=round(grid_best_logit_error(Phi_s, eta0_s), 4),
            **ivdr_sum,
            ao_comparator=ao_sum,
        ))

    return out, run_panel_b(n_reps)


def run_panel_b(n_reps):
    # Selective-anchor projection-bias check (zh-PP1): b_K > 0 + strongly selective rho_0(x)
    eta_u_q = eta0_unimodal_sharp(X_QUAD)
    psi_u_q = expit(eta_u_q)
    eta_u_s = eta0_unimodal_sharp(X_SUP)
    Phi4_q = phi_cubic_bspline(X_QUAD, 4)
    Phi4_s = phi_cubic_bspline(X_SUP, 4)
    b_K_uni = float(np.max(np.abs(eta_u_s - Phi4_s @ np.linalg.lstsq(Phi4_s, eta_u_s, rcond=None)[0])))

    frame_target = panel_b_targets()

    def projection_summary(rows, target):
        # Each row's last two entries score the same issued band against its projection.
        projection_rows = [(r[0], r[1], r[6], r[7], r[4], r[5]) for r in rows]
        return _summarize_curve_tuples(projection_rows, expit(target[0]), n_reps)

    tasks_sel = [(4000, 4, r, True) for r in range(n_reps)]
    with ProcessPoolExecutor(max_workers=NW) as ex:
        res_sel = list(ex.map(_p1_worker, tasks_sel, chunksize=8))
    iv_truth_s = _summarize_curve_tuples([r[0] for r in res_sel], psi_u_q, n_reps)
    ao_truth_s = _summarize_curve_tuples([r[1] for r in res_sel], psi_u_q, n_reps)
    proj_check = dict(
        n=4000, K_n=4, zero_offset_ols_grid_residual=round(b_K_uni, 4), zero_offset_best_grid_error=round(grid_best_logit_error(Phi4_s, eta_u_s), 4),
        rho0_model="expit(-0.75 + 1.45 * x)",
        IV_DR=iv_truth_s,
        AO=ao_truth_s,
        vs_truth_psi0=dict(IV_DR=iv_truth_s, AO=ao_truth_s),
        # Preserve the common-frame point-error comparison used by existing readers.
        vs_population_px_kl_projection={
            method: {key: value for key, value in _summarize_curve_tuples(
                [r[index] for r in res_sel], expit(frame_target[0]), n_reps).items()
                if key in ("iab", "rimse")}
            for index, method in enumerate(("IV_DR", "AO"))},
        vs_method_population_kl_projection=dict(
            IV_DR=projection_summary([r[0] for r in res_sel], frame_target),
            AO=projection_summary([r[1] for r in res_sel], frame_target),
        ),
    )
    return proj_check


def _p2_worker(args):
    p0_base, k_vis, mode, rep = args
    n, rho0, K = 3000, 0.20, 4
    b0 = float(logit(p0_base))
    Phi_q = phi_cubic_bspline(X_QUAD, K)
    Phi_s = phi_cubic_bspline(X_SUP, K)
    eta0_q = -0.2 + 0.6 * X_QUAD - 0.45 * (X_QUAD ** 2 - 0.75)
    eta0_s = -0.2 + 0.6 * X_SUP - 0.45 * (X_SUP ** 2 - 0.75)
    eta_off_q = 0.15 - 0.15 * X_QUAD
    eta_off_s = 0.15 - 0.15 * X_SUP

    rng = np.random.default_rng(20270000 + int(100 * p0_base) * 1000 + k_vis * 100 + rep)
    x = rng.uniform(-1.5, 1.5, n)
    eta0_x = -0.2 + 0.6 * x - 0.45 * (x ** 2 - 0.75)
    z = rng.binomial(1, expit(eta0_x))
    a = rng.random(n) < rho0
    Y_a = np.zeros((n, k_vis), dtype="float64")
    for r in range(k_vis):
        sgn = 1.0 if (r % 2 == 0) else -1.0
        eta_pr = b0 + 0.35 * sgn * x + (0.0 if r == 0 else 0.75 * sgn * (x ** 2 - 0.75))
        Y_a[:, r] = np.where(a & (z == 1), rng.binomial(1, expit(eta_pr)), 0.0)

    fold = np.arange(n) % 2
    Phi_n = phi_cubic_bspline(x, K)
    X_lin = np.column_stack([np.ones(n), x])
    X_quad = np.column_stack([np.ones(n), x, x ** 2 - 0.75])
    H_oof = np.zeros(n)
    extra_infl = np.zeros((n, K))
    nuis_ok = True

    for j in (0, 1):
        tr, va = fold != j, fold == j
        n_va = int(va.sum())
        p_hat_va = np.zeros((n_va, k_vis), dtype="float64")
        p_raw_va = np.zeros((n_va, k_vis), dtype="float64")
        in_va = np.zeros((n_va, k_vis), dtype=bool)
        fit_cache = []
        for r in range(k_vis):
            comp_tr = (np.max(np.delete(Y_a[tr], r, axis=1), axis=1) > 0.5) & a[tr]
            use_quad = (r == 0) or (mode != "full_IE_only_v1_correct")
            X_des = X_quad if use_quad else X_lin
            th_r, invH_r, ok_r = fit_logit_newton(X_des[tr][comp_tr], Y_a[tr, r][comp_tr], ridge=1e-3)
            nuis_ok = nuis_ok and ok_r
            if not ok_r:
                prw = np.full(n_va, np.clip(float(np.mean(Y_a[tr, r][comp_tr])) if comp_tr.any() else 0.5, 0.05, 0.98))
            else:
                prw = expit(X_des[va] @ th_r)
            p_raw_va[:, r] = prw
            in_va[:, r] = (prw > 0.05) & (prw < 0.98)
            p_hat_va[:, r] = np.clip(prw, 0.05, 0.98)
            fit_cache.append((X_des, comp_tr, th_r, invH_r, ok_r))

        Yv = Y_a[va]
        use_pair = mode == "pairwise_IE_all_correct" or (
            mode == "adaptive_IE_all_correct" and float(np.median(np.min(p_hat_va, axis=1))) < 0.50
        )
        if use_pair:
            n_pairs = k_vis * (k_vis - 1) // 2
            pairs = []
            dH_dp = np.zeros((n_va, k_vis), dtype="float64")
            for r1 in range(k_vis):
                for r2 in range(r1 + 1, k_vis):
                    f1 = 1.0 - Yv[:, r1] / p_hat_va[:, r1]
                    f2 = 1.0 - Yv[:, r2] / p_hat_va[:, r2]
                    pairs.append(1.0 - f1 * f2)
                    dH_dp[:, r1] += -(Yv[:, r1] / (p_hat_va[:, r1] ** 2)) * f2 / float(n_pairs)
                    dH_dp[:, r2] += -(Yv[:, r2] / (p_hat_va[:, r2] ** 2)) * f1 / float(n_pairs)
            H_oof[va] = np.mean(pairs, axis=0)
        else:
            factors = 1.0 - Yv / p_hat_va
            H_oof[va] = 1.0 - np.prod(factors, axis=1)
            dH_dp = np.zeros((n_va, k_vis), dtype="float64")
            for r in range(k_vis):
                prod_other = np.prod(np.delete(factors, r, axis=1), axis=1)
                dH_dp[:, r] = -(Yv[:, r] / (p_hat_va[:, r] ** 2)) * prod_other

        av = a[va].astype("float64")
        for r in range(k_vis):
            X_des, comp_tr, th_r, invH_r, ok_r = fit_cache[r]
            if not ok_r:
                continue
            dyt_dth_r = (av / rho0) * dH_dp[:, r] * (p_raw_va[:, r] * (1.0 - p_raw_va[:, r]) * in_va[:, r])
            G_r = (Phi_n[va].T * dyt_dth_r) @ X_des[va] / n
            psi_r = np.zeros((n, X_des.shape[1]))
            tr_idx = np.where(tr)[0][comp_tr]
            psi_r[tr_idx] = ((Y_a[tr_idx, r] - expit(X_des[tr_idx] @ th_r))[:, None] * X_des[tr_idx]) @ invH_r.T * (n / float(len(tr_idx)))
            extra_infl += psi_r @ G_r.T

    eta_off_n = 0.15 - 0.15 * x
    m_off_n = expit(eta_off_n)
    yt = m_off_n + (a.astype("float64") / rho0) * (H_oof - m_off_n)
    delta, info = solve_sieve_box(Phi_n, eta_off_n, yt)
    psi_q = expit(eta_off_q + Phi_q @ delta)
    ok_ci, pwc, unc, wpw, wun = eval_band_metrics(
        delta, info, nuis_ok, Phi_n, Phi_q, Phi_s,
        eta_off_n, eta_off_q, eta_off_s, yt, extra_infl,
        None, None, None, eta0_q, eta0_s, rng,
    )
    return psi_q, info["boundary"], ok_ci, pwc, unc, wpw, wun


def run_part2_general_k_anchors(n_reps: int = 300) -> list[dict]:
    psi0_q = expit(-0.2 + 0.6 * X_QUAD - 0.45 * (X_QUAD ** 2 - 0.75))
    rows = []
    for p0_base in (0.70, 0.50, 0.30):
        for k_vis in (2, 3, 4):
            modes = ["full_IE_all_correct", "full_IE_only_v1_correct"]
            if k_vis >= 3:
                modes.extend(["pairwise_IE_all_correct", "adaptive_IE_all_correct"])
            for mode in modes:
                tasks = [(p0_base, k_vis, mode, r) for r in range(n_reps)]
                with ProcessPoolExecutor(max_workers=NW) as ex:
                    res = list(ex.map(_p2_worker, tasks, chunksize=16))
                C_mat = np.asarray([r[0] for r in res])
                bnd_hits = sum(1 for r in res if r[1])
                val_cnt = sum(1 for r in res if r[2])
                pw_list = [r[3] for r in res]
                unif_list = [r[4] for r in res]
                w_pw_list = [r[5] for r in res if r[2]]
                w_unif_list = [r[6] for r in res if r[2]]
                iab = float(np.sum(W_QUAD * np.abs(C_mat.mean(axis=0) - psi0_q)))
                rimse = float(np.sqrt(np.sum(W_QUAD * np.mean((C_mat - psi0_q[None, :]) ** 2, axis=0))))
                rows.append(dict(
                    p0_level=p0_base, k_visits=k_vis, estimator_mode=mode,
                    iab=round(iab, 4), rimse=round(rimse, 4),
                    boundary_hit_frac=round(bnd_hits / float(n_reps), 3),
                    valid_frac=round(val_cnt / float(n_reps), 3),
                    pw_width=round(float(np.mean(w_pw_list)), 3) if w_pw_list else None,
                    unif_width=round(float(np.mean(w_unif_list)), 3) if w_unif_list else None,
                    pw_cp_uncond=round(float(np.mean(pw_list)), 3),
                    unif_cp_uncond=round(float(np.mean(unif_list)), 3),
                    pw_cp_cond=round(float(np.sum(pw_list) / max(val_cnt, 1)), 3),
                    unif_cp_cond=round(float(np.sum(unif_list) / max(val_cnt, 1)), 3),
                ))
    return rows


def _fit_study1_iv_21(d: dict, tr_mask: np.ndarray) -> tuple[np.ndarray, bool, bool]:
    from scipy.optimize import minimize
    from scipy.special import log_expit

    x = d["x"]
    idx = tr_mask & (~d["a"])
    sel_tr = idx & d["s"]
    if sel_tr.sum() >= 10:
        rr_ws, _, _, _ = s1.fit_so_subset(x[sel_tr], d["mask"][sel_tr], d["y_opp"][sel_tr], d["log_e"][sel_tr], raw=False)
        warm_tr = rr_ws.x
    else:
        warm_tr = np.array([0.0, 0.0, 0.0, 0.0, -0.5, 0.0, 0.8])

    Bf = s1.bx(x[idx])
    Qf = s1.aq(x[idx], d["w"][idx])
    Ef = s1.eq(x[idx], d["w"][idx], d["u"][idx])
    sf = d["s"][idx].astype(float)
    mf, yf, tf = d["mask"][idx], d["y_opp"][idx], d["log_e"][idx]
    Df = np.stack((np.ones_like(tf), np.broadcast_to(x[idx, 0, None], tf.shape), tf), axis=2)
    Hf = yf.sum(axis=1) > 0
    iB, iA, igs = slice(0, 4), slice(4, 9), 9
    iE, ige, isig, iD = slice(10, 16), 16, 17, slice(18, 21)

    def nll_grad(theta):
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
        lam_iv = 1e-4 / max(float(len(Bf)), 1.0)
        return -float(ll.mean()) + 0.5 * lam_iv * float(np.sum(theta ** 2)), -sc.mean(axis=0) + lam_iv * theta

    init = np.zeros(21)
    init[iB] = warm_tr[:4]
    init[iA], _, _, _ = s1.fit_logistic_newton(Qf, sf)
    if mf.any():
        init[iE] = np.linalg.lstsq(Ef[mf], tf[mf], rcond=None)[0]
        init[isig] = np.log(max(0.15, float(np.std(tf[mf] - Ef[mf] @ init[iE]))))
    init[iD] = warm_tr[4:]
    bnds = [(-10.0, 10.0)] * 21
    bnds[igs], bnds[ige], bnds[isig] = (-6.0, 6.0), (-4.5, 4.5), (-3.0, 2.0)
    bnds[19], bnds[20] = (-5.0, 5.0), (0.001, 4.0)
    res_iv = minimize(nll_grad, init, jac=True, method="L-BFGS-B", bounds=bnds, options=dict(maxiter=300))
    ok4 = bool(res_iv.success and np.max(np.abs(res_iv.x[iB])) < 9.99)
    ok21 = bool(res_iv.success and all((lo + 1e-4) < val < (hi - 1e-4) for val, (lo, hi) in zip(res_iv.x, bnds)))
    return res_iv.x, ok4, ok21


def _p3a_worker(args):
    gs, ge, rep = args
    d = s1.generate_dataset(3000, gs, ge, 20260000 + int(gs * 1000) + int((ge + 1) * 100) + rep)
    opp_idx = np.where(~d["a"])[0]
    Qo = s1.aq(d["x"][opp_idx], d["w"][opp_idx])
    so_bin = d["s"][opp_idx].astype(float)
    th_prop, _, _, _ = s1.fit_logistic_newton(Qo, so_bin)
    sel_in_opp = d["s"][opp_idx]
    prop_sel = np.clip(expit(Qo @ th_prop)[sel_in_opp], 1e-3, 1.0)
    ww_ipw = 1.0 / ((1.0 - s1.RHO_0) * prop_sel)
    vis_opp = (~d["a"]) & d["s"]
    Xs, mask_s, ys, ts = d["x"][vis_opp], d["mask"][vis_opp], d["y_opp"][vis_opp], d["log_e"][vis_opp]
    rr_raw, _, _, _ = s1.fit_so_subset(Xs, mask_s, ys, ts, raw=True, weights=ww_ipw)
    rr_log, _, _, _ = s1.fit_so_subset(Xs, mask_s, ys, ts, raw=False, weights=ww_ipw)
    g4, g21, gtot = 0, 0, 0
    if rep < 25:
        fold = np.arange(3000) % 2
        for j in (0, 1):
            _, ok4, ok21 = _fit_study1_iv_21(d, fold != j)
            gtot += 1
            if not ok4:
                g4 += 1
            if not ok21:
                g21 += 1
    return expit(s1.B_QUAD @ rr_raw.x[:4]), expit(s1.B_QUAD @ rr_log.x[:4]), g4, g21, gtot


def _p3b_worker(rep):
    """Evaluate strict full-vector interiority gate vs deterministic zero-offset fallback (eta_IV=0, m_IV=0.5
    on boundary-hit folds, preserving consistency in Regimes 1-2 under correctly specified rho) in Study 3 at n=2000 across BOTH Case A & Case B.
    """
    n_s3 = 2000
    Phi_q3 = s3.sieve_basis(s3.X_QUAD, 4)
    Phi_s3 = s3.sieve_basis(s3.X_SUP, 4)
    Phi_pl3 = s3.sieve_basis(s3.X_PLOT, 4)
    rng = np.random.default_rng(20263000 + rep)
    xi = rng.standard_normal((n_s3, 250))
    d_wrong = s3.gen_arm_data(n_s3, False, rng)
    d_valid = s3.gen_arm_data(n_s3, True, rng)
    fold = np.arange(n_s3) % 2

    def _eval_strict_vs_zero_offset(d_cur, quad_flag, rho_mode):
        arm = s3.fit_arm_nuis(d_cur, quad_flag, fold, K=4)
        Phi = arm["Phi"]
        a = d_cur["a"]
        H = arm["H_p1_only"]
        rho_use = arm["rho_true"] if rho_mode == "true" else arm["rho_const"]
        det_ok = arm["det_p1_ok_flag"]
        yt_ivdr = arm["m_iv_oof"] + (a / rho_use) * (H - arm["m_iv_oof"])
        r_strict = s3.eval_sieve_curve(
            Phi, Phi_q3, Phi_s3, Phi_pl3,
            arm["eta_iv_n"], arm["eta_iv_q"], arm["eta_iv_g"], arm["eta_iv_pl"],
            yt_ivdr, bool(det_ok and arm["iv_ok_flag"]), (arm, rho_mode, False, fold, True, None), xi, c_lam=s3.C_LAM
        )
        if arm["iv_ok_flag"]:
            r_fb = r_strict
        else:
            m_half = np.full(n_s3, 0.5)
            yt_fb = m_half + (a / rho_use) * (H - m_half)
            r_fb = s3.eval_sieve_curve(
                Phi, Phi_q3, Phi_s3, Phi_pl3,
                np.zeros(n_s3), np.zeros(len(s3.X_QUAD)), np.zeros(len(s3.X_SUP)), np.zeros(len(s3.X_PLOT)),
                yt_fb, det_ok, (arm, rho_mode, False, fold, False, m_half), xi, c_lam=s3.C_LAM
            )
        return r_strict["valid_ci"], r_strict["pw_st"], r_strict["unif_st"], r_fb["valid_ci"], r_fb["pw_st"], r_fb["unif_st"]

    ca = _eval_strict_vs_zero_offset(d_wrong, False, "true")
    cb = _eval_strict_vs_zero_offset(d_valid, True, "const")
    return ca + cb


def run_part3_fairness_checks() -> dict:
    ipw_rows = []
    gate4_hits, gate21_hits, gate_total_folds = 0, 0, 0
    for gs, ge in [(0.0, 0.0), (1.0, 0.0), (1.0, 0.8), (2.0, 0.8)]:
        tasks = [(gs, ge, r) for r in range(100)]
        with ProcessPoolExecutor(max_workers=NW) as ex:
            res = list(ex.map(_p3a_worker, tasks, chunksize=10))
        C_raw = np.asarray([r[0] for r in res])
        C_log = np.asarray([r[1] for r in res])
        gate4_hits += sum(r[2] for r in res)
        gate21_hits += sum(r[3] for r in res)
        gate_total_folds += sum(r[4] for r in res)
        ipw_rows.append(dict(
            gamma_S=gs, gamma_E=ge,
            ipw_raw_iab=round(float(np.sum(s1.QWEIGHT * np.abs(C_raw.mean(axis=0) - s1.PSI0_QUAD))), 4),
            ipw_raw_rimse=round(float(np.sqrt(np.sum(s1.QWEIGHT * np.mean((C_raw - s1.PSI0_QUAD[None, :]) ** 2, axis=0)))), 4),
            ipw_log_iab=round(float(np.sum(s1.QWEIGHT * np.abs(C_log.mean(axis=0) - s1.PSI0_QUAD))), 4),
            ipw_log_rimse=round(float(np.sqrt(np.sum(s1.QWEIGHT * np.mean((C_log - s1.PSI0_QUAD[None, :]) ** 2, axis=0)))), 4),
        ))

    reps_s3 = 200
    with ProcessPoolExecutor(max_workers=NW) as ex:
        res_b = list(ex.map(_p3b_worker, range(reps_s3), chunksize=10))
    return dict(
        study1_ipw_log_vs_raw=ipw_rows,
        study1_ivdr_interiority_gate=dict(
            evaluated_folds=gate_total_folds,
            occ4_gate_failures=gate4_hits,
            all21_gate_failures=gate21_hits,
        ),
        study3_n2000_zero_offset_fallback=dict(
            replications=reps_s3,
            case_a_strict_valid_frac=round(sum(1 for r in res_b if r[0]) / float(reps_s3), 3),
            case_a_strict_pw_cp_uncond=round(float(np.mean([r[1] for r in res_b])), 3),
            case_a_strict_unif_cp_uncond=round(float(np.mean([r[2] for r in res_b])), 3),
            case_a_fallback_valid_frac=round(sum(1 for r in res_b if r[3]) / float(reps_s3), 3),
            case_a_fallback_pw_cp_uncond=round(float(np.mean([r[4] for r in res_b])), 3),
            case_a_fallback_unif_cp_uncond=round(float(np.mean([r[5] for r in res_b])), 3),
            case_b_strict_valid_frac=round(sum(1 for r in res_b if r[6]) / float(reps_s3), 3),
            case_b_strict_pw_cp_uncond=round(float(np.mean([r[7] for r in res_b])), 3),
            case_b_strict_unif_cp_uncond=round(float(np.mean([r[8] for r in res_b])), 3),
            case_b_fallback_valid_frac=round(sum(1 for r in res_b if r[9]) / float(reps_s3), 3),
            case_b_fallback_pw_cp_uncond=round(float(np.mean([r[10] for r in res_b])), 3),
            case_b_fallback_unif_cp_uncond=round(float(np.mean([r[11] for r in res_b])), 3),
        ),
    )




def _p4_worker(args):
    """2x2 factorial isolating sieve approximation error (b_K = 0 vs b_K > 0)
    from anchor propensity selectivity (constant rho_0 = 0.35 vs expit(-0.75 + 1.45*x))
    at n = 4000, K_n = 4 orthonormalised clamped cubic B-splines.
    """
    n, K, rep, bk_pos, selective_rho = args
    Phi_q = phi_cubic_bspline(X_QUAD, K)
    Phi_s = phi_cubic_bspline(X_SUP, K)
    bx_q = s3.bx_fn(X_QUAD, True)
    bx_s = s3.bx_fn(X_SUP, True)

    # When bk_pos is False, construct eta0 exactly inside span(Phi_4) so b_4 = 0!
    w_span = np.array([0.15, -0.55, 0.70, -0.35], dtype=float)
    if bk_pos:
        eta0_q = eta0_unimodal_sharp(X_QUAD)
        eta0_s = eta0_unimodal_sharp(X_SUP)
    else:
        eta0_q = Phi_q @ w_span
        eta0_s = Phi_s @ w_span

    seed_base = 20296000 + (10000 if bk_pos else 0) + (5000 if selective_rho else 0) + rep
    rng = np.random.default_rng(seed_base)
    x = rng.uniform(-1.5, 1.5, n)
    Phi_n = phi_cubic_bspline(x, K)
    eta0_x = eta0_unimodal_sharp(x) if bk_pos else (Phi_n @ w_span)
    z = rng.binomial(1, expit(eta0_x))
    rho_true = expit(-0.75 + 1.45 * x) if selective_rho else np.full(n, 0.35)
    a = rng.random(n) < rho_true
    y1a = np.where(a & (z == 1), rng.binomial(1, expit(0.65 + 0.35 * x)), 0).astype("float64")
    y2a = np.where(a & (z == 1), rng.binomial(1, expit(0.70 - 0.30 * x)), 0).astype("float64")

    w_iv = rng.uniform(-1.5, 1.5, n)
    pi_z = expit(-0.20 + 0.40 * x - 0.30 * (x ** 2 - 0.75) + 1.15 * w_iv + 1.25 * z)
    s_opp = ((rng.random(n) < pi_z) & (~a)).astype("float64")
    u_iv = rng.uniform(-1.5, 1.5, (n, 2))
    L_mat = 0.15 + 0.30 * x[:, None] + 0.25 * w_iv[:, None] + 0.85 * u_iv + 0.90 * z[:, None] + rng.normal(0.0, 0.55, (n, 2))
    y_opp = ((rng.random((n, 2)) < expit(-0.25 + 0.30 * x[:, None] + 0.90 * L_mat)) & (z[:, None] == 1) & (s_opp[:, None] > 0.5)).astype("float64")
    arm_dict = dict(x=x, w=w_iv, u=u_iv, a=a.astype("float64"), s=s_opp, L=L_mat, y_opp=y_opp)

    fold = np.arange(n) % 2
    X_det = np.column_stack([np.ones(n), x])
    bx_n = s3.bx_fn(x, True)
    H_oof = np.zeros(n)
    m_oof = np.zeros(n)
    rho_oof = np.zeros(n)
    eta_folds_n, eta_folds_q = [], []
    for j in (0, 1):
        tr, va = fold != j, fold == j
        warm_so, _ = s3.fit_so_curve(x, L_mat, y_opp, tr & (s_opp > 0.5) & (~a), quad=True)
        b_iv, _, _ = s3.fit_iv_working_and_infl(arm_dict, tr, quad=True, warm_so=warm_so)
        eta_folds_n.append(bx_n @ b_iv)
        eta_folds_q.append(bx_q @ b_iv)
        m_oof[va] = np.clip(expit(bx_n[va] @ b_iv), 1e-4, 1.0 - 1e-4)
        th_rho, _, _ = fit_logit_newton(X_det[tr], a[tr].astype("float64"))
        rho_oof[va] = np.clip(expit(X_det[va] @ th_rho), 0.05, 0.95)
        anc1 = tr & a & (y2a > 0.5)
        anc2 = tr & a & (y1a > 0.5)
        th1, _, _ = fit_logit_newton(X_det[anc1], y1a[anc1])
        th2, _, _ = fit_logit_newton(X_det[anc2], y2a[anc2])
        p1 = np.clip(expit(X_det[va] @ th1), 0.05, 0.98)
        p2 = np.clip(expit(X_det[va] @ th2), 0.05, 0.98)
        H_oof[va] = y1a[va] / p1 + y2a[va] / p2 - (y1a[va] * y2a[va]) / (p1 * p2)

    a_flt = a.astype("float64")
    eta_bar_n = 0.5 * (eta_folds_n[0] + eta_folds_n[1])
    eta_bar_q = 0.5 * (eta_folds_q[0] + eta_folds_q[1])
    yt = m_oof + (a_flt / rho_oof) * (H_oof - m_oof)
    yt_ao = (a_flt / rho_oof) * H_oof

    d_iv, _ = solve_sieve_box(Phi_n, eta_bar_n, yt)
    d_ao, _ = solve_sieve_box(Phi_n, np.zeros(n), yt_ao)
    return expit(eta_bar_q + Phi_q @ d_iv), expit(Phi_q @ d_ao)


def run_part4_2x2_selectivity_vs_bk(n_reps: int = 100) -> dict:
    """2x2 factorial across {b_4 = 0, b_4 > 0} x {constant rho_0 = 0.35, selective rho_0(x)}."""
    Phi_q = phi_cubic_bspline(X_QUAD, 4)
    Phi_s = phi_cubic_bspline(X_SUP, 4)
    w_span = np.array([0.15, -0.55, 0.70, -0.35], dtype=float)
    cells_out = []
    for bk_pos in (False, True):
        eta0_q = eta0_unimodal_sharp(X_QUAD) if bk_pos else (Phi_q @ w_span)
        eta0_s = eta0_unimodal_sharp(X_SUP) if bk_pos else (Phi_s @ w_span)
        psi0_q = expit(eta0_q)
        b_K = float(np.max(np.abs(eta0_s - Phi_s @ np.linalg.lstsq(Phi_s, eta0_s, rcond=None)[0])))
        # Population P_X-KL projection onto span(Phi_4)
        def _kl_obj(d_v):
            et = Phi_q @ d_v
            return float(np.sum(W_QUAD * (np.logaddexp(0.0, et) - psi0_q * et)))
        res_kl = minimize(_kl_obj, np.zeros(4), method="BFGS")
        psi_proj_q = expit(Phi_q @ res_kl.x)

        for sel_rho in (False, True):
            tasks = [(4000, 4, r, bk_pos, sel_rho) for r in range(n_reps)]
            with ProcessPoolExecutor(max_workers=NW) as ex:
                res = list(ex.map(_p4_worker, tasks, chunksize=8))
            def _m_stat(idx, target_q):
                C = np.asarray([r[idx] for r in res])
                return dict(
                    iab=round(float(np.sum(W_QUAD * np.abs(C.mean(axis=0) - target_q))), 4),
                    rimse=round(float(np.sqrt(np.sum(W_QUAD * np.mean((C - target_q[None, :]) ** 2, axis=0)))), 4),
                )
            cells_out.append(dict(
                n=4000, K_n=4, replications=n_reps,
                b_K_regime="b_4 > 0 (unimodal non-spline)" if bk_pos else "b_4 = 0 (exact cubic B-spline)",
                zero_offset_ols_grid_residual=round(b_K, 4), zero_offset_best_grid_error=round(grid_best_logit_error(Phi_s, eta0_s), 4),
                anchor_design="selective expit(-0.75 + 1.45*x)" if sel_rho else "constant rho_0 = 0.35",
                vs_true_psi0=dict(IV_DR=_m_stat(0, psi0_q), AO=_m_stat(1, psi0_q)),
                vs_px_kl_projection=dict(IV_DR=_m_stat(0, psi_proj_q), AO=_m_stat(1, psi_proj_q)),
            ))
    return dict(cells=cells_out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-file", "--out", dest="out_file", type=Path, default=Path("experiment/i1_i2/iv_dr_growing_sieve_func_mc.json"))
    parser.add_argument("--reps", type=int, default=300)
    parser.add_argument("--workers", type=int, default=None, help="Optional worker override.")
    parser.add_argument("--population-only", action="store_true", help="Print B-spline approximation benchmarks and exit.")
    parser.add_argument("--part4-only", action="store_true", help="Run only Part 4 (2x2 b_K x anchor selectivity) and merge into existing JSON.")
    parser.add_argument("--panel-b-only", action="store_true", help="Write a standalone Panel B result.")
    parser.add_argument("--panel-b-merge", action="store_true", help="Recompute Panel B and merge into main JSON.")
    parser.add_argument("--table-d3-only", action="store_true", help="Run Panel A + Panel B (Table D.3) and save JSON.")
    args = parser.parse_args()
    global NW
    if args.workers is not None:
        NW = max(1, args.workers)
    if args.panel_b_merge:
        out_p = args.out_file if args.out_file.is_absolute() else (PKG_ROOT / args.out_file)
        pb = run_panel_b(args.reps)
        doc = json.loads(out_p.read_text(encoding="utf-8"))
        doc["selective_anchor_projection_bias_check"] = pb
        script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        doc["provenance"]["script_sha256"] = script_sha
        doc["provenance"]["shipped_script_sha256"] = script_sha
        out_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        print(f"Merged Panel B into {out_p}")
        return
    if args.panel_b_only:
        if args.out_file == Path("experiment/i1_i2/iv_dr_growing_sieve_func_mc.json"):
            parser.error("Set --out to a separate Panel B output file")
        started = time.time()
        out = dict(replications=args.reps, multiplier_draws=250,
                   metric=run_panel_b(args.reps), elapsed_seconds=time.time()-started)
        args.out_file.parent.mkdir(parents=True, exist_ok=True)
        args.out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
        return
    if args.population_only:
        for n_v, K_v in [(750, 4), (2600, 6), (6500, 8)]:
            Ps = phi_cubic_bspline(X_SUP, K_v)
            es = eta0_nonpoly(X_SUP)
            bk = float(np.max(np.abs(es - Ps @ np.linalg.lstsq(Ps, es, rcond=None)[0])))
            print(json.dumps({'n': n_v, 'K_n': K_v, 'zero_offset_ols_grid_residual': round(bk, 4), 'zero_offset_best_grid_error': round(grid_best_logit_error(Ps, es), 4)}))
        return
    if args.part4_only:
        out_p = args.out_file if args.out_file.is_absolute() else (PKG_ROOT / args.out_file)
        p4 = run_part4_2x2_selectivity_vs_bk(n_reps=args.reps)
        doc = json.loads(out_p.read_text(encoding="utf-8"))
        doc.setdefault("metadata", {})["selectivity_vs_approx_2x2_audit"] = p4
        script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        doc["provenance"]["shipped_script_sha256"] = script_sha
        out_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        print(f"Merged Part 4 (2x2 selectivity vs b_K) into {out_p}")
        return

    if args.table_d3_only:
        t0 = time.time()
        p1, proj_chk = run_part1_growing_sieve(n_reps=args.reps)
        script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        out_p = args.out_file if args.out_file.is_absolute() else (PKG_ROOT / args.out_file)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        doc = dict(
            provenance=dict(
                script=Path(__file__).name,
                script_sha256=script_sha,
                shipped_script_sha256=script_sha,
                python=sys.version.split()[0],
                utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                replications=args.reps,
                basis="orthonormalised_clamped_cubic_bspline",
            ),
            elapsed_sec=round(time.time() - t0, 2),
            growing_sieve_nonpoly_results=p1,
            selective_anchor_projection_bias_check=proj_chk,
        )
        out_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        print(f"Saved Table D.3 results -> {out_p} in {doc['elapsed_sec']}s")
        return

    t0 = time.time()
    p1, proj_chk = run_part1_growing_sieve(n_reps=args.reps)
    print(f"Part 1 done at {time.time()-t0:.1f}s")
    p2 = run_part2_general_k_anchors(n_reps=args.reps)
    print(f"Part 2 done at {time.time()-t0:.1f}s")
    p3 = run_part3_fairness_checks()
    print(f"Part 3 done at {time.time()-t0:.1f}s")

    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    doc = dict(
        provenance=dict(
            script=Path(__file__).name,
            script_sha256=script_sha,
            shipped_script_sha256=script_sha,
            python=sys.version.split()[0],
            utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            replications=args.reps,
            basis="orthonormalised_clamped_cubic_bspline",
        ),
        elapsed_sec=round(time.time() - t0, 2),
        growing_sieve_nonpoly_results=p1,
        selective_anchor_projection_bias_check=proj_chk,
        general_k_anchor_results=p2,
        comparator_fairness_checks=p3,
        metadata=dict(selectivity_vs_approx_2x2_audit=run_part4_2x2_selectivity_vs_bk(n_reps=min(args.reps, 100))),
    )
    out_p = args.out_file if args.out_file.is_absolute() else (PKG_ROOT / args.out_file)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(f"Saved {out_p} in {doc['elapsed_sec']}s")


if __name__ == "__main__":
    main()
