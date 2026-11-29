#!/usr/bin/env python3
"""Simulation Study 2: Nonlinear conditional occupancy curve psi_0(x) = P(Z=1 | X=x)
recovery under visit-specific anchor detection misspecification using penalized
Offset-Calibrated Orthogonal Logistic Sieve IV-DR versus collapsed-visit D/q sieve regression.

Simulation design and methodological guarantees:
  1. Strongly convex vanishing-ridge L2 penalty lam_n = c_lam / n (c_lam = 0.5, matching manuscript)
     on ALL sieve coordinates (including intercept) over compact box [-M_bound, M_bound]^K.
  2. Complete nuisance failure propagation (`nuis_ok` from conditional-logistic sighting fits
     on both folds) into `valid_ci`, reporting `nuis_failures` and `boundary_hits` explicitly,
     and returning an explicit invalid state (`ok=False`, NaN inverse Hessian) on singular fits.
  3. Exact cross-fitted stacked M-estimation influence functions for BOTH IV-DR and D/q,
     including optional second-stage observation weights `w_sieve` across the inverse Hessian,
     plug-in score, and first-stage cross-derivative propagation.
  4. Separate 256-node Gauss-Legendre quadrature on (-1.5, 1.5) for L_2(P_X) integration
     (IAB, RIMSE, integrated Pointwise CP) and 257-node endpoint-inclusive uniform mesh
     on [-1.5, 1.5] for simultaneous confidence band supremum (Uniform CP), plus SHA256 provenance.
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
from scipy.special import expit

C_LAM = 0.5
M_BOUND = 12.0
RHO_0 = 0.30

# 256-node Gauss-Legendre quadrature on (-1.5, 1.5) for L_2(P_X) integration
qnodes, qw = np.polynomial.legendre.leggauss(256)
X_QUAD = 1.5 * qnodes
W_QUAD = qw / 2.0

# 257-node endpoint-inclusive uniform grid on [-1.5, 1.5] for simultaneous band supremum
X_SUP = np.linspace(-1.5, 1.5, 257)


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
    return expit(-0.2 + 0.6 * x - 0.45 * (x ** 2 - 0.75))


def p01_fn(x: np.ndarray) -> np.ndarray:
    return expit(0.25 + 0.50 * x - 0.85 * (x ** 2 - 0.75))


def p02_fn(x: np.ndarray) -> np.ndarray:
    return expit(0.35 - 0.45 * x + 0.85 * (x ** 2 - 0.75))


def shrinking_bounds(m_tr: int, k_visits: int = 2) -> tuple[float, float]:
    """Shrinking probability bounds (a_{p,m}, a_{rho,m}) in Supplementary eq. (eq:shrinking-overlap)."""
    m_eff = max(int(m_tr), 2)
    a_p = min(0.01 * float(np.log(m_eff)) / (m_eff ** (1.0 / (2.0 * k_visits))), 0.25)
    a_rho = min(0.01 * float(np.log(m_eff)) / float(np.sqrt(m_eff)), 0.25)
    return float(a_p), float(a_rho)


PSI0_QUAD = psi0_fn(X_QUAD)
LOGIT_PSI0_QUAD = np.log(PSI0_QUAD / (1.0 - PSI0_QUAD))
PSI0_SUP = psi0_fn(X_SUP)
LOGIT_PSI0_SUP = np.log(PSI0_SUP / (1.0 - PSI0_SUP))


def sieve_basis(x: np.ndarray, K: int) -> np.ndarray:
    """Scaled Legendre polynomial sieve basis on [-1.5, 1.5] of dimension K."""
    u = x / 1.5
    cols = [np.ones_like(u), u]
    if K >= 3:
        cols.append(0.5 * (3.0 * u ** 2 - 1.0))
    if K >= 4:
        cols.append(0.5 * (5.0 * u ** 3 - 3.0 * u))
    if K >= 5:
        cols.append(0.125 * (35.0 * u ** 4 - 30.0 * u ** 2 + 3.0))
    return np.column_stack(cols[:K])


def det_basis(x: np.ndarray, correct: bool) -> np.ndarray:
    if correct:
        return np.column_stack((np.ones_like(x), x, x ** 2 - 0.75))
    return np.column_stack((np.ones_like(x), x))


def fit_cond_logit(X: np.ndarray, y: np.ndarray, w_obs: np.ndarray | None = None, ridge: float = 1e-6) -> tuple[np.ndarray, np.ndarray, bool]:
    """Fit damped-Newton conditional logistic regression with tiny vanishing ridge.
    Returns (theta, inv_hessian, ok) where ok requires optimizer convergence, interior solution,
    and a well-conditioned invertible Hessian (returning NaN inv_hessian and ok=False when singular).
    """
    n, k = X.shape
    nan_H = np.full((k, k), np.nan)
    if n < k + 2:
        return np.zeros(k), nan_H, False
    w = np.ones(n) if w_obs is None else w_obs
    w_sum = float(np.sum(w))
    if not np.isfinite(w_sum) or w_sum <= 0.0:
        return np.zeros(k), nan_H, False
    lam = ridge / max(w_sum, 1.0)
    th = np.zeros(k)
    M_th = 8.0
    grad = np.zeros(k)
    for _ in range(45):
        eta = X @ th
        p = expit(eta)
        grad = -(X.T @ (w * (y - p))) / w_sum + lam * th
        if float(np.max(np.abs(grad))) < 1e-11:
            break
        H = (X.T * (w * p * (1.0 - p))) @ X / w_sum + lam * np.eye(k)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            return th, nan_H, False
        cur = float(np.sum(w * (np.logaddexp(0.0, eta) - y * eta)) / w_sum + 0.5 * lam * np.sum(th ** 2))
        al = 1.0
        accepted = False
        while al >= 1e-6:
            cand = np.clip(th - al * step, -M_th, M_th)
            ec = X @ cand
            closs = float(np.sum(w * (np.logaddexp(0.0, ec) - y * ec)) / w_sum + 0.5 * lam * np.sum(cand ** 2))
            if closs <= cur - 1e-4 * float(grad @ (th - cand)):
                th = cand
                accepted = True
                break
            al *= 0.5
        if not accepted:
            break
        if np.max(np.abs(th)) >= M_th - 1e-7:
            p = expit(X @ th)
            grad = -(X.T @ (w * (y - p))) / w_sum + lam * th
            pg = np.where((th <= -M_th + 1e-7) & (grad > 0), 0.0,
                 np.where((th >= M_th - 1e-7) & (grad < 0), 0.0, grad))
            if float(np.max(np.abs(pg))) < 1e-8:
                break
    p = expit(X @ th)
    grad = -(X.T @ (w * (y - p))) / w_sum + lam * th
    pg = np.where((th <= -M_th + 1e-7) & (grad > 0), 0.0,
         np.where((th >= M_th - 1e-7) & (grad < 0), 0.0, grad))
    opt_ok = bool(float(np.max(np.abs(pg))) < 1e-7)
    H = (X.T * (w * p * (1.0 - p))) @ X / w_sum + lam * np.eye(k)
    cond_H = float(np.linalg.cond(H))
    if not np.isfinite(cond_H) or cond_H > 1e10:
        return th, nan_H, False
    try:
        inv_H = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return th, nan_H, False
    at_b = bool(np.max(np.abs(th)) >= M_th - 1e-4)
    return th, inv_H, bool(opt_ok and (not at_b))


def solve_sieve_offset_logit(
    Phi: np.ndarray,
    eta_off: np.ndarray,
    y_tilde: np.ndarray,
    w_obs: np.ndarray | None = None,
    c_lam: float = C_LAM,
    M_bound: float = M_BOUND,
    tol: float = 1e-10,
) -> tuple[np.ndarray, dict]:
    """Coercive vanishing-ridge offset-tilted sieve logistic solver over [-M_bound, M_bound]^K."""
    n, K = Phi.shape
    w = np.ones(n) if w_obs is None else w_obs
    W_tot = float(np.sum(w))
    lam = c_lam / max(W_tot, 1.0)
    delta = np.zeros(K)

    def loss_and_grad(d: np.ndarray):
        eta = eta_off + Phi @ d
        loss = float(np.sum(w * (np.logaddexp(0.0, eta) - y_tilde * eta)) / W_tot + 0.5 * lam * np.sum(d ** 2))
        p = expit(eta)
        unpen_g = (Phi.T @ (w * (p - y_tilde))) / W_tot
        pen_g = unpen_g + lam * d
        return loss, pen_g, unpen_g, p

    for _ in range(60):
        cur_loss, grad, _, p = loss_and_grad(delta)
        if float(np.max(np.abs(grad))) < tol:
            break
        wt = w * p * (1.0 - p)
        H = (Phi.T * wt) @ Phi / W_tot + lam * np.eye(K)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H + 1e-10 * np.eye(K), grad, rcond=None)[0]
        alpha = 1.0
        accepted = False
        while alpha >= 1e-6:
            cand = np.clip(delta - alpha * step, -M_bound, M_bound)
            cand_loss, _, _, _ = loss_and_grad(cand)
            if cand_loss <= cur_loss - 1e-4 * float(grad @ (delta - cand)):
                delta = cand
                accepted = True
                break
            alpha *= 0.5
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
    unpen_grad_inf = float(np.max(np.abs(unpen_g)))
    interior_root = bool(opt_ok and (not boundary_hit) and (pen_grad_inf < 1e-7))
    return delta, dict(
        opt_ok=opt_ok,
        boundary_hit=boundary_hit,
        interior_root=interior_root,
        pen_grad_inf=pen_grad_inf,
        unpen_grad_inf=unpen_grad_inf,
        lam=lam,
    )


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


def eval_curve_inference(
    Phi: np.ndarray,
    Phi_quad: np.ndarray,
    Phi_sup: np.ndarray,
    eta_off: np.ndarray,
    eta_off_quad: np.ndarray,
    eta_off_sup: np.ndarray,
    y_tilde: np.ndarray,
    extra_infl: np.ndarray | None,
    nuis_ok: bool,
    rng_boot: np.random.Generator,
    n_boot: int = 300,
    c_lam: float = C_LAM,
    w_obs: np.ndarray | None = None,
) -> dict:
    n, K = Phi.shape
    w_sv = np.ones(n) if w_obs is None else np.asarray(w_obs, dtype=float)
    W_sv = max(float(np.sum(w_sv)), 1.0)
    delta, info = solve_sieve_offset_logit(Phi, eta_off, y_tilde, w_obs=w_sv, c_lam=c_lam)
    eta_hat = eta_off + Phi @ delta
    psi_hat_n = expit(eta_hat)
    eta_quad = eta_off_quad + Phi_quad @ delta
    psi_quad = expit(eta_quad)
    eta_sup = eta_off_sup + Phi_sup @ delta

    w = w_sv * psi_hat_n * (1.0 - psi_hat_n)
    Q = (Phi.T * w) @ Phi / W_sv + info["lam"] * np.eye(K)
    cond_Q = float(np.linalg.cond(Q))
    cov_ok = bool(np.isfinite(cond_Q) and cond_Q <= 1e10)
    valid_ci = bool(nuis_ok and info["interior_root"] and cov_ok)

    if not cov_ok:
        return dict(
            psi_quad=psi_quad, info=info, nuis_ok=nuis_ok, valid_ci=False,
            pw_cov_plug=np.zeros(len(Phi_quad)), unif_cov_plug=False,
            pw_cov_stack=np.zeros(len(Phi_quad)), unif_cov_stack=False,
            pw_width_plug=float("nan"), unif_width_plug=float("nan"),
            pw_width_stack=float("nan"), unif_width_stack=float("nan"),
        )

    Q_inv = np.linalg.inv(Q)
    u = y_tilde - psi_hat_n
    L_plug = Phi * (w_sv * u * (n / W_sv))[:, None] - info["lam"] * delta[None, :]
    L_plug = L_plug - L_plug.mean(axis=0)
    Omega_plug = (L_plug.T @ L_plug) / n
    V_plug = Q_inv @ Omega_plug @ Q_inv / n
    se_quad_plug = np.sqrt(np.maximum(np.sum((Phi_quad @ V_plug) * Phi_quad, axis=1), 1e-14))
    se_sup_plug = np.sqrt(np.maximum(np.sum((Phi_sup @ V_plug) * Phi_sup, axis=1), 1e-14))

    xi = rng_boot.standard_normal((n, n_boot))
    boot_scores = (L_plug.T @ xi) / n
    boot_eta_sup = Phi_sup @ (Q_inv @ boot_scores)
    sup_t_plug = np.max(np.abs(boot_eta_sup) / se_sup_plug[:, None], axis=0)
    c_unif_plug = float(np.quantile(sup_t_plug, 0.95))

    pw_plug = (np.abs(eta_quad - LOGIT_PSI0_QUAD) <= 1.96 * se_quad_plug).astype(float)
    unif_plug = bool(np.all(np.abs(eta_sup - LOGIT_PSI0_SUP) <= c_unif_plug * se_sup_plug))

    out = dict(
        psi_quad=psi_quad,
        info=info,
        nuis_ok=nuis_ok,
        valid_ci=valid_ci,
        pw_cov_plug=pw_plug if valid_ci else np.zeros_like(pw_plug),
        unif_cov_plug=unif_plug if valid_ci else False,
        pw_cov_plug_cond=pw_plug,
        unif_cov_plug_cond=unif_plug,
        pw_width_plug=_ci_mesh_width(eta_sup, se_sup_plug, 1.96) if valid_ci else float("nan"),
        unif_width_plug=_ci_mesh_width(eta_sup, se_sup_plug, c_unif_plug) if valid_ci else float("nan"),
        pw_width_stack=float("nan"), unif_width_stack=float("nan"),
    )

    if extra_infl is not None:
        L_stack = L_plug + extra_infl
        L_stack = L_stack - L_stack.mean(axis=0)
        Omega_st = (L_stack.T @ L_stack) / n
        V_st = Q_inv @ Omega_st @ Q_inv / n
        se_quad_st = np.sqrt(np.maximum(np.sum((Phi_quad @ V_st) * Phi_quad, axis=1), 1e-14))
        se_sup_st = np.sqrt(np.maximum(np.sum((Phi_sup @ V_st) * Phi_sup, axis=1), 1e-14))
        boot_scores_st = (L_stack.T @ xi) / n
        boot_eta_sup_st = Phi_sup @ (Q_inv @ boot_scores_st)
        sup_t_st = np.max(np.abs(boot_eta_sup_st) / se_sup_st[:, None], axis=0)
        c_unif_st = float(np.quantile(sup_t_st, 0.95))
        pw_st = (np.abs(eta_quad - LOGIT_PSI0_QUAD) <= 1.96 * se_quad_st).astype(float)
        unif_st = bool(np.all(np.abs(eta_sup - LOGIT_PSI0_SUP) <= c_unif_st * se_sup_st))
        out.update(
            pw_cov_stack=pw_st if valid_ci else np.zeros_like(pw_st),
            unif_cov_stack=unif_st if valid_ci else False,
            pw_cov_stack_cond=pw_st,
            unif_cov_stack_cond=unif_st,
            pw_width_stack=_ci_mesh_width(eta_sup, se_sup_st, 1.96) if valid_ci else float("nan"),
            unif_width_stack=_ci_mesh_width(eta_sup, se_sup_st, c_unif_st) if valid_ci else float("nan"),
        )
    return out


def compute_regime_fit(
    x: np.ndarray,
    a: np.ndarray,
    y1: np.ndarray,
    y2: np.ndarray,
    K: int,
    c1_ok: bool,
    c2_ok: bool,
    w_tr_nuis: np.ndarray | None = None,
    w_sieve: np.ndarray | None = None,
    c_lam: float = C_LAM,
):
    """Exact cross-fitted pipeline propagating conditional-logit `ok` status (`nuis_ok`)
    and returning analytical stacked influence scores for both IV-DR and D/q under general
    first-stage (`w_tr_nuis`) and second-stage (`w_sieve`) observation weights.
    """
    n = len(x)
    w_tr = np.ones(n) if w_tr_nuis is None else np.asarray(w_tr_nuis, dtype=float)
    w_sv = np.ones(n) if w_sieve is None else np.asarray(w_sieve, dtype=float)
    W_sv = max(float(np.sum(w_sv)), 1.0)
    d_any = ((y1 + y2) > 0.5).astype(float)
    Phi = sieve_basis(x, K)
    eta_off = 0.2 - 0.2 * x
    m_off = expit(eta_off)
    fold = np.arange(n) % 2

    X1 = det_basis(x, c1_ok)
    X2 = det_basis(x, c2_ok)
    H_oof = np.zeros(n)
    Dq_oof = np.zeros(n)
    extra_ivdr = np.zeros((n, K))
    extra_dq = np.zeros((n, K))
    nuis_ok = True
    nuis_ok_dq = True

    for j in (0, 1):
        tr = fold != j
        va = fold == j
        m_tr1 = tr & (a > 0.5) & (y2 > 0.5)
        m_tr2 = tr & (a > 0.5) & (y1 > 0.5)
        th1, invH1, ok1 = fit_cond_logit(X1[m_tr1], y1[m_tr1], w_obs=w_tr[m_tr1])
        th2, invH2, ok2 = fit_cond_logit(X2[m_tr2], y2[m_tr2], w_obs=w_tr[m_tr2])
        a_p, _ = shrinking_bounds(int((tr & (a > 0.5)).sum()), k_visits=2)

        eta1_va = X1[va] @ th1
        eta2_va = X2[va] @ th2
        p1_va = expit(eta1_va)
        p2_va = expit(eta2_va)
        in1 = (p1_va > a_p) & (p1_va < 1.0 - a_p)
        in2 = (p2_va > a_p) & (p2_va < 1.0 - a_p)
        p1_c = np.clip(p1_va, a_p, 1.0 - a_p)
        p2_c = np.clip(p2_va, a_p, 1.0 - a_p)

        H_oof[va] = y1[va] / p1_c + y2[va] / p2_c - (y1[va] * y2[va]) / (p1_c * p2_c)
        q_va = 1.0 - (1.0 - p1_c) * (1.0 - p2_c)
        a_q_hi = 1.0 - (a_p ** 2)
        inq = (q_va > a_p) & (q_va < a_q_hi)
        q_c = np.clip(q_va, a_p, a_q_hi)
        nuis_ok = bool(nuis_ok and ok1 and ok2 and in1.all() and in2.all())
        nuis_ok_dq = bool(nuis_ok_dq and ok1 and ok2 and in1.all() and in2.all() and inq.all())
        Dq_oof[va] = d_any[va] / q_c

        dp1_deta1 = p1_va * (1.0 - p1_va) * in1
        dp2_deta2 = p2_va * (1.0 - p2_va) * in2
        dyt_deta1 = -(dp1_deta1 / (p1_c ** 2)) * (y1[va] - (y1[va] * y2[va]) / p2_c) * (a[va] / RHO_0)
        dyt_deta2 = -(dp2_deta2 / (p2_c ** 2)) * (y2[va] - (y1[va] * y2[va]) / p1_c) * (a[va] / RHO_0)
        G1_iv = (Phi[va].T * (w_sv[va] * dyt_deta1)) @ X1[va] / W_sv
        G2_iv = (Phi[va].T * (w_sv[va] * dyt_deta2)) @ X2[va] / W_sv

        dq_deta1 = (1.0 - p2_c) * dp1_deta1 * inq
        dq_deta2 = (1.0 - p1_c) * dp2_deta2 * inq
        dDq_deta1 = -(d_any[va] / (q_c ** 2)) * dq_deta1 * (a[va] / RHO_0)
        dDq_deta2 = -(d_any[va] / (q_c ** 2)) * dq_deta2 * (a[va] / RHO_0)
        G1_dq = (Phi[va].T * (w_sv[va] * dDq_deta1)) @ X1[va] / W_sv
        G2_dq = (Phi[va].T * (w_sv[va] * dDq_deta2)) @ X2[va] / W_sv

        w1_sum = max(float(np.sum(w_tr[m_tr1])), 1.0)
        w2_sum = max(float(np.sum(w_tr[m_tr2])), 1.0)
        psi_th1 = np.zeros((n, len(th1)))
        psi_th2 = np.zeros((n, len(th2)))
        if ok1 and m_tr1.sum() > 0:
            psi_th1[m_tr1] = ((y1[m_tr1] - expit(X1[m_tr1] @ th1))[:, None] * X1[m_tr1]) @ invH1.T * (n / w1_sum)
        if ok2 and m_tr2.sum() > 0:
            psi_th2[m_tr2] = ((y2[m_tr2] - expit(X2[m_tr2] @ th2))[:, None] * X2[m_tr2]) @ invH2.T * (n / w2_sum)

        extra_ivdr += psi_th1 @ G1_iv.T + psi_th2 @ G2_iv.T
        extra_dq += psi_th1 @ G1_dq.T + psi_th2 @ G2_dq.T

    yt_ivdr = m_off + (a / RHO_0) * (H_oof - m_off)
    yt_dq = m_off + (a / RHO_0) * (Dq_oof - m_off)

    d_iv, info_iv = solve_sieve_offset_logit(Phi, eta_off, yt_ivdr, w_obs=w_sv, c_lam=c_lam)
    d_dq, info_dq = solve_sieve_offset_logit(Phi, eta_off, yt_dq, w_obs=w_sv, c_lam=c_lam)
    p_iv = expit(eta_off + Phi @ d_iv)
    p_dq = expit(eta_off + Phi @ d_dq)
    Q_iv = (Phi.T * (w_sv * p_iv * (1.0 - p_iv))) @ Phi / W_sv + info_iv["lam"] * np.eye(K)
    Q_dq = (Phi.T * (w_sv * p_dq * (1.0 - p_dq))) @ Phi / W_sv + info_dq["lam"] * np.eye(K)
    Q_inv_iv = np.linalg.inv(Q_iv) if np.linalg.cond(Q_iv) <= 1e10 else np.full((K, K), np.nan)
    Q_inv_dq = np.linalg.inv(Q_dq) if np.linalg.cond(Q_dq) <= 1e10 else np.full((K, K), np.nan)
    L_plug_iv = Phi * (w_sv * (yt_ivdr - p_iv) * (n / W_sv))[:, None]
    L_plug_dq = Phi * (w_sv * (yt_dq - p_dq) * (n / W_sv))[:, None]
    return dict(
        Phi=Phi, eta_off=eta_off, nuis_ok=nuis_ok, nuis_ok_dq=nuis_ok_dq, w_sv=w_sv, W_sv=W_sv,
        yt_ivdr=yt_ivdr, yt_dq=yt_dq,
        extra_ivdr=extra_ivdr, extra_dq=extra_dq,
        d_iv=d_iv, d_dq=d_dq, info_iv=info_iv, info_dq=info_dq,
        Q_inv_iv=Q_inv_iv, L_plug_iv=L_plug_iv,
        Q_inv_dq=Q_inv_dq, L_plug_dq=L_plug_dq,
    )


def run_one_rep(args):
    n, K, seed = args
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.5, 1.5, n)
    z = rng.binomial(1, psi0_fn(x))
    a = (rng.random(n) < RHO_0).astype(float)
    y1 = ((rng.random(n) < p01_fn(x)) & (z == 1) & (a > 0.5)).astype(float)
    y2 = ((rng.random(n) < p02_fn(x)) & (z == 1) & (a > 0.5)).astype(float)

    Phi_quad = sieve_basis(X_QUAD, K)
    Phi_sup = sieve_basis(X_SUP, K)
    eta_off_quad = 0.2 - 0.2 * X_QUAD
    eta_off_sup = 0.2 - 0.2 * X_SUP

    regimes = [
        ("Both correct", True, True),
        ("First correct", True, False),
        ("Second correct", False, True),
        ("Neither correct", False, False),
    ]
    rep_out = {}
    rng_boot = np.random.default_rng(seed + 777777)

    for rname, c1_ok, c2_ok in regimes:
        fit = compute_regime_fit(x, a, y1, y2, K, c1_ok, c2_ok, c_lam=C_LAM)
        res_ivdr = eval_curve_inference(
            fit["Phi"], Phi_quad, Phi_sup, fit["eta_off"], eta_off_quad, eta_off_sup,
            fit["yt_ivdr"], fit["extra_ivdr"], fit["nuis_ok"], rng_boot, c_lam=C_LAM,
        )
        res_dq = eval_curve_inference(
            fit["Phi"], Phi_quad, Phi_sup, fit["eta_off"], eta_off_quad, eta_off_sup,
            fit["yt_dq"], fit["extra_dq"], fit["nuis_ok_dq"], rng_boot, c_lam=C_LAM,
        )
        rep_out[rname] = (res_ivdr, res_dq)
    return rep_out


def compute_population_benchmarks() -> dict:
    """Exact 256-node Gauss-Legendre population variance ratio of H_{p_0^A} versus D^A / q_0^A."""
    psi0 = PSI0_QUAD
    p1 = p01_fn(X_QUAD)
    p2 = p02_fn(X_QUAD)
    q0 = 1.0 - (1.0 - p1) * (1.0 - p2)
    var_h_cond = psi0 * (1.0 - psi0) + psi0 * (1.0 - p1) * (1.0 - p2) / (p1 * p2)
    var_dq_cond = psi0 * (1.0 - psi0) + psi0 * (1.0 - q0) / q0
    eh = float(np.sum(W_QUAD * var_h_cond))
    edq = float(np.sum(W_QUAD * var_dq_cond))
    epres = float(np.sum(W_QUAD * (psi0 * (1.0 - psi0))))
    edet_h = float(np.sum(W_QUAD * (psi0 * (1.0 - p1) * (1.0 - p2) / (p1 * p2))))
    edet_dq = float(np.sum(W_QUAD * (psi0 * (1.0 - q0) / q0)))
    return dict(
        e_var_h=round(eh, 3),
        e_var_dq=round(edq, 3),
        variance_ratio_h_over_dq=round(eh / edq, 2),
        se_ratio_sqrt=round(float(np.sqrt(eh / edq)), 2),
        e_presence_var=round(epres, 3),
        e_det_noise_h=round(edet_h, 3),
        e_det_noise_dq=round(edet_dq, 3),
        det_noise_ratio=round(edet_h / edet_dq, 2),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--out", "--out-file", dest="out_file", type=Path, default=None)
    parser.add_argument("--reps", type=int, default=800)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--valid-only-pass", action="store_true", default=True)
    parser.add_argument("--population-only", action="store_true", help="Compute deterministic population quadrature benchmarks and exit.")
    args_cli = parser.parse_args()

    out_root = args_cli.out_dir or (default_project_root() / "experiment/i1_i2")
    out_root.mkdir(parents=True, exist_ok=True)
    out_path = args_cli.out_file if args_cli.out_file else (out_root / "iv_dr_det_misspec_func_mc.json")
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    pop_bench = compute_population_benchmarks()
    if args_cli.population_only:
        print(json.dumps({"study": "Study 2 (Detection Misspecification)", "population_benchmarks": pop_bench}, indent=2))
        return

    t0 = time.time()
    n_reps = args_cli.reps
    configs = [(2000, 4), (8000, 4)]
    regimes = ["Both correct", "First correct", "Second correct", "Neither correct"]
    rows_out = []

    for n, K in configs:
        tasks = [(n, K, 2026112000 + n + r) for r in range(n_reps)]
        ivdr_stats = {rg: [] for rg in regimes}
        dq_stats = {rg: [] for rg in regimes}

        with ProcessPoolExecutor(max_workers=max(1, args_cli.workers or os.cpu_count() or 2)) as ex:
            for out in ex.map(run_one_rep, tasks, chunksize=16):
                for rg in regimes:
                    ri, rd = out[rg]
                    ivdr_stats[rg].append(ri)
                    dq_stats[rg].append(rd)

        for rg in regimes:
            C_iv = np.array([s["psi_quad"] for s in ivdr_stats[rg]])
            iab_iv = float(np.sum(W_QUAD * np.abs(C_iv.mean(axis=0) - PSI0_QUAD)))
            rimse_iv = float(np.sqrt(np.sum(W_QUAD * np.mean((C_iv - PSI0_QUAD[None, :]) ** 2, axis=0))))
            val_iv = int(sum(1 for s in ivdr_stats[rg] if s["valid_ci"]))
            nuis_fail_iv = int(sum(1 for s in ivdr_stats[rg] if not s["nuis_ok"]))
            bnd_iv = int(sum(1 for s in ivdr_stats[rg] if s["info"]["boundary_hit"]))
            pw_iv_st = float(np.sum(W_QUAD * np.mean([s["pw_cov_stack"] for s in ivdr_stats[rg]], axis=0)))
            un_iv_st = float(np.mean([s["unif_cov_stack"] for s in ivdr_stats[rg]]))

            C_dq = np.array([s["psi_quad"] for s in dq_stats[rg]])
            iab_dq = float(np.sum(W_QUAD * np.abs(C_dq.mean(axis=0) - PSI0_QUAD)))
            rimse_dq = float(np.sqrt(np.sum(W_QUAD * np.mean((C_dq - PSI0_QUAD[None, :]) ** 2, axis=0))))
            val_dq = int(sum(1 for s in dq_stats[rg] if s["valid_ci"]))
            nuis_fail_dq = int(sum(1 for s in dq_stats[rg] if not s["nuis_ok"]))
            bnd_dq = int(sum(1 for s in dq_stats[rg] if s["info"]["boundary_hit"]))
            pw_dq_st = float(np.sum(W_QUAD * np.mean([s["pw_cov_stack"] for s in dq_stats[rg]], axis=0)))
            un_dq_st = float(np.mean([s["unif_cov_stack"] for s in dq_stats[rg]]))

            va_iv = [s["psi_quad"] for s in ivdr_stats[rg] if s["valid_ci"]]
            Cv_iv = np.array(va_iv) if va_iv else C_iv
            iab_iv_v = float(np.sum(W_QUAD * np.abs(Cv_iv.mean(axis=0) - PSI0_QUAD)))
            rimse_iv_v = float(np.sqrt(np.sum(W_QUAD * np.mean((Cv_iv - PSI0_QUAD[None, :]) ** 2, axis=0))))
            va_dq = [s["psi_quad"] for s in dq_stats[rg] if s["valid_ci"]]
            Cv_dq = np.array(va_dq) if va_dq else C_dq
            iab_dq_v = float(np.sum(W_QUAD * np.abs(Cv_dq.mean(axis=0) - PSI0_QUAD)))
            rimse_dq_v = float(np.sqrt(np.sum(W_QUAD * np.mean((Cv_dq - PSI0_QUAD[None, :]) ** 2, axis=0))))

            rows_out.extend([
                dict(n=n, K=K, regime=rg, method="IV-DR", iab=round(iab_iv, 4), rimse=round(rimse_iv, 4),
                     iab_valid_only=round(iab_iv_v, 4), rimse_valid_only=round(rimse_iv_v, 4),
                     valid_ci=f"{val_iv}/{n_reps}", nuis_failures=nuis_fail_iv, boundary_hits=bnd_iv,
                     pw_cov=round(pw_iv_st, 3), unif_cov=round(un_iv_st, 3),
                     **_ci_conditional_summary(ivdr_stats[rg], "stack", "pw_cov_stack", "unif_cov_stack", W_QUAD)),
                dict(n=n, K=K, regime=rg, method="D/q", iab=round(iab_dq, 4), rimse=round(rimse_dq, 4),
                     iab_valid_only=round(iab_dq_v, 4), rimse_valid_only=round(rimse_dq_v, 4),
                     valid_ci=f"{val_dq}/{n_reps}", nuis_failures=nuis_fail_dq, boundary_hits=bnd_dq,
                     pw_cov=round(pw_dq_st, 3), unif_cov=round(un_dq_st, 3),
                     **_ci_conditional_summary(dq_stats[rg], "stack", "pw_cov_stack", "unif_cov_stack", W_QUAD)),
            ])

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
        elapsed_sec=round(time.time() - t0, 2), rows=rows_out,
        metadata=dict(
            population_benchmarks=pop_bench,
            valid_only_n2000_ivdr={
                r["regime"]: dict(
                    valid_replications=int(r["valid_ci"].split("/")[0]),
                    iab_valid_only=r["iab_valid_only"],
                    rimse_valid_only=r["rimse_valid_only"],
                )
                for r in rows_out if r["n"] == 2000 and r["method"] == "IV-DR"
            },
        ),
    ), indent=2), encoding="utf-8")
    print(f"DET_MISSPEC DONE in {time.time()-t0:.1f}s -> {out_path}")
    for r in rows_out:
        print(" ", r)


if __name__ == "__main__":
    main()
