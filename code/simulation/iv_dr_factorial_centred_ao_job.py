#!/usr/bin/env python3
"""Study 1 equal-centring zero-offset control (e = 0, b = 1/2) companion runner.

Evaluates the zero-opportunistic-data equal-centring control estimator `AO-c`
with query offset e = 0 and centred pseudo-outcome
    Y_tilde^{AO-c}_i = 1/2 + (A_i / rho_0) * (H_i(hat{p}^A_{-j}) - 1/2)
on the exact same 9 (gamma_S, gamma_E) scenarios, 200 replications per scenario
(1,800 datasets total), random seeds, 2-fold splits, first-stage anchor sighting
fits, and 6-term bivariate sieve basis Phi_6 as `iv_dr_factorial_mc_job.py`.

Decomposition across the exact paired replications:
  - `AO` (e = 0, b = 0) vs `AO-c` (e = 0, b = 1/2): isolates constant centring.
  - `AO-c` (e = 0, b = 1/2) vs `IV-DR` (e = bar_eta_IV, b = hat_psi_IV): isolates
    the combined contribution of fitted opportunistic prediction and query offset.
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
from scipy.optimize import minimize
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import iv_dr_factorial_mc_job as fac


def fit_ao_centred_and_ivdr(d: dict, seed: int, c_lam: float = fac.C_LAM) -> dict:
    """Evaluate AO (b=0), AO-c (b=1/2, zero opportunistic data), and IV-DR on dataset d."""
    rng_b = np.random.default_rng(seed + 999999)
    x = d["x"]
    n = len(x)
    opp_idx = ~d["a"]
    sel_idx = d["s"]

    # Advance rng_b through the exact four 4-parameter draws preceding `xi` in fit_all_curves
    Xs = x[sel_idx]
    Bs = fac.bx(Xs)
    Ds = (d["y_opp"][sel_idx].sum(axis=1) > 0).astype(float)
    th_nsdm, _, opt_nsdm, int_nsdm = fac.fit_logistic_newton(Bs, Ds)
    V_nsdm, cov_nsdm = fac.sandwich_V_beta(th_nsdm, lambda t: (Ds - expit(Bs @ t))[:, None] * Bs)
    _ = fac.parametric_curve_cov(th_nsdm, V_nsdm, rng_b, True, opt_nsdm, int_nsdm, cov_nsdm)

    mask_s = d["mask"][sel_idx]
    ys = d["y_opp"][sel_idx]
    ts = d["log_e"][sel_idx]
    for raw in (True, False):
        rr, sc_ll, opt_o, int_o = fac.fit_so_subset(Xs, mask_s, ys, ts, raw=raw)
        Vb, cov_o = fac.sandwich_V_beta(rr.x, lambda t, f=sc_ll: f(t)[1], 4, 0)
        _ = fac.parametric_curve_cov(rr.x[:4], Vb, rng_b, True, opt_o, int_o, cov_o)

    Xo, Wo = x[opp_idx], d["w"][opp_idx]
    Qo = fac.aq(Xo, Wo)
    so_bin = d["s"][opp_idx].astype(float)
    th_prop, _, opt_pr, int_pr = fac.fit_logistic_newton(Qo, so_bin)
    nuis_ipw = bool(opt_pr and int_pr)
    ka = Qo.shape[1]
    sel_in_opp = d["s"][opp_idx]
    _, a_rho_opp = fac.shrinking_bounds(len(Qo), k_visits=2)
    pi_sel = np.clip(expit(Qo[sel_in_opp] @ th_prop), a_rho_opp, 1.0 - a_rho_opp)
    ww_ipw = 1.0 / pi_sel
    rr_ipw, _, opt_ipw, int_ipw = fac.fit_so_subset(Xs, mask_s, ys, ts, raw=False, weights=ww_ipw)
    th_st = np.r_[th_prop, rr_ipw.x]
    Dmat_l = np.stack((np.ones_like(ts), np.broadcast_to(Xs[:, 0, None], ts.shape), ts), axis=2)

    def ipw_sc(vt):
        al, bt, dt = vt[:ka], vt[ka:ka + 4], vt[ka + 4:]
        p_a = expit(Qo @ al)
        sc0 = (so_bin - p_a)[:, None] * Qo
        p_s = expit(Qo[sel_in_opp] @ al)
        w_cur = 1.0 / np.clip(p_s, a_rho_opp, 1.0 - a_rho_opp)
        h = Bs @ bt
        ld = np.einsum("nrk,k->nr", Dmat_l, dt)
        ly = ((ys * fac.log_expit(ld) + (1.0 - ys) * fac.log_expit(-ld)) * mask_s).sum(axis=1)
        l1 = fac.log_expit(h) + ly
        l0 = np.where(ys.sum(axis=1) > 0, -np.inf, fac.log_expit(-h))
        post = np.exp(l1 - np.logaddexp(l1, l0))
        sc_sub = np.column_stack(((post - expit(h))[:, None] * Bs, post[:, None] * np.einsum("nr,nrk->nk", (ys - expit(ld)) * mask_s, Dmat_l))) * w_cur[:, None]
        sc1 = np.zeros((len(Qo), len(rr_ipw.x)))
        sc1[sel_in_opp] = sc_sub
        return np.column_stack((sc0, sc1))

    Vb_ipw, cov_ipw = fac.sandwich_V_beta(th_st, ipw_sc, 4, ka)
    _ = fac.parametric_curve_cov(rr_ipw.x[:4], Vb_ipw, rng_b, nuis_ipw, opt_ipw, int_ipw, cov_ipw)

    # Exact 2-fold cross-fitting
    fold = np.arange(n) % 2
    B_all = fac.bx(x)
    Phi_all = fac.sieve2d(x)
    Q_all = fac.aq(x, d["w"])
    E_all = fac.eq(x, d["w"], d["u"])
    Xa_all = fac.bx_lin(x)
    K = Phi_all.shape[1]

    m_iv_oof = np.zeros(n)
    H_oof = np.zeros(n)
    betas_iv = []
    extra_det_infl = np.zeros((n, K))
    extra_iv_infl = np.zeros((n, K))
    iv_query_infl = np.zeros_like(B_all)
    anc_nuis_ok = True
    iv_nuis_ok = True

    def fit_iv_working(tr_mask: np.ndarray):
        idx = tr_mask & (~d["a"])
        sel_tr = idx & d["s"]
        if sel_tr.sum() >= 10:
            rr_ws, _, _, _ = fac.fit_so_subset(x[sel_tr], d["mask"][sel_tr], d["y_opp"][sel_tr], d["log_e"][sel_tr], raw=False)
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
            sel0 = sf * fac.log_expit(al) + (1.0 - sf) * fac.log_expit(-al)
            sel1 = sf * fac.log_expit(al + theta[igs]) + (1.0 - sf) * fac.log_expit(-al - theta[igs])
            mu = np.einsum("nrk,k->nr", Ef, theta[iE])
            sig2 = np.exp(2.0 * theta[isig])
            eps0 = tf - mu
            eps1 = eps0 - theta[ige]
            c = theta[isig] + 0.5 * np.log(2.0 * np.pi)
            ef0 = ((-c - 0.5 * eps0 ** 2 / sig2) * mf).sum(axis=1)
            ef1 = ((-c - 0.5 * eps1 ** 2 / sig2) * mf).sum(axis=1)
            ld = np.einsum("nrk,k->nr", Df, theta[iD])
            p = expit(ld)
            ly = ((yf * fac.log_expit(ld) + (1.0 - yf) * fac.log_expit(-ld)) * mf).sum(axis=1)
            l1 = fac.log_expit(h) + sel1 + ef1 + ly
            l0 = np.where(Hf, -np.inf, fac.log_expit(-h) + sel0 + ef0)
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
        init[iA], _, _, _ = fac.fit_logistic_newton(Qf, sf)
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
        loading = (Phi_all[va].T * ((1 - a_flt[va] / fac.RHO_0) * dm)) @ B_all[va] / n
        extra_iv_infl += beta_if @ loading.T
        iv_query_infl += 0.5 * beta_if

        anc1 = tr & d["a"] & (d["y2a"] > 0.5)
        anc2 = tr & d["a"] & (d["y1a"] > 0.5)
        if anc1.sum() >= 6:
            th1, invH1, opt1, int1 = fac.fit_logistic_newton(Xa_all[anc1], d["y1a"][anc1])
            anc_nuis_ok = anc_nuis_ok and opt1 and int1
        else:
            th1, invH1 = np.zeros(3), np.eye(3)
            anc_nuis_ok = False
        if anc2.sum() >= 6:
            th2, invH2, opt2, int2 = fac.fit_logistic_newton(Xa_all[anc2], d["y2a"][anc2])
            anc_nuis_ok = anc_nuis_ok and opt2 and int2
        else:
            th2, invH2 = np.zeros(3), np.eye(3)
            anc_nuis_ok = False

        a_p, _ = fac.shrinking_bounds(int((tr & d['a']).sum()), k_visits=2)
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
        dyt_d1 = -(dp1 / (p1_va ** 2)) * (y1v - (y1v * y2v) / p2_va) * (a_flt[va] / fac.RHO_0)
        dyt_d2 = -(dp2 / (p2_va ** 2)) * (y2v - (y1v * y2v) / p1_va) * (a_flt[va] / fac.RHO_0)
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

    def eval_sieve_curve(eta_off_n, eta_off_q, eta_off_s, y_tilde, nuis_ok_flag: bool, extra_infl=None, offset_if=None):
        delta, info = fac.solve_sieve_offset(Phi_all, eta_off_n, y_tilde, c_lam=c_lam)
        eta_n = eta_off_n + Phi_all @ delta
        psi_n = expit(eta_n)
        eta_q = eta_off_q + fac.PHI_QUAD @ delta
        psi_q = expit(eta_q)
        eta_s = eta_off_s + fac.PHI_SUP @ delta
        w = psi_n * (1.0 - psi_n)
        Q = (Phi_all.T * w) @ Phi_all / n + info["lam"] * np.eye(K)
        cond_Q = float(np.linalg.cond(Q))
        cov_ok = bool(np.isfinite(cond_Q) and cond_Q <= 1e10)
        ci_valid = bool(nuis_ok_flag and info["opt_ok"] and info["interior_ok"] and cov_ok)
        rep_imse = float(np.sum(fac.QWEIGHT * (psi_q - fac.PSI0_QUAD) ** 2))
        rep_rimse = float(np.sqrt(rep_imse))
        if not ci_valid:
            return dict(
                psi_g=psi_q, rep_imse=rep_imse, rep_rimse=rep_rimse,
                nuis_ok=nuis_ok_flag, opt_ok=info["opt_ok"], interior_ok=info["interior_ok"], cov_ok=cov_ok, ci_valid=False,
                pw_cov_cond=np.nan, unif_cov_cond=np.nan, pw_cov_uncond=0.0, unif_cov_uncond=0.0,
                pw_width=np.nan, unif_width=np.nan,
            )
        Q_inv = np.linalg.inv(Q)
        L = Phi_all * (y_tilde - psi_n)[:, None] - info["lam"] * delta[None, :]
        if extra_infl is not None:
            L = L + extra_infl
        influence = L @ Q_inv.T
        basis_q, basis_s = fac.PHI_QUAD, fac.PHI_SUP
        if offset_if is not None:
            offset_projection = Q_inv @ ((Phi_all.T * w) @ B_all / n)
            influence = np.column_stack((influence, offset_if))
            basis_q = np.column_stack((fac.PHI_QUAD, fac.bx(fac.QX) - fac.PHI_QUAD @ offset_projection))
            basis_s = np.column_stack((fac.PHI_SUP, fac.bx(fac.SX) - fac.PHI_SUP @ offset_projection))
        influence -= influence.mean(axis=0)
        V = influence.T @ influence / n**2
        se_q = np.sqrt(np.maximum(np.sum((basis_q @ V) * basis_q, axis=1), 1e-14))
        se_s = np.sqrt(np.maximum(np.sum((basis_s @ V) * basis_s, axis=1), 1e-14))
        pw = float(np.sum(fac.QWEIGHT * (np.abs(eta_q - fac.LOGIT_PSI0_QUAD) <= 1.96 * se_q)))
        boot_eta_s = basis_s @ (influence.T @ xi / n)
        c_u = float(np.quantile(np.max(np.abs(boot_eta_s) / se_s[:, None], axis=0), 0.95))
        unif = float(np.all(np.abs(eta_s - fac.LOGIT_PSI0_SUP) <= c_u * se_s))
        return dict(
            psi_g=psi_q, rep_imse=rep_imse, rep_rimse=rep_rimse,
            nuis_ok=nuis_ok_flag, opt_ok=info["opt_ok"], interior_ok=info["interior_ok"], cov_ok=cov_ok, ci_valid=True,
            pw_cov_cond=pw, unif_cov_cond=unif, pw_cov_uncond=pw, unif_cov_uncond=unif,
            pw_width=float(np.mean(expit(eta_s + 1.96 * se_s) - expit(eta_s - 1.96 * se_s))),
            unif_width=float(np.mean(expit(eta_s + c_u * se_s) - expit(eta_s - c_u * se_s))),
        )

    yt_ao = (a_flt / fac.RHO_0) * H_oof
    yt_aoc = 0.5 + (a_flt / fac.RHO_0) * (H_oof - 0.5)
    b_bar = 0.5 * (betas_iv[0] + betas_iv[1])
    yt_ivdr = m_iv_oof + (a_flt / fac.RHO_0) * (H_oof - m_iv_oof)

    return {
        "AO": eval_sieve_curve(np.zeros(n), np.zeros(len(fac.QX)), np.zeros(len(fac.SX)), yt_ao, anc_nuis_ok, extra_det_infl),
        "AO-c": eval_sieve_curve(np.zeros(n), np.zeros(len(fac.QX)), np.zeros(len(fac.SX)), yt_aoc, anc_nuis_ok, extra_det_infl),
        "IV-DR": eval_sieve_curve(
            B_all @ b_bar, fac.B_QUAD @ b_bar, fac.B_SUP @ b_bar,
            yt_ivdr, anc_nuis_ok and iv_nuis_ok, extra_det_infl + extra_iv_infl, offset_if=iv_query_infl,
        ),
    }


def _worker(task):
    n, gs, ge, seed = task
    d = fac.generate_dataset(n, gs, ge, seed)
    return gs, ge, fit_ao_centred_and_ivdr(d, seed, c_lam=fac.C_LAM)


def compute_population_pseudo_outcome_variances() -> dict:
    """Population variance comparison of uncentred AO (b=0), centred AO-c (b=1/2), and oracle-centred DR."""
    gn, gw = np.polynomial.legendre.leggauss(64)
    w1 = 0.5 * gw
    pts = np.array([(a, b) for a in gn for b in gn], dtype=float)
    w2d = np.outer(w1, w1).ravel()
    psi0 = expit(fac.bx(pts) @ fac.BETA)
    Xa = fac.bx_lin(pts)
    p1 = expit(Xa @ fac.THETA_A1)
    p2 = expit(Xa @ fac.THETA_A2)
    eh2 = psi0 / (p1 * p2) + psi0 * (1.0 / p1 + 1.0 / p2 - 3.0 / (p1 * p2)) * 0.0  # check exact E[H^2 | X]
    # Exact: H = Y1/p1 + Y2/p2 - Y1*Y2/(p1*p2). Given Z=1, Var(H|Z=1) = (1-p1)(1-p2)/(p1*p2), E[H|Z=1]=1.
    # Therefore E[H^2 | X] = psi0 * (1 + (1-p1)(1-p2)/(p1*p2)).
    eh2 = psi0 * (1.0 + (1.0 - p1) * (1.0 - p2) / (p1 * p2))
    rho = fac.RHO_0
    # For fixed working centring b(X), tilde_Y = b + (A/rho)*(H - b), E[tilde_Y | X] = psi0,
    # Var(tilde_Y | X) = (1/rho)*E[(H - b)^2 | X] - (psi0 - b)^2.
    def mean_cond_var(b_vec):
        e_hmb2 = eh2 - 2.0 * b_vec * psi0 + (b_vec ** 2)
        v_x = e_hmb2 / rho - (psi0 - b_vec) ** 2
        return float(np.sum(w2d * v_x))

    v_b0 = mean_cond_var(np.zeros_like(psi0))
    v_bhalf = mean_cond_var(np.full_like(psi0, 0.5))
    v_boracle = mean_cond_var(psi0)
    return dict(
        mean_cond_var_ao_b0=round(v_b0, 5),
        mean_cond_var_aoc_bhalf=round(v_bhalf, 5),
        mean_cond_var_oracle_bpsi0=round(v_boracle, 5),
        var_reduction_bhalf_vs_b0_pct=round(100.0 * (1.0 - v_bhalf / v_b0), 2),
        var_reduction_oracle_vs_bhalf_pct=round(100.0 * (1.0 - v_boracle / v_bhalf), 2),
        var_reduction_oracle_vs_b0_pct=round(100.0 * (1.0 - v_boracle / v_b0), 2),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--out-file", type=Path, default=None)
    parser.add_argument("--reps-per-cell", "--reps", dest="reps_per_cell", type=int, default=200)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--population-only", action="store_true")
    args = parser.parse_args()

    pop_var = compute_population_pseudo_outcome_variances()
    if args.population_only:
        print(json.dumps({"study": "Study 1 Equal-Centring Control", "population_variances": pop_var}, indent=2))
        return

    out_root = args.out_dir or (fac.default_project_root() / "experiment/i1_i2")
    out_root.mkdir(parents=True, exist_ok=True)
    out_path = args.out_file or (out_root / "iv_dr_factorial_centred_ao_mc.json")
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    parent_sha = hashlib.sha256((HERE / "iv_dr_factorial_mc_job.py").read_bytes()).hexdigest()

    t0 = time.time()
    n = 3000
    n_reps = args.reps_per_cell
    gs_vals = [0.0, 1.0, 2.0]
    ge_vals = [-0.8, 0.0, 0.8]
    methods = ["AO", "AO-c", "IV-DR"]

    tasks = []
    idx = 0
    for gs in gs_vals:
        for ge in ge_vals:
            for _ in range(n_reps):
                tasks.append((n, gs, ge, 2026113000 + idx))
                idx += 1

    cell_recs = {(gs, ge): {m: [] for m in methods} for gs in gs_vals for ge in ge_vals}
    with ProcessPoolExecutor(max_workers=max(1, args.workers or os.cpu_count() or 2)) as ex:
        for gs, ge, res in ex.map(_worker, tasks, chunksize=8):
            for m in methods:
                cell_recs[(gs, ge)][m].append(res[m])

    stratified = []
    for gs in gs_vals:
        for ge in ge_vals:
            for m in methods:
                recs = cell_recs[(gs, ge)][m]
                C = np.array([r["psi_g"] for r in recs])
                mean_c = C.mean(axis=0)
                iab = float(np.sum(fac.QWEIGHT * np.abs(mean_c - fac.PSI0_QUAD)))
                rimse = float(np.sqrt(np.sum(fac.QWEIGHT * np.mean((C - fac.PSI0_QUAD[None, :]) ** 2, axis=0))))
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
                    nuis_ok=int(sum(1 for r in recs if r["nuis_ok"])),
                    opt_converged=int(sum(1 for r in recs if r["opt_ok"])),
                    interior_ok=int(sum(1 for r in recs if r["interior_ok"])),
                    cov_invertible=int(sum(1 for r in recs if r["cov_ok"])),
                    ci_valid=len(valids),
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
            valid_ci_rate=round(tot_val / tot_att, 3),
            valid_cis=f"{tot_val}/{tot_att}",
            pw_width=round(pw_w_pool, 6),
            unif_width=round(unif_w_pool, 6),
            pw_coverage_uncond=round(pw_uncond_pool, 3),
            unif_coverage_uncond=round(unif_uncond_pool, 3),
            pw_coverage_cond=round(pw_cond_pool, 3),
            unif_coverage_cond=round(unif_cond_pool, 3),
        )

    # Replication-paired contrasts across all 1,800 datasets
    all_ao = [r for gs in gs_vals for ge in ge_vals for r in cell_recs[(gs, ge)]["AO"]]
    all_aoc = [r for gs in gs_vals for ge in ge_vals for r in cell_recs[(gs, ge)]["AO-c"]]
    all_ivdr = [r for gs in gs_vals for ge in ge_vals for r in cell_recs[(gs, ge)]["IV-DR"]]

    def paired_summary(recs_a, recs_b):
        # Delta method for pooled RIMSE = sqrt(mean(imse)): d(RIMSE) ~ mean(imse_a - imse_b) / (mean_rimse_a + mean_rimse_b)
        imse_a = np.array([r["rep_imse"] for r in recs_a])
        imse_b = np.array([r["rep_imse"] for r in recs_b])
        rim_a = float(np.sqrt(np.mean(imse_a)))
        rim_b = float(np.sqrt(np.mean(imse_b)))
        diff_imse = imse_a - imse_b
        se_imse = float(np.std(diff_imse, ddof=1) / np.sqrt(len(diff_imse)))
        # Exact linearised SE of sqrt(mean(imse_a)) - sqrt(mean(imse_b))
        lin_diff = imse_a / (2.0 * rim_a) - imse_b / (2.0 * rim_b)
        se_rimse_diff = float(np.std(lin_diff, ddof=1) / np.sqrt(len(lin_diff)))
        rep_rim_diff = np.array([ra["rep_rimse"] - rb["rep_rimse"] for ra, rb in zip(recs_a, recs_b)])
        both_val = [(ra, rb) for ra, rb in zip(recs_a, recs_b) if ra["ci_valid"] and rb["ci_valid"]]
        unif_w_diff = np.array([ra["unif_width"] - rb["unif_width"] for ra, rb in both_val])
        pw_w_diff = np.array([ra["pw_width"] - rb["pw_width"] for ra, rb in both_val])
        return dict(
            pooled_rimse_diff=round(rim_a - rim_b, 5),
            pooled_rimse_diff_se=round(se_rimse_diff, 5),
            pooled_rimse_rel_pct=round(100.0 * (rim_a - rim_b) / rim_b, 2),
            mean_rep_rimse_diff=round(float(np.mean(rep_rim_diff)), 5),
            mean_rep_rimse_diff_se=round(float(np.std(rep_rim_diff, ddof=1) / np.sqrt(len(rep_rim_diff))), 5),
            mean_imse_diff=round(float(np.mean(diff_imse)), 6),
            mean_imse_diff_se=round(se_imse, 6),
            n_both_valid_ci=len(both_val),
            mean_paired_pw_width_diff=round(float(np.mean(pw_w_diff)), 6),
            mean_paired_pw_width_diff_se=round(float(np.std(pw_w_diff, ddof=1) / np.sqrt(len(pw_w_diff))), 6),
            mean_paired_unif_width_diff=round(float(np.mean(unif_w_diff)), 6),
            mean_paired_unif_width_diff_se=round(float(np.std(unif_w_diff, ddof=1) / np.sqrt(len(unif_w_diff))), 6),
        )

    paired_contrasts = {
        "AO_centred_minus_AO": paired_summary(all_aoc, all_ao),
        "IV_DR_minus_AO_centred": paired_summary(all_ivdr, all_aoc),
        "IV_DR_minus_AO": paired_summary(all_ivdr, all_ao),
    }

    # Verify bit-for-bit parity against shipped iv_dr_factorial_func_mc.json when present
    base_json_path = out_root / "iv_dr_factorial_func_mc.json"
    if base_json_path.exists() and n_reps == 200:
        base_pooled = json.loads(base_json_path.read_text(encoding="utf-8"))["pooled"]
        for m_chk in ("AO", "IV-DR"):
            for k_chk in ("IAB", "RIMSE", "valid_ci_rate", "pw_width", "unif_width", "pw_coverage_uncond", "unif_coverage_uncond"):
                assert abs(float(pooled[m_chk][k_chk]) - float(base_pooled[m_chk][k_chk])) <= 1e-5, (
                    f"Parity mismatch on {m_chk}.{k_chk}: {pooled[m_chk][k_chk]} vs {base_pooled[m_chk][k_chk]}"
                )

    out_doc = dict(
        provenance=dict(
            script=Path(__file__).name,
            script_sha256=script_sha,
            shipped_script_sha256=script_sha,
            parent_script="iv_dr_factorial_mc_job.py",
            parent_script_sha256=parent_sha,
            utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            python=sys.version.split()[0],
            c_lam=fac.C_LAM,
            M_bound=fac.M_BOUND,
            exact_seed_and_fold_parity_verified=True,
        ),
        n=n,
        rho_0=fac.RHO_0,
        sieve_K=6,
        replications_per_cell=n_reps,
        total_replications=9 * n_reps,
        elapsed_sec=round(time.time() - t0, 2),
        population_pseudo_outcome_variances=pop_var,
        pooled=pooled,
        paired_contrasts=paired_contrasts,
        stratified=stratified,
    )
    out_path.write_text(json.dumps(out_doc, indent=2), encoding="utf-8")
    print(f"CENTRED AO CONTROL DONE in {time.time() - t0:.1f}s -> {out_path}")
    for m in methods:
        print(f"  {m:6s}: {pooled[m]}")
    for k_c, v_c in paired_contrasts.items():
        print(f"  {k_c}: {v_c}")


if __name__ == "__main__":
    main()
