#!/usr/bin/env python3
"""Supplementary simulation: sparse reference sampling (rho_0 in {0.025, 0.05, 0.20}) and weak-IV sensitivity."""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import iv_dr_factorial_mc_job as fac
import iv_dr_fusion_mc_job as fus


def _run_sparse_one(args):
    n, rho0, gs, ge, seed = args
    alpha_s = np.array([-0.6, 0.35, -0.25, 1.0, 0.5])
    beta_e = np.array([0.1, 0.2, -0.15, 0.3, 0.7, 0.35])
    sigma_e = 0.6
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, size=(n, 2))
    psi0 = expit(fac.bx(x) @ fac.BETA)
    z = rng.binomial(1, psi0)
    a = rng.random(n) < rho0
    Xa = fac.bx_lin(x)
    y1a = np.where(a & (z == 1), rng.binomial(1, expit(Xa @ fac.THETA_A1)), 0).astype(float)
    y2a = np.where(a & (z == 1), rng.binomial(1, expit(Xa @ fac.THETA_A2)), 0).astype(float)

    w = rng.uniform(-1.0, 1.0, size=n)
    pi_z = expit(fac.aq(x, w) @ alpha_s + gs * z)
    s = (rng.random(n) < pi_z) & (~a)
    r_cnt = rng.integers(1, 4, size=n)
    mask = (np.arange(3)[None, :] < r_cnt[:, None]) & s[:, None]
    u = rng.uniform(-1.0, 1.0, size=(n, 3))
    mu_e = np.einsum("nrk,k->nr", fac.eq(x, w, u), beta_e) + ge * z[:, None]
    log_e = mu_e + rng.normal(0.0, sigma_e, size=(n, 3))
    ld_opp = -0.5 + 0.25 * x[:, 0, None] + 0.9 * log_e
    y_opp = np.where(mask & (z[:, None] == 1), rng.binomial(1, expit(ld_opp)), 0).astype(float)
    d = dict(x=x, z=z, a=a, y1a=y1a, y2a=y2a, w=w, s=s, mask=mask, u=u, log_e=log_e, y_opp=y_opp)

    rng_b = np.random.default_rng(seed + 999999)
    fold = np.arange(n) % 2
    B_all = fac.bx(x)
    Phi_all = fac.sieve2d(x)
    Q_all = fac.aq(x, w)
    E_all = fac.eq(x, w, u)
    K = Phi_all.shape[1]

    m_iv_oof = np.zeros(n)
    H_oof = np.zeros(n)
    betas_iv = []
    extra_det_infl = np.zeros((n, K))
    extra_iv_infl = np.zeros((n, K))
    iv_query_infl = np.zeros_like(B_all)
    anc_nuis_ok = True
    iv_nuis_ok = True
    a_flt = a.astype(float)

    # Reuse Study 1 IV solver with dynamic rho0
    orig_rho = fac.RHO_0
    try:
        fac.RHO_0 = rho0
        for j in (0, 1):
            tr, va = fold != j, fold == j
            idx = tr & (~a)
            sel_tr = idx & s
            if sel_tr.sum() >= 10:
                rr_ws, _, _, _ = fac.fit_so_subset(x[sel_tr], mask[sel_tr], y_opp[sel_tr], log_e[sel_tr], raw=False, use_sieve6=False)
                warm_tr = rr_ws.x
            else:
                warm_tr = np.array([0.0, 0.0, 0.0, 0.0, -0.5, 0.0, 0.8])
            Bf, Qf, Ef = B_all[idx], Q_all[idx], E_all[idx]
            sf = s[idx].astype(float)
            mf, yf, tf = mask[idx], y_opp[idx], log_e[idx]
            Df = np.stack((np.ones_like(tf), np.broadcast_to(x[idx, 0, None], tf.shape), tf), axis=2)
            Hf = yf.sum(axis=1) > 0
            iB, iA, igs = slice(0, 4), slice(4, 9), 9
            iE, ige, isig, iD = slice(10, 16), 16, 17, slice(18, 21)

            def nll_grad(theta, return_scores=False):
                h = Bf @ theta[iB]
                psi = expit(h)
                al = Qf @ theta[iA]
                pi0_v, pi1_v = expit(al), expit(al + theta[igs])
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
                pv = expit(ld)
                ly = ((yf * fac.log_expit(ld) + (1.0 - yf) * fac.log_expit(-ld)) * mf).sum(axis=1)
                l1 = fac.log_expit(h) + sel1 + ef1 + ly
                l0 = np.where(Hf, -np.inf, fac.log_expit(-h) + sel0 + ef0)
                ll = np.logaddexp(l1, l0)
                post = np.exp(l1 - ll)
                sc = np.zeros((len(Bf), 21))
                sc[:, iB] = (post - psi)[:, None] * Bf
                sc[:, iA] = (post * (sf - pi1_v) + (1.0 - post) * (sf - pi0_v))[:, None] * Qf
                sc[:, igs] = post * (sf - pi1_v)
                er = (post[:, None] * eps1 + (1.0 - post[:, None]) * eps0) * mf / sig2
                sc[:, iE] = np.einsum("nr,nrk->nk", er, Ef)
                sc[:, ige] = post * (eps1 * mf).sum(axis=1) / sig2
                sc[:, isig] = ((post[:, None] * eps1 ** 2 + (1.0 - post[:, None]) * eps0 ** 2) * mf).sum(axis=1) / sig2 - mf.sum(axis=1)
                sc[:, iD] = post[:, None] * np.einsum("nr,nrk->nk", (yf - pv) * mf, Df)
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
            res_iv = fac.minimize(nll_grad, init, jac=True, method="L-BFGS-B", bounds=bnds, options=dict(maxiter=300))
            at_b_iv = any(abs(v - lo) < 1e-4 or abs(v - hi) < 1e-4 for v, (lo, hi) in zip(res_iv.x, bnds))
            b_iv_ok = bool(res_iv.success and (not at_b_iv))
            theta = res_iv.x
            beta_if = np.zeros((n, B_all.shape[1]))
            if b_iv_ok:
                jac = np.empty((21, 21))
                for col in range(21):
                    step = 1e-5 * (1 + abs(theta[col]))
                    plus, minus = theta.copy(), theta.copy()
                    plus[col] += step; minus[col] -= step
                    jac[:, col] = (nll_grad(plus)[1] - nll_grad(minus)[1]) / (2 * step)
                hess = 0.5 * (jac + jac.T)
                cond = np.linalg.cond(hess)
                if not np.isfinite(cond) or cond > 1e10 or np.linalg.eigvalsh(hess)[0] <= 0:
                    b_iv_ok = False
                else:
                    sc_v = nll_grad(theta, return_scores=True)
                    sc_v -= sc_v.mean(axis=0)
                    beta_if[idx] = np.linalg.solve(hess, sc_v.T).T[:, iB] * (n / len(Bf))
            b_iv = theta[iB]
            iv_nuis_ok = bool(iv_nuis_ok and b_iv_ok)
            betas_iv.append(b_iv)
            raw = expit(B_all[va] @ b_iv)
            in_m = (raw > 1e-4) & (raw < 1.0 - 1e-4)
            iv_nuis_ok = bool(iv_nuis_ok and in_m.all())
            m_iv_oof[va] = np.clip(raw, 1e-4, 1.0 - 1e-4)
            dm = raw * (1.0 - raw) * in_m
            loading = (Phi_all[va].T * ((1.0 - a_flt[va] / rho0) * dm)) @ B_all[va] / n
            extra_iv_infl += beta_if @ loading.T
            iv_query_infl += 0.5 * beta_if

            anc1 = tr & a & (y2a > 0.5)
            anc2 = tr & a & (y1a > 0.5)
            if anc1.sum() >= 6:
                th1, invH1, opt1, int1 = fac.fit_logistic_newton(Xa[anc1], y1a[anc1])
                anc_nuis_ok = bool(anc_nuis_ok and opt1 and int1)
            else:
                th1, invH1 = np.zeros(3), np.eye(3)
                anc_nuis_ok = False
            if anc2.sum() >= 6:
                th2, invH2, opt2, int2 = fac.fit_logistic_newton(Xa[anc2], y2a[anc2])
                anc_nuis_ok = bool(anc_nuis_ok and opt2 and int2)
            else:
                th2, invH2 = np.zeros(3), np.eye(3)
                anc_nuis_ok = False
            a_p, _ = fac.shrinking_bounds(int((tr & a).sum()), k_visits=2)
            p1_raw = expit(Xa[va] @ th1)
            p2_raw = expit(Xa[va] @ th2)
            in1 = (p1_raw > a_p) & (p1_raw < 1.0 - a_p)
            in2 = (p2_raw > a_p) & (p2_raw < 1.0 - a_p)
            anc_nuis_ok = bool(anc_nuis_ok and in1.all() and in2.all())
            p1_va = np.clip(p1_raw, a_p, 1.0 - a_p)
            p2_va = np.clip(p2_raw, a_p, 1.0 - a_p)
            y1v, y2v = y1a[va], y2a[va]
            H_oof[va] = y1v / p1_va + y2v / p2_va - (y1v * y2v) / (p1_va * p2_va)
            dp1 = p1_raw * (1.0 - p1_raw) * in1
            dp2 = p2_raw * (1.0 - p2_raw) * in2
            dyt_d1 = -(dp1 / (p1_va ** 2)) * (y1v - (y1v * y2v) / p2_va) * (a_flt[va] / rho0)
            dyt_d2 = -(dp2 / (p2_va ** 2)) * (y2v - (y1v * y2v) / p1_va) * (a_flt[va] / rho0)
            G1 = (Phi_all[va].T * dyt_d1) @ Xa[va] / n
            G2 = (Phi_all[va].T * dyt_d2) @ Xa[va] / n
            psi_th1 = np.zeros((n, 3)); psi_th2 = np.zeros((n, 3))
            if anc1.sum() >= 6:
                psi_th1[anc1] = ((y1a[anc1] - expit(Xa[anc1] @ th1))[:, None] * Xa[anc1]) @ invH1.T * (n / float(anc1.sum()))
            if anc2.sum() >= 6:
                psi_th2[anc2] = ((y2a[anc2] - expit(Xa[anc2] @ th2))[:, None] * Xa[anc2]) @ invH2.T * (n / float(anc2.sum()))
            extra_det_infl += psi_th1 @ G1.T + psi_th2 @ G2.T
    finally:
        fac.RHO_0 = orig_rho

    xi = rng_b.standard_normal((n, 250))
    def eval_sc(eta_n0, eta_q0, eta_s0, yt, nok, ex_infl, off_if=None):
        delta, info = fac.solve_sieve_offset(Phi_all, eta_n0, yt, c_lam=fac.C_LAM)
        eta_n = eta_n0 + Phi_all @ delta
        psi_n = expit(eta_n)
        eta_q = eta_q0 + fac.PHI_QUAD @ delta
        psi_q = expit(eta_q)
        eta_s = eta_s0 + fac.PHI_SUP @ delta
        w_v = psi_n * (1.0 - psi_n)
        Q = (Phi_all.T * w_v) @ Phi_all / n + info["lam"] * np.eye(K)
        cond_Q = float(np.linalg.cond(Q))
        ok_ci = bool(nok and info["opt_ok"] and info["interior_ok"] and np.isfinite(cond_Q) and cond_Q <= 1e10)
        if not ok_ci:
            return dict(psi_g=psi_q, ci_valid=False, pw=0.0, unif=0.0, pw_w=np.nan, unif_w=np.nan)
        Q_inv = np.linalg.inv(Q)
        L = Phi_all * (yt - psi_n)[:, None] - info["lam"] * delta[None, :] + ex_infl
        infl = L @ Q_inv.T
        bq, bs = fac.PHI_QUAD, fac.PHI_SUP
        if off_if is not None:
            op = Q_inv @ ((Phi_all.T * w_v) @ B_all / n)
            infl = np.column_stack((infl, off_if))
            bq = np.column_stack((fac.PHI_QUAD, fac.bx(fac.QX) - fac.PHI_QUAD @ op))
            bs = np.column_stack((fac.PHI_SUP, fac.bx(fac.SX) - fac.PHI_SUP @ op))
        infl -= infl.mean(axis=0)
        V = (infl.T @ infl) / (n ** 2)
        seq = np.sqrt(np.maximum(np.sum((bq @ V) * bq, axis=1), 1e-14))
        ses = np.sqrt(np.maximum(np.sum((bs @ V) * bs, axis=1), 1e-14))
        pw = float(np.sum(fac.QWEIGHT * (np.abs(eta_q - fac.LOGIT_PSI0_QUAD) <= 1.96 * seq)))
        cu = float(np.quantile(np.max(np.abs(bs @ (infl.T @ xi / n)) / ses[:, None], axis=0), 0.95))
        unif = float(np.all(np.abs(eta_s - fac.LOGIT_PSI0_SUP) <= cu * ses))
        pw_w = float(np.mean(expit(eta_s + 1.96 * ses) - expit(eta_s - 1.96 * ses)))
        unif_w = float(np.mean(expit(eta_s + cu * ses) - expit(eta_s - cu * ses)))
        return dict(psi_g=psi_q, ci_valid=True, pw=pw, unif=unif, pw_w=pw_w, unif_w=unif_w)

    yt_ao = (a_flt / rho0) * H_oof
    yt_aoc = 0.5 + (a_flt / rho0) * (H_oof - 0.5)
    b_bar = 0.5 * (betas_iv[0] + betas_iv[1])
    yt_ivdr = m_iv_oof + (a_flt / rho0) * (H_oof - m_iv_oof)
    return {
        "AO": eval_sc(np.zeros(n), np.zeros(len(fac.QX)), np.zeros(len(fac.SX)), yt_ao, anc_nuis_ok, extra_det_infl),
        "AO-c": eval_sc(np.zeros(n), np.zeros(len(fac.QX)), np.zeros(len(fac.SX)), yt_aoc, anc_nuis_ok, extra_det_infl),
        "IV-DR": eval_sc(B_all @ b_bar, fac.B_QUAD @ b_bar, fac.B_SUP @ b_bar, yt_ivdr, anc_nuis_ok and iv_nuis_ok, extra_det_infl + extra_iv_infl, iv_query_infl),
    }


def _run_weak_iv_one(args):
    n, beta_p1, lam_w, seed = args
    rng = np.random.default_rng(seed)
    xi = rng.standard_normal((n, 250))
    x = rng.uniform(-1.5, 1.5, n)
    z = rng.binomial(1, fus.psi0_fn(x))
    a = (rng.random(n) < fus.rho0_fn(x)).astype(float)
    y1a = ((rng.random(n) < fus.p01_fn(x)) & (z == 1) & (a > 0.5)).astype(float)
    y2a = ((rng.random(n) < fus.p02_fn(x)) & (z == 1) & (a > 0.5)).astype(float)
    u = rng.uniform(-1.5, 1.5, (n, 2))
    w = rng.uniform(-1.5, 1.5, n)
    pi_z = expit(-0.20 + 0.40 * x - 0.30 * (x ** 2 - 0.75) + lam_w * w + 1.25 * z)
    s = ((rng.random(n) < pi_z) & (a < 0.5)).astype(float)
    eps = rng.normal(0.0, 0.55, size=(n, 2))
    L = 0.15 + 0.30 * x[:, None] + 0.25 * w[:, None] + 0.85 * u + 0.90 * z[:, None] + eps
    p_opp = expit(-0.25 + 0.30 * x[:, None] + beta_p1 * L)
    y_opp = ((rng.random((n, 2)) < p_opp) & (z[:, None] == 1) & (s[:, None] > 0.5)).astype(float)
    d = dict(x=x, w=w, u=u, L=L, y_opp=y_opp, s=s, a=a, y1a=y1a, y2a=y2a, z=z)

    fold = np.arange(n) % 2
    arm = fus.fit_arm_nuis(d, True, fold, K=4)
    Phi_q = fus.sieve_basis(fus.X_QUAD, 4)
    Phi_s = fus.sieve_basis(fus.X_SUP, 4)
    Phi_pl = fus.sieve_basis(fus.X_PLOT, 4)
    H = arm["H_p1_only"]
    rho_use = arm["rho_const"]
    det_ok = arm["det_p1_ok_flag"]
    prob_ao_ok = bool(arm["prob_det_p1_ok"] and arm["prob_rho_ok"])
    prob_iv_ok = bool(prob_ao_ok and all(arm["in_m_iv_folds"]))
    yt_ivdr = arm["m_iv_oof"] + (a / rho_use) * (H - arm["m_iv_oof"])
    r_ivdr = fus.eval_sieve_curve(
        arm["Phi"], Phi_q, Phi_s, Phi_pl,
        arm["eta_iv_n"], arm["eta_iv_q"], arm["eta_iv_g"], arm["eta_iv_pl"],
        yt_ivdr, bool(det_ok and arm["iv_ok_flag"]), (arm, "const", False, fold, True, None),
        xi, c_lam=fus.C_LAM, prob_guard_ok=prob_iv_ok,
    )
    r_ivdr["m_iv_q"] = expit(arm["eta_iv_q"])
    return r_ivdr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-file", "--out", dest="out_file", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=200)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    nw = max(1, args.workers or os.cpu_count() or 2)
    t0 = time.time()

    sparse_rows = []
    for rho0 in (0.025, 0.05, 0.20):
        tasks = [(6000, rho0, 1.0, 0.8, 2026119000 + int(rho0 * 10000) + r) for r in range(args.reps)]
        with ProcessPoolExecutor(max_workers=nw) as ex:
            outs = list(ex.map(_run_sparse_one, tasks, chunksize=8))
        for m in ("AO", "AO-c", "IV-DR"):
            recs = [o[m] for o in outs]
            C = np.array([r["psi_g"] for r in recs])
            iab = float(np.sum(fac.QWEIGHT * np.abs(C.mean(axis=0) - fac.PSI0_QUAD)))
            rimse = float(np.sqrt(np.sum(fac.QWEIGHT * np.mean((C - fac.PSI0_QUAD[None, :]) ** 2, axis=0))))
            valids = [r for r in recs if r["ci_valid"]]
            sparse_rows.append(dict(
                n=6000, rho_0=rho0, method=m, replications=args.reps,
                iab=round(iab, 4), rimse=round(rimse, 4),
                reported=round(len(valids) / args.reps, 3),
                pw_width=round(float(np.mean([r["pw_w"] for r in valids])), 3) if valids else None,
                unif_width=round(float(np.mean([r["unif_w"] for r in valids])), 3) if valids else None,
                pw_cp=round(float(np.mean([r["pw"] for r in recs])), 3),
                unif_cp=round(float(np.mean([r["unif"] for r in recs])), 3),
                pw_cp_cond=round(float(np.mean([r["pw"] for r in valids])), 3) if valids else None,
                unif_cp_cond=round(float(np.mean([r["unif"] for r in valids])), 3) if valids else None,
            ))

    weak_rows = []
    for bp1, lw in [(0.08, 0.12), (0.30, 0.40), (0.90, 1.15)]:
        tasks = [(4000, bp1, lw, 2026125000 + int(bp1 * 1000) + r) for r in range(args.reps)]
        with ProcessPoolExecutor(max_workers=nw) as ex:
            recs = list(ex.map(_run_weak_iv_one, tasks, chunksize=8))
        C = np.array([r["psi_q"] for r in recs])
        Cm = np.array([r["m_iv_q"] for r in recs])
        iab = float(np.sum(fus.W_QUAD * np.abs(C.mean(axis=0) - fus.PSI0_QUAD)))
        rimse = float(np.sqrt(np.sum(fus.W_QUAD * np.mean((C - fus.PSI0_QUAD[None, :]) ** 2, axis=0))))
        miv_rimse = float(np.sqrt(np.sum(fus.W_QUAD * np.mean((Cm - fus.PSI0_QUAD[None, :]) ** 2, axis=0))))
        valids = [r for r in recs if r["valid_ci"]]
        weak_rows.append(dict(
            n=4000, beta_p1=bp1, lambda_W=lw, replications=args.reps,
            m_iv_rimse=round(miv_rimse, 4), iab=round(iab, 4), rimse=round(rimse, 4),
            reported=round(len(valids) / args.reps, 3),
            pw_width=round(float(np.mean([r["pw_width_st"] for r in valids])), 3) if valids else None,
            unif_width=round(float(np.mean([r["unif_width_st"] for r in valids])), 3) if valids else None,
            pw_cp=round(float(np.mean([r["pw_st"] for r in recs])), 3),
            unif_cp=round(float(np.mean([r["unif_st"] for r in recs])), 3),
            unif_cp_cond=round(float(np.mean([r["unif_st"] for r in valids])), 3) if valids else None,
        ))

    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    args.out_file.write_text(json.dumps(dict(
        elapsed_sec=round(time.time() - t0, 2),
        sparse_rho_panel=sparse_rows,
        weak_iv_panel=weak_rows,
    ), indent=2), encoding="utf-8")
    print(f"SPARSE RHO & WEAK IV DONE in {time.time()-t0:.1f}s -> {args.out_file}")


if __name__ == "__main__":
    main()
