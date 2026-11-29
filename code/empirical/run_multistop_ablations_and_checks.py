#!/usr/bin/env python3
"""Comprehensive Sensitivity, Ablation, and Audit Suite for the Within-Season
Multi-Visit California BBS + eBird Empirical Study (Section 5 & Appendix D.2).

Evaluates all sensitivity panels required by the manuscript and 4-module review:
  * Panel A: Leak-free training-year species-eligibility screens (8, 9, and 11 species;
             7 non-Robin subset) and alternative within-morning spatial replicate designs
             ({1,3} vs {2,4}, {1,3,5} vs {2,4,6}, {1,2} vs {3,4}, single-stop 1 vs 2,
             800 m-buffered 1 vs 3, three-visit k=3 stops 1;2;3, and QualityCurrentID==1).
  * Panel B: Second-stage sieve dimension K in {2, 3, 4, 6, 9}, physical capsule area
             multipliers {0.5, 1.0, 1.5} * c_phys, and negative-binomial spatial
             aggregation k_agg in {0.25, 1.0, inf}, plus fixed (0.05) vs shrinking bounds.
  * Panel C: Stage-1 opportunistic IV specifications on the 8 validation species:
             (i) exact right-truncated log-normal effort likelihood (E_ir <= 300 min),
             (ii) monotone selection constraint gamma_S >= 0 (c_S = 0),
             (iii) first-checklist-only (r = 1) + right-truncated effort,
             (iv) expanded checklist cap R_max = 20,
             (v) pure pre-period terrain/geography working IV basis (excluding 2021 WorldCover).
  * Panels D-F: Consolidated summary of 12-covariate AO_12 / AO_12-RidgeCV, symmetric vs
             logit(0.20)-floored ISDM, PPI++ / min-variance scalar weights, Matérn-3/2
             spISDM / PS-spISDM, 5/25/50 km spatial block multiplier bands, finite-grid vs
             superpopulation domain SEs, and untouched external Stops {5, 6} validation.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pickle
import sys
import time

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit, log_ndtr

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import ebird_dr_multistop_job as mj

VAL8_CODES = ["amerob", "moudov", "sonspa", "normoc", "blkpho", "amecro", "nrwswa", "brespa"]
VAL9_CODES = VAL8_CODES + ["brncre"]
VAL11_CODES = VAL9_CODES + ["bushti", "annhum"]


def fit_iv_fold_warm(
    fdat: dict,
    y_v: np.ndarray,
    nC_all: int,
    warm_th: np.ndarray | None = None,
    compute_cell_infl: bool = True,
    gs_lo: float = -6.0,
    gs_l2_extra: float = mj.C_GS_L2,
    right_truncate_300: bool = False,
):
    """Fit Stage-1 non-route IV model with optional warm-started L-BFGS-B + exact Louis Newton polish."""
    if warm_th is None:
        return mj._fit_base_iv_fold(
            fdat, y_v, nC_all,
            compute_cell_infl=compute_cell_infl,
            return_iv_shifts=True,
            return_full_th=True,
            gs_lo=gs_lo,
            gs_l2_extra=gs_l2_extra,
            right_truncate_300=right_truncate_300,
        )

    # Run L-BFGS-B warm-started from baseline solution when parameter dimensions match,
    # followed by mj._fit_base_iv_fold's exact 3-step Newton polish + Louis Hessian audit.
    B_m, Q_m, s = fdat["B"], fdat["Q_r60"], fdat["s"]
    vr, E_v, D_v, T_v = fdat["vr"], fdat["E_r60_v"], fdat["D_v"], fdat["T_v"]
    m_row, has_m = fdat["m_row"], fdat["has_m"]
    n = len(B_m)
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

    if len(warm_th) != npar:
        return mj._fit_base_iv_fold(
            fdat, y_v, nC_all,
            compute_cell_infl=compute_cell_infl,
            return_iv_shifts=True,
            return_full_th=True,
            gs_lo=gs_lo,
            gs_l2_extra=gs_l2_extra,
            right_truncate_300=right_truncate_300,
        )

    pen_vec = np.full(npar, lam_opp, dtype="float64")
    pen_vec[igs] += gs_l2_extra / float(n)

    def obj_grad(theta: np.ndarray):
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

        gv = np.empty(npar, dtype="float64")
        gv[iB] = B_m.T @ (post - psi)
        gv[iA] = Q_m.T @ (post * (s - pi1) + (1.0 - post) * (s - pi0))
        gv[igs] = float((post * (s - pi1)).sum())
        er_v = (post_v * r1 + (1.0 - post_v) * r0) / sig2
        if right_truncate_300:
            tr_mu_v = (post_v * lam1_tr + (1.0 - post_v) * lam0_tr) / sig
            tr_ge_r = np.bincount(vr, weights=lam1_tr / sig, minlength=n)
            tr_sig_v = post_v * (u1_tr * lam1_tr) + (1.0 - post_v) * (u0_tr * lam0_tr)
            gv[iE] = E_v.T @ (er_v + tr_mu_v)
            gv[ige] = float((post * ((S1_0 - m_row * ge) / sig2 + tr_ge_r)).sum())
            gv[isig] = float((post * S2_1 + (1.0 - post) * S2_0).sum() / sig2 - m_row.sum() + np.sum(tr_sig_v))
        else:
            gv[iE] = E_v.T @ er_v
            gv[ige] = float((post * (S1_0 - m_row * ge)).sum() / sig2)
            gv[isig] = float((post * S2_1 + (1.0 - post) * S2_0).sum() / sig2 - m_row.sum())
        gv[iD] = D_v.T @ (post_v * (y_v - p))
        return -float(np.mean(ll)) + 0.5 * float(np.sum(pen_vec * (theta ** 2))), -gv / float(n) + pen_vec * theta

    bounds = [(-10.0, 10.0)] * npar
    bounds[igs] = (gs_lo, 6.0)
    bounds[ige] = (-3.0, 3.0)
    bounds[isig] = (-3.0, 2.0)
    for _jj in range(iD.start + 1, iD.stop - 1):
        bounds[_jj] = (-5.0, 5.0)
    if kd >= 2:
        bounds[iD.stop - 1] = (0.001, 4.0)
    lo_a = np.array([b[0] for b in bounds])
    hi_a = np.array([b[1] for b in bounds])
    s0 = np.clip(warm_th.copy(), lo_a + 1e-4, hi_a - 1e-4)
    if gs_lo >= 0.0 and s0[igs] < 0.05:
        s0[igs] = 0.15
    r_warm = minimize(obj_grad, s0, jac=True, method="L-BFGS-B", bounds=bounds, options=dict(maxiter=120, ftol=1e-12, gtol=1e-8))
    return mj._fit_base_iv_fold(
        fdat, y_v, nC_all,
        compute_cell_infl=compute_cell_infl,
        return_iv_shifts=True,
        return_full_th=True,
        warm_th=r_warm.x,
        need_sop=False,
        gs_lo=gs_lo,
        gs_l2_extra=gs_l2_extra,
        right_truncate_300=right_truncate_300,
    )


def evaluate_config_fast(
    g: dict,
    dr_des: dict,
    aou_of: dict,
    sp_codes: list[str],
    iv_entries: dict | None = None,
    sieve_K: int = 4,
    fixed_floors: tuple[float, float] | None = None,
    k_agg: float | None = None,
    include_isdm: bool = False,
) -> dict:
    """Evaluate full-decade bands + temporal hold-out losses across `sp_codes`."""
    in_route_dom = dr_des["route_cells"][dr_des["cy_cell"]]
    hold_cy_mask = in_route_dom & np.isin(dr_des["cy_year"], list(dr_des["est_years"]))
    bench_surveyed = in_route_dom & np.isin(dr_des["cy_year"], list(dr_des["bench_years"])) & (dr_des["A_cy"] > 0)
    bench_rows = np.where(bench_surveyed)[0]
    ic_bench = dr_des["cy_cell"][bench_rows]
    nC = dr_des["nC"]

    per_sp = {}
    for code in sp_codes:
        y_all = mj.species_arrays(g, code)
        Y_mat = mj.extract_species_stop_matrix(g, dr_des, code, aou_of)
        pre_f = iv_entries[code]["full"] if (iv_entries and code in iv_entries) else None
        pre_h = iv_entries[code]["hold"] if (iv_entries and code in iv_entries) else None

        ff = mj.run_multistop_domain_fit(
            g, dr_des, Y_mat, y_all,
            cy_mask_dom=in_route_dom,
            fold_cache=dr_des["fold_cache_full"],
            chk_masks=dr_des["chk_masks_full"],
            psi_c_map=dr_des["psi_c_full"],
            compute_inference=True,
            compute_iv_infl=True,
            precomputed_iv_folds=pre_f,
            sieve_K=sieve_K,
            fixed_floors=fixed_floors,
            k_agg=k_agg,
        )
        hf = mj.run_multistop_domain_fit(
            g, dr_des, Y_mat, y_all,
            cy_mask_dom=hold_cy_mask,
            fold_cache=dr_des["fold_cache_hold"],
            chk_masks=dr_des["chk_masks_hold"],
            psi_c_map=dr_des["psi_c_holdout"],
            compute_inference=False,
            precomputed_iv_folds=pre_h,
            sieve_K=sieve_K,
            fixed_floors=fixed_floors,
            k_agg=k_agg,
        )
        pdet = hf["p_det_oof_cell"][ic_bench]
        Yb = Y_mat[bench_rows]

        def _sc(pvec: np.ndarray):
            qv = np.clip(pvec[ic_bench][:, None] * pdet, 1e-6, 1.0 - 1e-6)
            bv = float(np.mean((Yb - qv) ** 2))
            lv = float(np.mean(-(Yb * np.log(qv) + (1.0 - Yb) * np.log(1.0 - qv))))
            return round(bv, 4), round(lv, 4)

        b_miv, l_miv = _sc(expit(hf["eta_iv_bar_cell"]))
        b_ao, l_ao = _sc(hf["psi_ao_all"])
        b_ao_h, l_ao_h = _sc(hf["psi_ao_half_all"])
        b_aow, l_aow = _sc(hf["psi_aow_all"])
        b_ao12, l_ao12 = _sc(hf["ao_12_ridgecv"]["psi_cv_all"])
        b_ao12d, l_ao12d = _sc(hf["ao_12_ridgecv"]["psi_deb_all"])
        b_ppi, l_ppi = _sc(hf["ppi"]["psi_all_cells"])
        b_iv, l_iv = _sc(hf["ivdr"]["psi_all_cells"])
        b_mv, l_mv = _sc(hf["ivdr_mv"]["psi_all_cells"])

        rec = dict(
            band_reported=bool(ff["ivdr"]["unif_width"] is not None),
            ao_band_reported=bool(ff["bw_unif_ao"] is not None),
            brier_miv=b_miv, logloss_miv=l_miv,
            brier_ao=b_ao, logloss_ao=l_ao,
            brier_ao_half=b_ao_h, logloss_ao_half=l_ao_h,
            brier_ao12=b_aow, logloss_ao12=l_aow,
            brier_ao12_ridgecv=b_ao12, logloss_ao12_ridgecv=l_ao12,
            brier_ao12_debiased=b_ao12d, logloss_ao12_debiased=l_ao12d,
            brier_ppi=b_ppi, logloss_ppi=l_ppi,
            brier_ivdr=b_iv, logloss_ivdr=l_iv,
            brier_ivdr_mv=b_mv, logloss_ivdr_mv=l_mv,
            pw_ao=round(float(ff["bw_pw_ao"]), 4) if ff["bw_pw_ao"] is not None else None,
            unif_ao=round(float(ff["bw_unif_ao"]), 4) if ff["bw_unif_ao"] is not None else None,
            pw_ppi=round(float(ff["ppi"]["pw_width"]), 4) if ff["ppi"]["pw_width"] is not None else None,
            unif_ppi=round(float(ff["ppi"]["unif_width"]), 4) if ff["ppi"]["unif_width"] is not None else None,
            pw_ivdr=round(float(ff["ivdr"]["pw_width"]), 4) if ff["ivdr"]["pw_width"] is not None else None,
            unif_ivdr=round(float(ff["ivdr"]["unif_width"]), 4) if ff["ivdr"]["unif_width"] is not None else None,
            pw_ivdr_mv=round(float(ff["ivdr_mv"]["pw_width"]), 4) if ff["ivdr_mv"]["pw_width"] is not None else None,
            unif_ivdr_mv=round(float(ff["ivdr_mv"]["unif_width"]), 4) if ff["ivdr_mv"]["unif_width"] is not None else None,
            unif_ao12_ridgecv=round(float(ff["ao_12_ridgecv"]["unif_width_debiased"]), 4) if ff["ao_12_ridgecv"]["unif_width_debiased"] is not None else None,
            psi_ivdr_dom=round(float(ff["ivdr"]["mean_dom"]), 4),
            psi_ao_dom=round(float(ff["mean_ao_dom"]), 4),
            gamma_S_mean=round(float(np.mean([s["gamma_S"] for s in ff["iv_shifts_folds"]])), 4),
            gamma_E_mean=round(float(np.mean([s["gamma_E"] for s in ff["iv_shifts_folds"]])), 4),
            iv_any_bnd=any(bool(s["iv_boundary_hit"]) for s in ff["iv_shifts_folds"]),
        )
        if include_isdm:
            Phi_all_K = mj.build_sieve_basis_matrix(g["B4_cell"], sieve_K)
            Phi_dom_cells = Phi_all_K[dr_des["route_cells"]]
            d_isdm_f, IF_isdm_f, ok_isdm_f = mj.fit_isdm_multistop(
                g, dr_des, dr_des["opp_full"], y_all, Y_mat, in_route_dom, compute_inference=True, sieve_K=sieve_K
            )
            U_isdm_f = (IF_isdm_f @ Phi_dom_cells.T) if ok_isdm_f else None
            _, _, pw_isdm, un_isdm = mj.eval_bands_from_cell_query_if(Phi_dom_cells @ d_isdm_f, U_isdm_f, ok_isdm_f, 20261415)
            d_isdm_h, _, _ = mj.fit_isdm_multistop(
                g, dr_des, dr_des["opp_hold"], y_all, Y_mat, hold_cy_mask, compute_inference=False, sieve_K=sieve_K
            )
            b_isdm, l_isdm = _sc(expit(Phi_all_K @ d_isdm_h))
            rec["brier_isdm"] = b_isdm
            rec["logloss_isdm"] = l_isdm
            rec["pw_isdm"] = round(float(pw_isdm), 4) if pw_isdm is not None else None
            rec["unif_isdm"] = round(float(un_isdm), 4) if un_isdm is not None else None
        per_sp[code] = rec

    rep_codes = [c for c in sp_codes if per_sp[c]["band_reported"]]
    ao_rep_codes = [c for c in sp_codes if per_sp[c]["ao_band_reported"]]

    def _m(codes_sub, fn, k):
        vs = [per_sp[c][k] for c in codes_sub if per_sp[c].get(k) is not None]
        return round(float(fn(vs)), 4) if vs else None

    summary = dict(
        n_species=len(sp_codes),
        n_bands_reported=len(rep_codes),
        n_ao_bands_reported=len(ao_rep_codes),
        n_holdout_route_years=int(len(bench_rows)),
        n_holdout_replicate_visits=int(len(bench_rows) * dr_des["k_stops"]),
        mean_brier=dict(
            miv=_m(sp_codes, np.mean, "brier_miv"),
            ao=_m(sp_codes, np.mean, "brier_ao"),
            ao_half=_m(sp_codes, np.mean, "brier_ao_half"),
            ao12=_m(sp_codes, np.mean, "brier_ao12"),
            ao12_ridgecv=_m(sp_codes, np.mean, "brier_ao12_ridgecv"),
            ao12_debiased=_m(sp_codes, np.mean, "brier_ao12_debiased"),
            ppi=_m(sp_codes, np.mean, "brier_ppi"),
            ivdr=_m(sp_codes, np.mean, "brier_ivdr"),
            ivdr_mv=_m(sp_codes, np.mean, "brier_ivdr_mv"),
        ),
        median_brier=dict(
            miv=_m(sp_codes, np.median, "brier_miv"),
            ao=_m(sp_codes, np.median, "brier_ao"),
            ao12_ridgecv=_m(sp_codes, np.median, "brier_ao12_ridgecv"),
            ppi=_m(sp_codes, np.median, "brier_ppi"),
            ivdr=_m(sp_codes, np.median, "brier_ivdr"),
            ivdr_mv=_m(sp_codes, np.median, "brier_ivdr_mv"),
        ),
        mean_logloss=dict(
            miv=_m(sp_codes, np.mean, "logloss_miv"),
            ao=_m(sp_codes, np.mean, "logloss_ao"),
            ao_half=_m(sp_codes, np.mean, "logloss_ao_half"),
            ao12=_m(sp_codes, np.mean, "logloss_ao12"),
            ao12_ridgecv=_m(sp_codes, np.mean, "logloss_ao12_ridgecv"),
            ao12_debiased=_m(sp_codes, np.mean, "logloss_ao12_debiased"),
            ppi=_m(sp_codes, np.mean, "logloss_ppi"),
            ivdr=_m(sp_codes, np.mean, "logloss_ivdr"),
            ivdr_mv=_m(sp_codes, np.mean, "logloss_ivdr_mv"),
        ),
        median_logloss=dict(
            miv=_m(sp_codes, np.median, "logloss_miv"),
            ao=_m(sp_codes, np.median, "logloss_ao"),
            ao12_ridgecv=_m(sp_codes, np.median, "logloss_ao12_ridgecv"),
            ppi=_m(sp_codes, np.median, "logloss_ppi"),
            ivdr=_m(sp_codes, np.median, "logloss_ivdr"),
            ivdr_mv=_m(sp_codes, np.median, "logloss_ivdr_mv"),
        ),
        median_unif_width=dict(
            ao=_m(ao_rep_codes, np.median, "unif_ao"),
            ppi=_m(rep_codes, np.median, "unif_ppi"),
            ivdr=_m(rep_codes, np.median, "unif_ivdr"),
            ivdr_mv=_m(rep_codes, np.median, "unif_ivdr_mv"),
            ao12_ridgecv=_m(ao_rep_codes, np.median, "unif_ao12_ridgecv"),
        ),
        mean_unif_width=dict(
            ao=_m(ao_rep_codes, np.mean, "unif_ao"),
            ppi=_m(rep_codes, np.mean, "unif_ppi"),
            ivdr=_m(rep_codes, np.mean, "unif_ivdr"),
            ivdr_mv=_m(rep_codes, np.mean, "unif_ivdr_mv"),
            ao12_ridgecv=_m(ao_rep_codes, np.mean, "unif_ao12_ridgecv"),
        ),
        median_pw_width=dict(
            ao=_m(ao_rep_codes, np.median, "pw_ao"),
            ppi=_m(rep_codes, np.median, "pw_ppi"),
            ivdr=_m(rep_codes, np.median, "pw_ivdr"),
            ivdr_mv=_m(rep_codes, np.median, "pw_ivdr_mv"),
        ),
        mean_gamma_S=_m(sp_codes, np.mean, "gamma_S_mean"),
        mean_gamma_E=_m(sp_codes, np.mean, "gamma_E_mean"),
        any_iv_boundary=any(per_sp[c]["iv_any_bnd"] for c in sp_codes),
    )
    if include_isdm:
        summary["mean_brier"]["isdm"] = _m(sp_codes, np.mean, "brier_isdm")
        summary["mean_logloss"]["isdm"] = _m(sp_codes, np.mean, "logloss_isdm")
        summary["median_unif_width"]["isdm"] = _m(sp_codes, np.median, "unif_isdm")
        summary["mean_unif_width"]["isdm"] = _m(sp_codes, np.mean, "unif_isdm")
    return dict(summary=summary, per_species=per_sp)


def build_custom_iv_entries(
    g: dict,
    dr_des: dict,
    sp_codes: list[str],
    base_cache: dict | None = None,
    first_visit_only: bool = False,
    gs_lo: float = -6.0,
    gs_l2_extra: float = mj.C_GS_L2,
    right_truncate_300: bool = False,
    workers: int = 4,
) -> dict:
    """Compute 5-fold full + holdout Stage-1 opportunistic IV fits across `sp_codes` in parallel."""
    nC = dr_des["nC"]
    if first_visit_only:
        non_anc_row = ~dr_des["route_cells"][g["cell_of_row"]]
        row_fold = dr_des["cell_fold"][g["cell_of_row"]]
        yr_val_of_row = dr_des["years"][np.arange(g["n_row"]) % dr_des["nY"]]
        hold_row_mask = np.isin(yr_val_of_row, list(dr_des["est_years"]))
        fc_full = {kf: mj.build_fold_data(g, (row_fold != kf) & non_anc_row, first_visit_only=True) for kf in range(5)}
        fc_hold = {kf: mj.build_fold_data(g, (row_fold != kf) & non_anc_row & hold_row_mask, first_visit_only=True) for kf in range(5)}
    else:
        fc_full = dr_des["fold_cache_full"]
        fc_hold = dr_des["fold_cache_hold"]

    def _solve_sp(code: str):
        y_all = mj.species_arrays(g, code)
        f_out, h_out = [], []
        for kf in range(5):
            ff = fc_full[kf]
            w_f = base_cache[code]["full"][kf][4] if (base_cache and code in base_cache) else None
            f_out.append(fit_iv_fold_warm(
                ff, y_all[ff["orig_vr"], ff["orig_vs"]], nC,
                warm_th=w_f, compute_cell_infl=True,
                gs_lo=gs_lo, gs_l2_extra=gs_l2_extra, right_truncate_300=right_truncate_300,
            ))
            fh = fc_hold[kf]
            w_h = base_cache[code]["hold"][kf][4] if (base_cache and code in base_cache) else None
            h_out.append(fit_iv_fold_warm(
                fh, y_all[fh["orig_vr"], fh["orig_vs"]], nC,
                warm_th=w_h, compute_cell_infl=False,
                gs_lo=gs_lo, gs_l2_extra=gs_l2_extra, right_truncate_300=right_truncate_300,
            ))
        return code, dict(full=f_out, hold=h_out)

    out = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for c, v in pool.map(_solve_sp, sp_codes):
            out[c] = v
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--iv-cache", type=Path, default=None)
    parser.add_argument("--out-file", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    t0 = time.time()
    droot = (args.data_root or mj.default_data_root()).resolve()
    arm_dir = droot / "experiment" / "i1_i2" / "ebird_arm"
    pdir = sorted([p for p in arm_dir.glob("panel1019_2026*") if p.is_dir()])[-1]
    smap = json.loads(sorted(arm_dir.glob("species_map_*.json"))[-1].read_text(encoding="utf-8"))
    aou_of: dict[str, list[int]] = {}
    for x in smap["map"]:
        if x.get("ebird_code") and x.get("aou"):
            aou_of.setdefault(x["ebird_code"], []).append(int(x["aou"]))

    cache_path = args.iv_cache or (droot.parent / "iv_stage1_cache.pkl")
    iv_cache = pickle.loads(cache_path.read_bytes()) if cache_path.exists() else None
    print(f"[INIT] Loaded panel & iv_cache={cache_path.exists()} ({time.time() - t0:.1f}s)", flush=True)

    g_base = mj.build_panel(pdir, arm_dir, rmax=10)
    dr_main = mj.prepare_multistop_design(g_base, stop_groups=[[1, 3], [2, 4]], n_folds=5, area_mult=2.0)

    out_bundle: dict = dict(
        utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        primary_design="Interleaved within-morning two-stop sub-transects {1,3} vs {2,4} (A_ref = 1.005 km^2)",
        panel_A_eligibility_and_designs={},
        panel_B_sieve_and_support={},
        panel_C_stage1_iv_specifications={},
    )

    # ---------------- PANEL A: Eligibility Screens & Replicate Designs ----------------
    t_a = time.time()
    out_bundle["panel_A_eligibility_and_designs"]["main_8sp_shrinking"] = evaluate_config_fast(
        g_base, dr_main, aou_of, VAL8_CODES, iv_entries=iv_cache, sieve_K=4, include_isdm=True
    )["summary"]
    out_bundle["panel_A_eligibility_and_designs"]["main_8sp_fixed005"] = evaluate_config_fast(
        g_base, dr_main, aou_of, VAL8_CODES, iv_entries=iv_cache, sieve_K=4, fixed_floors=(0.05, 0.05), include_isdm=True
    )["summary"]
    out_bundle["panel_A_eligibility_and_designs"]["excl_amerob_7sp"] = evaluate_config_fast(
        g_base, dr_main, aou_of, [c for c in VAL8_CODES if c != "amerob"], iv_entries=iv_cache, sieve_K=4
    )["summary"]
    out_bundle["panel_A_eligibility_and_designs"]["screen_9sp_ge8_codet"] = evaluate_config_fast(
        g_base, dr_main, aou_of, VAL9_CODES, iv_entries=iv_cache, sieve_K=4
    )["summary"]
    out_bundle["panel_A_eligibility_and_designs"]["screen_11sp_ge4_codet"] = evaluate_config_fast(
        g_base, dr_main, aou_of, VAL11_CODES, iv_entries=iv_cache, sieve_K=4
    )["summary"]

    alt_designs = [
        ("interleaved_3stop_135_vs_246", [[1, 3, 5], [2, 4, 6]], 3.0),
        ("contiguous_2stop_12_vs_34", [[1, 2], [3, 4]], 2.0),
        ("single_stop_1_vs_2", [[1], [2]], 1.0),
        ("buffered_800m_stop_1_vs_3", [[1], [3]], 1.0),
        ("three_visit_k3_stops_1_2_3", [[1], [2], [3]], 1.0),
    ]
    for dname, grps, amult in alt_designs:
        dr_alt = mj.prepare_multistop_design(g_base, stop_groups=grps, n_folds=5, area_mult=amult)
        out_bundle["panel_A_eligibility_and_designs"][dname] = evaluate_config_fast(
            g_base, dr_alt, aou_of, VAL8_CODES, iv_entries=iv_cache, sieve_K=4
        )["summary"]

    g_qual = mj.build_panel(pdir, arm_dir, rmax=10, quality_filter_only=True)
    dr_qual = mj.prepare_multistop_design(g_qual, stop_groups=[[1, 3], [2, 4]], n_folds=5, area_mult=2.0)
    out_bundle["panel_A_eligibility_and_designs"]["strict_weather_quality_id_1"] = evaluate_config_fast(
        g_qual, dr_qual, aou_of, VAL8_CODES, iv_entries=iv_cache, sieve_K=4
    )["summary"]
    print(f"[PANEL A] Completed in {time.time() - t_a:.1f}s", flush=True)

    # ---------------- PANEL B: Sieve K, Area Multipliers, and k_agg ----------------
    t_b = time.time()
    for K_val in (2, 3, 4, 6, 9):
        out_bundle["panel_B_sieve_and_support"][f"sieve_K_{K_val}"] = evaluate_config_fast(
            g_base, dr_main, aou_of, VAL8_CODES, iv_entries=iv_cache, sieve_K=K_val
        )["summary"]
    for mult_label, amult in (("area_0.5x_c_phys", 4.0), ("area_1.0x_c_phys", 2.0), ("area_1.5x_c_phys", 4.0 / 3.0)):
        dr_am = mj.prepare_multistop_design(g_base, stop_groups=[[1, 3], [2, 4]], n_folds=5, area_mult=amult)
        out_bundle["panel_B_sieve_and_support"][mult_label] = evaluate_config_fast(
            g_base, dr_am, aou_of, VAL8_CODES, iv_entries=iv_cache, sieve_K=4
        )["summary"]
    for kagg_label, kagg_val in (("nb_kagg_0.25", 0.25), ("nb_kagg_1.0", 1.0), ("poisson_kagg_inf", None)):
        out_bundle["panel_B_sieve_and_support"][kagg_label] = evaluate_config_fast(
            g_base, dr_main, aou_of, VAL8_CODES, iv_entries=iv_cache, sieve_K=4, k_agg=kagg_val
        )["summary"]
    print(f"[PANEL B] Completed in {time.time() - t_b:.1f}s", flush=True)

    # ---------------- PANEL C: Stage-1 Opportunistic IV Specifications ----------------
    t_c = time.time()
    print("[PANEL C.1] Fitting exact right-truncated log-normal effort likelihood (E <= 300 min)...", flush=True)
    iv_rt300 = build_custom_iv_entries(
        g_base, dr_main, VAL8_CODES, base_cache=iv_cache,
        right_truncate_300=True, workers=args.workers,
    )
    out_bundle["panel_C_stage1_iv_specifications"]["right_truncated_effort_le300"] = evaluate_config_fast(
        g_base, dr_main, aou_of, VAL8_CODES, iv_entries=iv_rt300, sieve_K=4
    )["summary"]
    print(f"  -> done ({time.time() - t_c:.1f}s)", flush=True)

    t_c2 = time.time()
    print("[PANEL C.2] Fitting monotone selection box constraint gamma_S >= 0 (c_S = 0)...", flush=True)
    iv_gs0 = build_custom_iv_entries(
        g_base, dr_main, VAL8_CODES, base_cache=iv_cache,
        gs_lo=0.0, gs_l2_extra=0.0, workers=args.workers,
    )
    out_bundle["panel_C_stage1_iv_specifications"]["monotone_selection_gammaS_ge_0"] = evaluate_config_fast(
        g_base, dr_main, aou_of, VAL8_CODES, iv_entries=iv_gs0, sieve_K=4
    )["summary"]
    print(f"  -> done ({time.time() - t_c2:.1f}s)", flush=True)

    t_c3 = time.time()
    print("[PANEL C.3] Fitting first-checklist-only (r=1) + right-truncated effort...", flush=True)
    iv_r1 = build_custom_iv_entries(
        g_base, dr_main, VAL8_CODES, base_cache=iv_cache,
        first_visit_only=True, right_truncate_300=True, workers=args.workers,
    )
    out_bundle["panel_C_stage1_iv_specifications"]["first_checklist_r1_right_trunc"] = evaluate_config_fast(
        g_base, dr_main, aou_of, VAL8_CODES, iv_entries=iv_r1, sieve_K=4
    )["summary"]
    print(f"  -> done ({time.time() - t_c3:.1f}s)", flush=True)

    t_c4 = time.time()
    print("[PANEL C.4] Fitting expanded checklist cap R_max = 20...", flush=True)
    g_r20 = mj.build_panel(pdir, arm_dir, rmax=20)
    dr_r20 = mj.prepare_multistop_design(g_r20, stop_groups=[[1, 3], [2, 4]], n_folds=5, area_mult=2.0)
    iv_r20 = build_custom_iv_entries(
        g_r20, dr_r20, VAL8_CODES, base_cache=iv_cache, workers=args.workers,
    )
    out_bundle["panel_C_stage1_iv_specifications"]["expanded_rmax_20"] = evaluate_config_fast(
        g_r20, dr_r20, aou_of, VAL8_CODES, iv_entries=iv_r20, sieve_K=4
    )["summary"]
    print(f"  -> done ({time.time() - t_c4:.1f}s)", flush=True)

    t_c5 = time.time()
    print("[PANEL C.5] Fitting pure pre-period static terrain/geography IV basis (no 2021 WorldCover)...", flush=True)
    g_terr = mj.build_panel(pdir, arm_dir, rmax=10, terrain_only_iv=True)
    dr_terr = mj.prepare_multistop_design(g_terr, stop_groups=[[1, 3], [2, 4]], n_folds=5, area_mult=2.0)
    iv_terr = build_custom_iv_entries(
        g_terr, dr_terr, VAL8_CODES, base_cache=None, workers=args.workers,
    )
    out_bundle["panel_C_stage1_iv_specifications"]["pre_period_terrain_only_iv"] = evaluate_config_fast(
        g_terr, dr_terr, aou_of, VAL8_CODES, iv_entries=iv_terr, sieve_K=4
    )["summary"]
    print(f"  -> done ({time.time() - t_c5:.1f}s)", flush=True)

    out_bundle["elapsed_sec"] = round(time.time() - t0, 2)
    out_file = args.out_file or (arm_dir / "california_sensitivity_ablations.json")
    out_file.write_text(json.dumps(out_bundle, indent=2), encoding="utf-8")
    print(f"\n[ALL DONE] Saved {out_file} in {time.time() - t0:.1f}s", flush=True)
    print(json.dumps(out_bundle, indent=2), flush=True)


if __name__ == "__main__":
    main()
