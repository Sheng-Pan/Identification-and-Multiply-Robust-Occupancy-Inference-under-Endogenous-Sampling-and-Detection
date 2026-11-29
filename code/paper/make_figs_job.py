#!/usr/bin/env python3
"""Generate the four vector figures for the functional conditional occupancy
paper targeting psi_0(x) = P(Z = 1 | X = x) via Offset-Calibrated Orthogonal
Logistic Sieve IV-DR.

Figures:
  * fig1_bias.pdf     -- Study 1 bivariate surface RIMSE across gamma_S and gamma_E
                         (including equal-centring zero-offset control AO-c when present)
  * fig2_coverage.pdf -- Study 3 nonlinear curve psi_0(x) recovery in Case A & Case B
  * fig3_species.pdf  -- California reference-support (1.01 km^2 interleaved two-stop)
                         elevation-gradient curves under the 12->4 specification with
                         95% pointwise and simultaneous bands across all four focal species
  * fig4_anchor.pdf   -- California held-out replicate Bernoulli log-loss (1,074 visits)
                         & 95% simultaneous confidence band widths across all eight
                         validation species (including AO_12-RidgeCV)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def default_data_root() -> Path:
    for env_k in ("EBIRD_DRIVE_ROOT", "ECOLOGY_PROJECT_ROOT"):
        v = os.environ.get(env_k)
        if v and Path(v).exists():
            return Path(v)
    here = Path(__file__).resolve()
    for anc in [here.parent, *here.parents]:
        for cand_sub in ("ebird_root", "ebird_local"):
            if (anc / cand_sub / "experiment").is_dir():
                return anc / cand_sub
        if (anc / "experiment" / "i1_i2").is_dir():
            return anc
    return here.parents[2]


def default_fig_out(data_root: Path) -> Path:
    return data_root / "fig"


plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.size": 8,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
    "mathtext.fontset": "stix",
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
})

SIM_METHODS = [
    ("NSDM", "NSDM", "#B4462A", "o", "-"),
    ("SO-E", "SO-E", "#C99A2E", "s", "-"),
    ("SO-L", "SO-L", "#7B5E9B", "^", "-"),
    ("IPW", "IPW", "#5C9EAD", "p", ":"),
    ("IPW-L", "IPW-L", "#3E7CB1", "D", "-"),
    ("ISDM", "ISDM", "#D95F02", ">", "--"),
    ("AO", "AO", "#8C6D46", "P", "-"),
    ("AO-c", r"AO ($b=\frac{1}{2}$)", "#A67C52", "h", "--"),
    ("IV-DR", "IV-DR", "#1B7A4B", "v", "-"),
    ("Oracle", "Oracle", "#555555", "x", ":"),
]


def _require_keys(mapping: dict, keys: list[str], context: str) -> None:
    missing = [k for k in keys if k not in mapping]
    if missing:
        raise ValueError(f"{context} is missing required keys: {missing}")


def fig1_rimse(exp_dir: Path, out_dir: Path) -> None:
    raw_rows = list(json.loads((exp_dir / "iv_dr_factorial_func_mc.json").read_text())["stratified"])
    aoc_path = exp_dir / "iv_dr_factorial_centred_ao_mc.json"
    if aoc_path.exists():
        aoc_rows = [
            r for r in json.loads(aoc_path.read_text())["stratified"]
            if r["method"] == "AO-c"
        ]
        raw_rows.extend(aoc_rows)
    has_ipwl = any(r["method"] == "IPW-L" for r in raw_rows)
    alias_map = {} if has_ipwl else {"IPW": "IPW-L"}
    rows = [{**r, "method": alias_map.get(r["method"], r["method"])} for r in raw_rows]
    present = {r["method"] for r in rows}
    active_methods = [spec for spec in SIM_METHODS if spec[0] in present]
    req = {"NSDM", "SO-E", "SO-L", "ISDM", "AO", "IV-DR", "Oracle"}
    if not req.issubset(present):
        raise ValueError(f"iv_dr_factorial_func_mc.json is missing required comparator methods: {sorted(req - present)}")
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.55), sharey=True)
    for ax, key, lab in zip(
        axes,
        ("gamma_s", "gamma_e"),
        (r"selection strength $\gamma_S$", r"effort shift $\gamma_E$"),
    ):
        lv = sorted({r[key] for r in rows})
        for m, name, col, mk, ls in active_methods:
            vals = [
                float(np.sqrt(np.mean([r["rimse"] ** 2 for r in rows if r["method"] == m and r[key] == l])))
                for l in lv
            ]
            lw = 1.45 if m == "IV-DR" else 0.95
            ax.plot(lv, vals, marker=mk, ms=3.5, lw=lw, ls=ls, color=col, label=name)
        ax.set_xlabel(lab)
        ax.set_xticks(lv)
        ax.grid(axis="y", lw=0.3, color="0.9")
    axes[0].set_ylim(bottom=0.0)
    axes[0].set_ylabel(r"curve $\mathrm{RIMSE}$ for $\psi_0(x)$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.15),
               handlelength=1.35, columnspacing=0.9, handletextpad=0.32)
    axes[0].text(-0.15, 1.02, "A", transform=axes[0].transAxes, fontsize=10, fontweight="bold")
    axes[1].text(-0.09, 1.02, "B", transform=axes[1].transAxes, fontsize=10, fontweight="bold")
    fig.savefig(out_dir / "fig1_bias.pdf")
    plt.close(fig)


def fig2_curve_recovery(exp_dir: Path, out_dir: Path) -> None:
    pc = json.loads((exp_dir / "iv_dr_fusion_func_mc.json").read_text())["plot_curves"]
    _require_keys(pc, ["Case A", "Case B"], "iv_dr_fusion_func_mc.json[plot_curves]")
    ca = pc["Case A"]
    cb = pc["Case B"]
    _require_keys(
        ca,
        ["x", "psi0", "mean_m_iv", "mean_isdm", "mean_ivdr", "band_q025", "band_q975"],
        "iv_dr_fusion_func_mc.json[plot_curves][Case A]",
    )
    _require_keys(
        cb,
        ["x", "psi0", "mean_isdm", "mean_ao", "mean_sodr", "mean_ivdr", "band_q025", "band_q975"],
        "iv_dr_fusion_func_mc.json[plot_curves][Case B]",
    )

    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.65), sharey=True)

    x = np.array(ca["x"])
    ax = axes[0]
    ax.fill_between(x, ca["band_q025"], ca["band_q975"], color="#1B7A4B", alpha=0.18, label="IV-DR 2.5–97.5% range")
    ax.plot(x, ca["psi0"], color="black", lw=1.25, ls="--", label=r"True $\psi_0(x)$")
    ax.plot(x, ca["mean_m_iv"], color="#B4462A", lw=1.05, ls="-.", label=r"Working $\widehat\psi_{\mathrm{IV}}(x)$")
    ax.plot(x, ca["mean_isdm"], color="#D95F02", lw=1.05, ls=":", label=r"ISDM $\widehat\psi(x)$")
    ax.plot(x, ca["mean_ivdr"], color="#1B7A4B", lw=1.45, label=r"IV-DR $\widehat\psi(x)$")
    ax.set_title(r"Case A (misspecified IV model)", fontsize=8)
    ax.set_xlabel(r"habitat covariate $x$")
    ax.set_ylabel(r"conditional occupancy $\psi(x)$")
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="lower right", fontsize=6.6, handlelength=1.4)
    ax.text(-0.15, 1.03, "A", transform=ax.transAxes, fontsize=10, fontweight="bold")

    ax = axes[1]
    ax.fill_between(x, cb["band_q025"], cb["band_q975"], color="#1B7A4B", alpha=0.18, label="IV-DR 2.5–97.5% range")
    ax.plot(x, cb["psi0"], color="black", lw=1.25, ls="--", label=r"True $\psi_0(x)$")
    ax.plot(x, cb["mean_isdm"], color="#D95F02", lw=1.05, ls=(0, (3, 1, 1, 1)), label=r"ISDM $\widehat\psi(x)$")
    ax.plot(x, cb["mean_ao"], color="#8C6D46", lw=1.1, ls=":", label=r"AO $\widehat\psi(x)$")
    ax.plot(x, cb["mean_sodr"], color="#7B5E9B", lw=1.1, ls="-.", label=r"SO-DR $\widehat\psi(x)$")
    ax.plot(x, cb["mean_ivdr"], color="#1B7A4B", lw=1.45, label=r"IV-DR $\widehat\psi(x)$")
    ax.set_title(r"Case B (misspecified inclusion $\rho(x)$)", fontsize=8)
    ax.set_xlabel(r"habitat covariate $x$")
    ax.legend(loc="upper left", fontsize=6.5, handlelength=1.4)
    ax.text(-0.09, 1.03, "B", transform=ax.transAxes, fontsize=10, fontweight="bold")

    fig.savefig(out_dir / "fig2_coverage.pdf")
    plt.close(fig)


def load_latest_empirical(arm_dir: Path) -> dict:
    for fname in ("california_main.json", "dr_anchor_overlap_recomputed.json"):
        target = arm_dir / fname
        if target.exists():
            return json.loads(target.read_text(encoding="utf-8"))["results"]
    raise FileNotFoundError(f"No empirical results JSON found under {arm_dir}")


def fig3_california_transects(arm_dir: Path, out_dir: Path) -> None:
    dr = load_latest_empirical(arm_dir)
    unreported = {c for c, row in dr.items() if row.get("band_status_full") == "unreported"}
    focal = ["amerob", "moudov", "sonspa", "nrwswa"]
    _require_keys(dr, focal, "california_main[results]")

    fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.4), sharex=True, sharey=True)
    for panel_let, (ax, code) in zip(("A", "B", "C", "D"), zip(axes.ravel(), focal)):
        rec = dr[code]
        tr = rec["curve_metrics"]["transect"]
        _require_keys(
            tr,
            [
                "x_elev", "lo_unif", "hi_unif", "lo_pw", "hi_pw",
                "psi_sop", "psi_isdm", "psi_ao", "psi_pt", "psi_ivdr",
            ],
            f"transect[{code}]",
        )
        x = np.array(tr["x_elev"])
        miv_curve = tr.get("m_iv_pt", tr.get("m_iv_raw"))
        if miv_curve is None:
            raise ValueError(f"transect[{code}] is missing m_iv_pt / m_iv_raw")
        if code not in unreported and tr["lo_unif"] is not None:
            ax.fill_between(x, tr["lo_unif"], tr["hi_unif"], color="#1B7A4B", alpha=0.13, label="IV-DR 95% simultaneous band")
            ax.fill_between(x, tr["lo_pw"], tr["hi_pw"], color="#1B7A4B", alpha=0.26, label="IV-DR 95% pointwise CI")
        ax.plot(x, tr["psi_sop"], color="#7B5E9B", lw=0.9, ls=":", label="SO-P (12-feature)")
        ax.plot(x, tr["psi_isdm"], color="#D95F02", lw=0.95, ls=(0, (3, 1, 1, 1)), label="ISDM")
        ax.plot(x, miv_curve, color="#B4462A", lw=0.95, ls="-.", label=r"Working $\widehat\psi_{\mathrm{IV}}(x)$")
        ax.plot(x, tr["psi_ao"], color="#8C6D46", lw=1.05, ls=(0, (3.5, 1.5)), label=r"AO ($K=4$)")
        ax.plot(x, tr["psi_pt"], color="black", lw=1.15, ls=(0, (5, 2)), label=r"Static repeat-visit ref. $\widehat\psi_{\mathrm{pt}}(x)$")
        ax.plot(x, tr["psi_ivdr"], color="#1B7A4B", lw=1.45, label="IV-DR")
        ax.set_title(rec["common"] + (" (band unreported)" if code in unreported else ""), fontsize=8)
        ax.text(-0.16 if panel_let in ("A", "C") else -0.10, 1.04, panel_let, transform=ax.transAxes, fontsize=10, fontweight="bold")
        ax.set_ylim(0.0, 1.0)
        ax.grid(lw=0.25, color="0.9")

    axes[1, 0].set_xlabel(r"standardised elevation $x_{\mathrm{elev}}$")
    axes[1, 1].set_xlabel(r"standardised elevation $x_{\mathrm{elev}}$")
    axes[0, 0].set_ylabel(r"occupancy $\widehat\psi(x)$ ($1.01\,\mathrm{km}^2$)", labelpad=4)
    axes[1, 0].set_ylabel(r"occupancy $\widehat\psi(x)$ ($1.01\,\mathrm{km}^2$)", labelpad=4)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.045),
               fontsize=6.2, handlelength=1.4, columnspacing=0.85, handletextpad=0.3)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "fig3_species.pdf")
    plt.close(fig)


def fig4_cell_curve_validation(arm_dir: Path, out_dir: Path) -> None:
    dr = load_latest_empirical(arm_dir)
    unreported = {c for c, row in dr.items() if row.get("band_status_full") == "unreported"}
    val_codes = ["amerob", "moudov", "sonspa", "normoc", "blkpho", "amecro", "nrwswa", "brespa"]
    _require_keys(dr, val_codes, "california_main[results]")

    short_names = {
        "amerob": "Amer. Robin", "moudov": "Mourning Dove", "sonspa": "Song Sparrow",
        "normoc": "N. Mockingbird", "blkpho": "Black Phoebe", "amecro": "Amer. Crow",
        "nrwswa": "N. Rough-w. Swallow", "brespa": "Brewer's Sparrow",
    }
    order = sorted(val_codes, key=lambda c: dr[c]["curve_metrics"]["logloss_ao"])
    ys = np.arange(len(order))
    n_vis = int(dr[order[0]]["curve_metrics"].get("n_holdout_replicate_visits", 1074))

    fig, axes = plt.subplots(1, 2, figsize=(6.55, 2.95), sharey=True)

    # Panel A: Held-out replicate Bernoulli log-loss (1,074 replicate visits across 178 route cells)
    ax = axes[0]
    for c in order:
        _require_keys(
            dr[c]["curve_metrics"],
            [
                "logloss_working_m_iv", "logloss_isdm", "logloss_ao",
                "logloss_ao_12_ridgecv", "logloss_ivdr",
                "mean_unif_band_width_isdm", "mean_unif_band_width_ao",
                "mean_unif_band_width_ao_12_ridgecv", "mean_unif_band_width_ivdr",
            ],
            f"curve_metrics[{c}]",
        )
    for i in ys:
        ax.axhline(i, color="0.92", lw=0.4, zorder=0)
    ax.plot([dr[c]["curve_metrics"]["logloss_working_m_iv"] for c in order], ys - 0.24, "v", ms=3.5, color="#B4462A", label=r"Working $\widehat\psi_{\mathrm{IV}}$")
    ax.plot([dr[c]["curve_metrics"]["logloss_isdm"] for c in order], ys - 0.12, ">", ms=3.5, color="#D95F02", label="ISDM")
    ax.plot([dr[c]["curve_metrics"]["logloss_ao"] for c in order], ys, "P", ms=3.8, color="#8C6D46", label=r"AO ($K=4$)")
    ax.plot([dr[c]["curve_metrics"]["logloss_ao_12_ridgecv"] for c in order], ys + 0.12, "o", ms=3.4, color="#2B5B84", label=r"$\mathrm{AO}_{12}$-RidgeCV")
    ax.plot([dr[c]["curve_metrics"]["logloss_ivdr"] for c in order], ys + 0.24, "s", ms=3.8, color="#1B7A4B", label="IV-DR")
    ax.set_yticks(ys)
    ax.set_yticklabels([short_names[c] + ("*" if c in unreported else "") for c in order], fontsize=6.8)
    ax.set_xlabel(rf"held-out replicate Bernoulli log-loss (${n_vis:,}$ visits)".replace(",", "{,}"))
    ax.legend(loc="lower right", fontsize=5.9, handletextpad=0.28, labelspacing=0.28)
    ax.text(-0.24, 1.02, "A", transform=ax.transAxes, fontsize=10, fontweight="bold")

    # Panel B: Full-decade 95% simultaneous confidence band width across 194 route cells
    ax = axes[1]
    for i in ys:
        ax.axhline(i, color="0.92", lw=0.4, zorder=0)
    ax.plot([dr[c]["curve_metrics"]["mean_unif_band_width_isdm"] for c in order], ys - 0.18, ">", ms=3.5, color="#D95F02", label="ISDM")
    ax.plot([dr[c]["curve_metrics"]["mean_unif_band_width_ao"] for c in order], ys - 0.06, "P", ms=3.8, color="#8C6D46", label=r"AO ($K=4$)")
    ax.plot([dr[c]["curve_metrics"]["mean_unif_band_width_ao_12_ridgecv"] for c in order], ys + 0.06, "o", ms=3.4, color="#2B5B84", label=r"$\mathrm{AO}_{12}$-RidgeCV")
    ax.plot([dr[c]["curve_metrics"]["mean_unif_band_width_ivdr"] for c in order], ys + 0.18, "s", ms=3.8, color="#1B7A4B", label="IV-DR")
    ax.set_xlim(left=0.0)
    ax.set_xlabel(r"mean $95\%$ simultaneous band width ($194$ cells)")
    ax.legend(loc="lower right", fontsize=5.9, handletextpad=0.28, labelspacing=0.28)
    ax.text(-0.08, 1.02, "B", transform=ax.transAxes, fontsize=10, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_anchor.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--empirical-only", action="store_true")
    args = parser.parse_args()

    droot = args.data_root or default_data_root()
    exp_dir = droot / "experiment/i1_i2"
    arm_dir = exp_dir / "ebird_arm"
    out_dir = args.out_dir or default_fig_out(droot)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.empirical_only and (exp_dir / "iv_dr_factorial_func_mc.json").exists():
        fig1_rimse(exp_dir, out_dir)
    if not args.empirical_only and (exp_dir / "iv_dr_fusion_func_mc.json").exists():
        fig2_curve_recovery(exp_dir, out_dir)
    fig3_california_transects(arm_dir, out_dir)
    fig4_cell_curve_validation(arm_dir, out_dir)
    for p in sorted(out_dir.glob("fig*.pdf")):
        print("FIG", p.name, p.stat().st_size, flush=True)


if __name__ == "__main__":
    main()