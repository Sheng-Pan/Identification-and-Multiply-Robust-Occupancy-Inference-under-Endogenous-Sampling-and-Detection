# Replication Package

**Identification and Multiply Robust Occupancy Inference under Endogenous Sampling and Detection**
Sheng Pan, Yunnan University. Manuscript prepared for the *Journal of the Royal Statistical Society: Series B*.

This replication package contains the LaTeX sources of the main article and online supplement, the four vector figures, and the Python scripts reproducing every simulation study, empirical analysis, table, and figure. In accordance with *JRSS Series B* submission policies, raw third-party datasets and precomputed outputs are omitted from `supp_code.zip`; all simulation scripts generate data directly from the stated data-generating processes, and the California empirical workflow rebuilds from the cited public data releases.

| Archive | Contents |
| --- | --- |
| `manuscript_source.zip` | `main.tex` (30 pages), `supplementary.tex` (50 pages, Appendices A--D), `oup-authoring-template.cls`, `build.sh`, `texmf_shims/*.sty`, `fig/fig1_bias.pdf`--`fig/fig4_anchor.pdf` (Figures 1--4), `MANIFEST.sha256`, and this `README.md` |
| `supp_code.zip` | Simulation, empirical, and figure-generation Python scripts (`code/`), `requirements.txt`, `MANIFEST.sha256`, and this `README.md` |

## 1. Software Requirements

Python 3.10 or later:

```bash
pip install -r requirements.txt
```

Core dependencies: `numpy`, `scipy`, `pandas`, `pyarrow`, and `matplotlib`.

## 2. Simulation Studies (Self-Contained)

Each script simulates its own datasets under shrinking probability bounds (Supplementary Eq. 13) and Step 3 of Algorithm 1, writing JSON output to `--out-file`:

| Script | Reproduces | Design |
| --- | --- | --- |
| `code/simulation/iv_dr_factorial_mc_job.py` | Table 1, Figure 1 | Study 1: 3 x 3 factorial in preferential selection (`gamma_S in {0, 1, 2}`) and effort shift (`gamma_E in {-0.8, 0, 0.8}`), 200 replications per cell, `n = 3,000`, `rho_0 = 0.20` |
| `code/simulation/iv_dr_factorial_centred_ao_job.py` | Table 1 (`AO (b=1/2)`), Figure 1 | Zero-offset `b = 1/2` control arm sharing datasets, folds, and first-stage fits with Study 1 |
| `code/simulation/iv_dr_det_misspec_mc_job.py` | Section 4.2, Table D.1 | Study 2: visit-by-visit detection misspecification, 800 replications at `n = 2,000` and `8,000` |
| `code/simulation/iv_dr_fusion_mc_job.py` | Table 2, Figure 2, Table D.2 | Study 3: five regimes (`All correct`, `Case A-mild`, `Case A-severe`, `Case B`, `Both wrong`), 500 replications at `n = 2,000` and `8,000` |
| `code/simulation/iv_dr_growing_sieve_mc_job.py` | Section 3.3, Table D.3 | Growing cubic B-spline sieve (`n in {750, 2600, 6500}`) and fixed-`K` projection target check (`n = 4,000`), 300 replications |
| `code/simulation/iv_dr_sparse_rho_weak_iv_mc_job.py` | Sections 4.1 & 4.3, Table D.4 | Sparse reference-survey propensities (`rho_0 in {0.025, 0.05, 0.20}`) and Study 3 Case B instrument-slope sensitivity, 200 replications |
| `code/simulation/verify_study1_iv_propagation.py` | Algebraic verification | Finite-difference verification of stacked two-step influence propagation |

## 3. California Roadside Breeding Bird Application (Section 5 & Appendix D.2)

Public input sources cited in the Data Availability Statement:
- Cornell Lab of Ornithology eBird Basic Dataset (`EBD_relSep-2026`, https://ebird.org/data/download)
- U.S. Geological Survey North American Breeding Bird Survey fifty-stop counts (versions 2019.0 and 2022.0, https://doi.org/10.5066/P9J6QUF6 and https://doi.org/10.5066/P97WAZE5) and CDFW BIOS California stop geometry (`ds2800`, https://data.cnra.ca.gov/dataset/positive-detection-breeding-bird-survey-routes-1966-2025-usgs-ds2800-extended-table)
- Copernicus DEM GLO-90 (`2021_1`, https://doi.org/10.5270/ESA-c5d3d65), ESA WorldCover 10 m 2021 (`v200`, https://doi.org/10.5281/zenodo.7254221), and Natural Earth 1:10m Roads (`v5.1.1`, https://www.naturalearthdata.com/downloads/10m-cultural-vectors/)

| Script | Purpose |
| --- | --- |
| `code/empirical/fetch_public_inputs.py` | Downloads public BBS, terrain, land-cover, and road vector inputs |
| `code/empirical/ebird_species_map_job.py` | Preselects the 18 candidate California breeding bird species |
| `code/empirical/ebird_panel_build_1019_job.py` | Builds the 2010--2019 5 x 5 km grid-cell checklist panel (`G = 7,349` cells) |
| `code/empirical/ebird_covariates_union_job.py` & `ebird_terrain_fix2_job.py` | Extracts standardised elevation, land-cover, road-distance, and terrain-slope covariates |
| `code/empirical/ebird_dr_multistop_job.py` | Primary within-morning interleaved sub-transect (`Stops {1,3}` vs `Stops {2,4}`) IV-DR, AO, `AO_12`-RidgeCV, PPI++, EDI, SO-P, ISDM, spISDM, and PS-spISDM estimation and cell-clustered multiplier inference (Table 3, Figures 3--4, Table D.5) |
| `code/empirical/run_multistop_ablations_and_checks.py` | Full sensitivity and ablation suite across species screens, fixed bounds, stop designs, sieve dimensions `K`, support conversions, first-stage IV protocols, stage-2 weights, and spatial block multipliers (Tables D.6--D.7) |
| `code/paper/make_figs_job.py` | Generates publication vector PDFs `fig1_bias.pdf`--`fig4_anchor.pdf` |

## 4. Building the Manuscript PDFs

Inside `manuscript_source/`:

```bash
./build.sh
```

This runs alternating `pdflatex` passes on `supplementary.tex` and `main.tex` to resolve `xr` cross-document references, producing `main.pdf` (30 pages) and `supplementary.pdf` (50 pages).
