#!/usr/bin/env python3
"""Manifest and verification helper for external public raw geospatial and biodiversity inputs.

Public data sources and exact versions used in Section 5:
  1. Cornell Lab of Ornithology eBird Basic Dataset & Sampling Event Data (California, Jan 2010-Dec 2019,
     release `ebd_US-CA_201001_201912_smp_relSep-2026`): request free research access at
     https://ebird.org/data/download and place the archive under `data/`.
  2. USGS North American Breeding Bird Survey Dataset 1966-2019 (version 2019.0, `50-StopData.zip` and
     `routes.zip`, Pardieck et al. 2020, DOI: 10.5066/P9J6QUF6): https://doi.org/10.5066/P9J6QUF6
  3. Copernicus DEM GLO-90 (90 m elevation tiles covering California, 2021_1 release):
     https://registry.opendata.aws/copernicus-dem/
  4. ESA WorldCover 10 m v100/v200 land-cover composites:
     https://esa-worldcover.org/en/data-access
  5. Natural Earth 1:10m Roads (`ne_10m_roads`, v5.1.1):
     https://www.naturalearthdata.com/downloads/10m-cultural-vectors/roads/
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

SHIPPED_DERIVED_FILES = [
    "experiment/i1_i2/ebird_arm/site_covariates_union_20261030T032902Z_elevfix2.parquet",
    "experiment/i1_i2/ebird_arm/bbs_anchor/bbs_anchor_occasions_stop1_20261028T162520Z.parquet",
    "experiment/i1_i2/ebird_arm/bbs_anchor/bbs_anchor_stop1_20261028T162520Z.parquet",
    "experiment/i1_i2/ebird_arm/ebird_visited_cells_7297.json",
    "experiment/i1_i2/ebird_arm/panel1019_b2_fixture/checklists_filtered.parquet",
    "experiment/i1_i2/ebird_arm/synthetic_california_anchor_demo.npz",
]


def verify_shipped_derived_inputs(root: Path | None = None) -> dict:
    base = root or Path(__file__).resolve().parents[2]
    out = {}
    for rel in SHIPPED_DERIVED_FILES:
        p = base / rel
        out[rel] = {
            "exists": p.exists(),
            "bytes": p.stat().st_size if p.exists() else 0,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None,
        }
    return out


if __name__ == "__main__":
    print(json.dumps(verify_shipped_derived_inputs(), indent=2))
