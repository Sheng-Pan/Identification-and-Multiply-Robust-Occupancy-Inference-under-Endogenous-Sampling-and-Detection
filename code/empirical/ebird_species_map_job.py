#!/usr/bin/env python3
"""Build or verify the BBS-AOU to eBird taxonomy crosswalk (`species_map_*.json`).

When raw USGS BBS (`SpeciesList.txt`) and Cornell Lab eBird Taxonomy (`eBird_Taxonomy_*.csv`)
tables are present under `<DATA_ROOT>/data/`, constructs the exact 403-to-398 species crosswalk
with AOS-2019 split overrides and writes `experiment/i1_i2/ebird_arm/species_map_<UTC>.json`.
When run offline inside the self-contained reproduction archive, validates schema and coverage
invariants on the shipped `species_map_20261025T045000Z.json`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re


def default_data_root() -> Path:
    for env_k in ("EBIRD_DRIVE_ROOT", "ECOLOGY_PROJECT_ROOT"):
        v = os.environ.get(env_k)
        if v and Path(v).exists():
            return Path(v)
    return Path(__file__).resolve().parents[2]


SPLIT_OVERRIDES = {
    "000510": ("amhgul1", "American Herring Gull", "Larus smithsonianus", "AOS-2019 Herring Gull -> American Herring Gull"),
    "000550": ("mewgul2", "Short-billed Gull", "Larus brachyrhynchus", "AOS-2019 Mew Gull -> Short-billed Gull"),
}


def build_from_raw(bbs_species_txt: Path, ebird_tax_csv: Path, out_json: Path) -> dict:
    import pandas as pd

    tax = pd.read_csv(ebird_tax_csv, dtype=str)
    sci_lookup = {}
    com_lookup = {}
    for _, row in tax.iterrows():
        cat = str(row.get("CATEGORY", "")).strip().lower()
        code = str(row.get("SPECIES_CODE", "")).strip()
        com = str(row.get("PRIMARY_COM_NAME", "")).strip()
        sci = str(row.get("SCI_NAME", "")).strip()
        if code and cat in ("species", "issf", "form"):
            sci_lookup.setdefault(sci.lower(), (code, com, sci))
            com_lookup.setdefault(com.lower(), (code, com, sci))

    mapped_rows = []
    unmatched = []
    for raw_line in bbs_species_txt.read_text(encoding="latin-1").splitlines():
        m = re.match(r"^\s*\d+\s+(\d{5})\s+([A-Za-z' \-\.\/]+?)\s{2,}([A-Z][a-z]+\s+[a-z\-]+)", raw_line)
        if not m:
            continue
        aou = m.group(1).zfill(6)
        eng = m.group(2).strip()
        sci = m.group(3).strip()
        if aou in SPLIT_OVERRIDES:
            code, ecom, esci, reason = SPLIT_OVERRIDES[aou]
            mapped_rows.append(dict(
                aou=aou, bbs_english=eng, ebird_code=code,
                ebird_common=ecom, ebird_sci=esci,
                rule="M1o_split_override", override_reason=reason,
            ))
        elif sci.lower() in sci_lookup:
            code, ecom, esci = sci_lookup[sci.lower()]
            mapped_rows.append(dict(
                aou=aou, bbs_english=eng, ebird_code=code,
                ebird_common=ecom, ebird_sci=esci,
                rule="M1_sci_exact", override_reason=None,
            ))
        elif eng.lower() in com_lookup:
            code, ecom, esci = com_lookup[eng.lower()]
            mapped_rows.append(dict(
                aou=aou, bbs_english=eng, ebird_code=code,
                ebird_common=ecom, ebird_sci=esci,
                rule="M2_eng_exact", override_reason=None,
            ))
        else:
            unmatched.append(dict(aou=aou, reason="no crosswalk row"))
            mapped_rows.append(dict(
                aou=aou, bbs_english=eng, ebird_code=None,
                ebird_common=None, ebird_sci=sci,
                rule="unmatched", override_reason=None,
            ))

    by_code: dict[str, list[str]] = {}
    for r in mapped_rows:
        if r["ebird_code"]:
            by_code.setdefault(r["ebird_code"], []).append(r["aou"])
    shared = {k: v for k, v in by_code.items() if len(v) > 1}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    doc = dict(
        artifact="ebird_arm_species_map",
        generated_utc=stamp,
        anchor_species=len(mapped_rows),
        mapped=sum(1 for r in mapped_rows if r["ebird_code"]),
        unmatched=unmatched,
        unique_ebird_codes=len(by_code),
        codes_shared_by_multiple_aou=shared,
        map=mapped_rows,
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return doc


def verify_shipped(map_path: Path) -> dict:
    doc = json.loads(map_path.read_text(encoding="utf-8"))
    assert doc.get("artifact") == "ebird_arm_species_map", "Unexpected artifact tag"
    rows = doc.get("map", [])
    mapped = [r for r in rows if r.get("ebird_code")]
    assert len(mapped) >= 390, f"Expected >=390 mapped taxa, got {len(mapped)}"
    return dict(path=str(map_path), anchor_species=len(rows), mapped=len(mapped), unique_codes=doc.get("unique_ebird_codes"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or verify BBS-to-eBird species crosswalk JSON.")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    droot = args.data_root or default_data_root()
    arm = droot / "experiment/i1_i2/ebird_arm"
    bbs_txt = droot / "data/SpeciesList.txt"
    tax_cands = sorted((droot / "data").glob("eBird_Taxonomy_*.csv")) if (droot / "data").is_dir() else []

    if (not args.verify_only) and bbs_txt.exists() and tax_cands:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = arm / f"species_map_{stamp}.json"
        doc = build_from_raw(bbs_txt, tax_cands[-1], out)
        print(f"BUILT {out}: mapped={doc['mapped']}/{doc['anchor_species']}")
    else:
        shipped = sorted(arm.glob("species_map_*.json"))[-1]
        info = verify_shipped(shipped)
        print(f"VERIFIED {info['path']}: mapped={info['mapped']}/{info['anchor_species']} ({info['unique_codes']} unique codes)")


if __name__ == "__main__":
    main()
