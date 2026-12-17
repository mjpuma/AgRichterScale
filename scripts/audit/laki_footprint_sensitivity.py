#!/usr/bin/env python3
"""Laki 1783 exposure under footprints that follow the opened sources.

The workbook footprint (26 countries plus 9 Indian states) is not edited. Each
variant below is built in memory from that sheet and from
ancillary/laki_footprint_evidence_v1.csv. Values are SPAM 2020 harvested area and
production inside the listed places, counted in full (implicit loss fraction 1).
They are exposure, not observed losses.

    # needs SPAM 2020 (same layout as scripts/audit/compare_event_points.py)
    python scripts/audit/laki_footprint_sensitivity.py --spam-root /path/to/spam --out results/laki_footprint_sensitivity.csv

    # no SPAM: only the variants that drop whole countries, from the July-merge points
    python scripts/audit/laki_footprint_sensitivity.py --repo-only --out results/laki_footprint_sensitivity_repo_only.csv

Provenance: Nov-Dec 2026 audit (PR 21); documented in docs/LAKI_FOOTPRINT_CHECK.md. Its output
results/laki_footprint_sensitivity.csv gives Figure 1 the catalogue-footprint marker for Laki. Moved to
scripts/audit/ in the 2026-12-15 cleanup.
"""
import os
SPAM_RELEASE = os.environ.get('AGRICHTER_SPAM_RELEASE', 'V2r2')  # as agrichter.core.energy
import argparse
import csv
import logging
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CROPS = ["allgrain", "wheat", "maize", "rice"]

# All-grain thresholds in kcal, from the same Config as the figures (USDA PSD 2019-2021; read here rather
# than typed in, since the Dec 2026 kcal-factor change moved them)
sys.path.insert(0, str(ROOT))
from agrichter.core.config import Config as _Config  # noqa: E402
_TH = _Config(crop_type="allgrain", root_dir=ROOT, use_dynamic_thresholds=True).thresholds
THREE_MONTH_KCAL = _TH["3 Months"]
TOTAL_STOCKS_KCAL = _TH["Total Stocks"]

GDAM = {"China": 48, "Russian Federation": 186, "Egypt": 69, "Iceland": 104,
        "India": 105, "Japan": 114, "Denmark": 63, "Sweden": 220}

CHALISA_STATES = ["Jammu and Kashmir", "Himachal Pradesh", "Punjab", "Uttarakhand",
                  "Haryana", "Delhi", "Uttar Pradesh", "Rajasthan"]
NORTH_CHINA_PLAIN = ["Hebei", "Shandong", "Henan", "Beijing", "Tianjin"]
TOHOKU = ["Aomori", "Iwate", "Akita", "Miyagi", "Yamagata", "Fukushima"]

# name -> (countries kept whole, {country: subdivisions}, what it tests)
VARIANTS = {
    "workbook": (None, None, "The 26-country workbook footprint, as plotted."),
    "minus_china": ("drop", ["China"], "Workbook without China; no opened source ties whole-China grain to 1783-84."),
    "minus_china_russia": ("drop", ["China", "Russian Federation"], "Workbook without China and Russia; no source found for Russia."),
    "traced_any_cause": (
        ["Iceland", "Egypt", "Denmark", "Sweden"],
        {"India": CHALISA_STATES, "China": NORTH_CHINA_PLAIN, "Japan": TOHOKU},
        "Places where an opened source documents a 1783-84 crop or food shortfall, whatever the cause."),
    "traced_laki": (
        ["Iceland", "Egypt"],
        {"India": CHALISA_STATES, "China": NORTH_CHINA_PLAIN},
        "Places where a source attributes the shortfall to Laki, by documents or a model."),
    "iceland_only": (["Iceland"], {}, "The one Laki crisis no source disputes."),
}


def build_sheets(variant, country_df, state_df):
    """Return the (country, state) workbook sheets for one Laki footprint variant."""
    import pandas as pd
    keep, subs, _ = VARIANTS[variant]
    if keep is None:
        return country_df, state_df
    if keep == "drop":
        names = subs
        keep_rows = ~country_df.iloc[:, 0].astype(str).str.strip().isin(names)
        return country_df[keep_rows].reset_index(drop=True), state_df
    rows = [[n, GDAM[n], 0] for n in keep] + [[n, GDAM[n], 1] for n in subs]
    cdf = pd.DataFrame(rows, columns=list(country_df.columns))
    srows = [[f"{n}.{s}", GDAM[n], s] for n, ss in subs.items() for s in ss]
    sdf = pd.DataFrame(srows, columns=list(state_df.columns))
    return cdf, sdf


def ratios(kcal):
    """Return production as multiples of the 3-month buffer and of total stocks (all grains)."""
    return kcal / THREE_MONTH_KCAL, kcal / TOTAL_STOCKS_KCAL


def repo_only(out):
    """Rebuild the variants from the committed event-point table alone, without SPAM."""
    points = {}
    with open(ROOT / "results/redraw_2026-11/event_points_july_merge.csv", newline="") as h:
        for r in csv.DictReader(h):
            points[(r["crop"], r["event_name"])] = r
    single = {"China": "ChineseFamine1960", "Russian Federation": "SovietFamine1921"}
    rows = []
    for crop in CROPS:
        base = points[(crop, "Laki1783")]
        for variant in ("workbook", "minus_china", "minus_china_russia"):
            area = float(base["harvest_area_2020_ha"])
            kcal = float(base["production_2020_kcal"])
            dropped = VARIANTS[variant][1] or []
            for name in dropped:
                p = points[(crop, single[name])]
                area -= float(p["harvest_area_2020_ha"])
                kcal -= float(p["production_2020_kcal"])
            rows.append(row(crop, variant, area, kcal, "event_points_july_merge.csv minus single-country events"))
    write(out, rows)


def row(crop, variant, area_ha, kcal, basis, cells=""):
    """Return one output row: 2020 area, production and magnitude, and (all grains) the buffer ratios."""
    m = math.log10(area_ha / 100) if area_ha > 0 else float("nan")
    r3, rt = ratios(kcal) if crop == "allgrain" else ("", "")
    return {"crop": crop, "variant": variant, "harvest_area_2020_ha": round(area_ha, 1),
            "production_2020_kcal": f"{kcal:.6e}", "magnitude": round(m, 4),
            "x_3month_buffer": "" if r3 == "" else round(r3, 3),
            "x_total_stocks": "" if rt == "" else round(rt, 3),
            "grid_cells": cells, "basis": basis, "what_it_tests": VARIANTS[variant][2]}


def write(out, rows):
    """Write rows to a CSV file, creating its folder."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")


def with_spam(spam_root, out):
    """Compute every Laki footprint variant on SPAM 2020 and write the table."""
    sys.path.insert(0, str(ROOT))
    import pandas as pd
    from agrichter.core.config import Config
    from agrichter.data.grid_manager import GridDataManager
    from agrichter.data.spatial_mapper import SpatialMapper
    from agrichter.data.events import EventsProcessor
    from agrichter.analysis.event_calculator import EventCalculator

    cdf = pd.read_excel(ROOT / "ancillary/DisruptionCountry.xls", sheet_name="Laki1783", engine="xlrd")
    sdf = pd.read_excel(ROOT / "ancillary/DisruptionStateProvince.xls", sheet_name="Laki1783", engine="xlrd")
    rows = []
    for crop in CROPS:
        config = Config(crop_type=crop, root_dir=ROOT, use_dynamic_thresholds=True)
        for key, folder in (("production", "production"), ("harvest_area", "harvested_area"), ("yield", "yield")):
            name = config.data_files[key].name
            config.data_files[key] = Path(spam_root) / f"spam2020{SPAM_RELEASE}_global_{folder}" / f"spam2020{SPAM_RELEASE}_global_{folder}" / name
        grid = GridDataManager(config)
        grid.load_spam_data()
        mapper = SpatialMapper(config, grid)
        mapper.load_country_codes_mapping()
        calc = EventCalculator(config, grid, mapper)
        for variant in VARIANTS:
            c, s = build_sheets(variant, cdf, sdf)
            ev = EventsProcessor(config, use_footprint_overrides=False).process_event_sheets({"country": {"Laki1783": c}, "state": {"Laki1783": s}})["Laki1783"]
            res = calc.calculate_single_event("Laki1783", ev)
            fails = ";".join(f"{int(f['country_code'])}:{f['reason']}" for f in calc.mapping_failures)
            rows.append(row(crop, variant, res["harvest_area_loss_ha"], res["production_loss_kcal"],
                            f"SPAM 2020 {SPAM_RELEASE}" + (f"; mapping failures {fails}" if fails else ""),
                            res.get("grid_cells_count", "")))
    write(out, rows)


def main():
    """Parse the arguments and run the SPAM or the repository-only calculation."""
    p = argparse.ArgumentParser()
    p.add_argument("--spam-root")
    p.add_argument("--repo-only", action="store_true")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    logging.basicConfig(level=logging.WARNING)
    if a.repo_only:
        repo_only(a.out)
    elif a.spam_root:
        with_spam(a.spam_root, a.out)
    else:
        p.error("give --spam-root or --repo-only")


if __name__ == "__main__":
    main()
