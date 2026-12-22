#!/usr/bin/env python3
"""Great Drought 1876-78 exposure under footprints that follow the opened sources.

The workbook footprint (25 whole countries) is not edited. Each variant is built in memory from the places in
ancillary/great_drought_1876_footprint_evidence_v1.csv. Values are SPAM 2020 harvested area and production inside
the listed places, counted in full (implicit loss fraction 1). They are exposure, not observed losses.

    python scripts/audit/great_drought_footprint_sensitivity.py --spam-root /path/to/spam --out results/great_drought_footprint_sensitivity.csv
"""
import os
SPAM_RELEASE = os.environ.get('AGRICHTER_SPAM_RELEASE', 'V2r2')  # as agrichter.core.energy
import argparse
import logging
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CROPS = ["allgrain", "wheat", "maize", "rice"]
EVENT = "Drought18761878"

# All-grain thresholds in kcal, from the same Config as the figures (USDA PSD 2019-2021; read here rather
# than typed in, since the Dec 2026 kcal-factor change moved them)
sys.path.insert(0, str(ROOT))
from agrichter.core.config import Config as _Config  # noqa: E402
_TH = _Config(crop_type="allgrain", root_dir=ROOT, use_dynamic_thresholds=True).thresholds
THREE_MONTH_KCAL = _TH["3 Months"]
TOTAL_STOCKS_KCAL = _TH["Total Stocks"]

GDAM = {"Algeria": 4, "Angola": 7, "Australia": 14, "Brazil": 32, "Cambodia": 39, "China": 48,
        "Democratic People's Republic of Korea": 166, "Egypt": 69, "India": 105, "Indonesia": 106,
        "Lao People's Democratic Republic": 123, "Malaysia": 136, "Morocco": 152, "Myanmar": 154,
        "Philippines": 177, "Republic of Korea": 211, "South Africa": 209, "Thailand": 226, "Viet Nam": 247}

NORTH_CHINA = ["Shanxi", "Shaanxi", "Henan", "Hebei", "Shandong", "Beijing", "Tianjin"]
NORTHWEST = ["Gansu", "Ningxia Autonomous Region"]
YANGTZE = ["Jiangsu", "Anhui", "Hubei", "Sichuan", "Chongqing Municipality", "Shanghai"]
# Madras, Bombay, Mysore, Hyderabad, Punjab, Central and North-Western Provinces, as modern states
INDIA_FAMINE = ["Tamil Nadu", "Puducherry", "Andhra Pradesh", "Telangana", "Karnataka", "Maharashtra", "Madhya Pradesh",
                "Chhattisgarh", "Uttar Pradesh", "Uttarakhand", "Punjab", "Haryana", "Himachal Pradesh", "Jammu & Kashmir"]
NORDESTE = ["Maranhao", "Piaui", "Ceara", "Rio Grande Do Norte", "Paraiba", "Pernambuco", "Alagoas", "Sergipe", "Bahia"]
JAVA_KALIMANTAN = ["Banten", "Jakarta", "West Java", "Central Java", "Yogyakarta", "East Java", "West Kalimantan",
                   "Central Kalimantan", "South Kalimantan", "East Kalimantan", "North Kalimantan"]
OTHER_SUBS = {"Australia": ["New South Wales", "Victoria", "Queensland"], "South Africa": ["Eastern Cape", "KwaZulu-Natal"]}
WHOLE = ["Algeria", "Angola", "Morocco", "Philippines", "Democratic People's Republic of Korea", "Republic of Korea"]
SOUTHEAST_ASIA = ["Viet Nam", "Thailand", "Myanmar", "Cambodia", "Lao People's Democratic Republic", "Malaysia"]

# name -> (countries kept whole, {country: subdivisions}, what it tests)
VARIANTS = {
    "workbook": (None, None, "The workbook footprint: 25 whole countries."),
    "traced_drought": (WHOLE, {"China": NORTH_CHINA, "India": INDIA_FAMINE, "Brazil": NORDESTE,
                               "Indonesia": JAVA_KALIMANTAN, **OTHER_SUBS},
                       "Places where an opened source names drought, crop failure or famine in 1876-79, as plotted."),
    "broad": (WHOLE + ["India", "Indonesia", "Egypt"] + SOUTHEAST_ASIA,
              {"China": NORTH_CHINA + NORTHWEST, "Brazil": NORDESTE, **OTHER_SUBS},
              "traced_drought plus all India and Indonesia, Gansu, Ningxia, Egypt and mainland Southeast Asia."),
    "broadest": (WHOLE + ["India", "Indonesia", "Egypt"] + SOUTHEAST_ASIA,
                 {"China": NORTH_CHINA + NORTHWEST + YANGTZE, "Brazil": NORDESTE, **OTHER_SUBS},
                 "broad plus the Yangtze provinces and Sichuan, which no opened source names."),
}


def build_sheets(variant, country_df, state_df):
    """Return the (country, state) workbook sheets for one Great Drought footprint variant."""
    keep, subs, _ = VARIANTS[variant]
    if keep is None:
        return country_df, state_df
    rows = [[n, GDAM[n], 0] for n in keep] + [[n, GDAM[n], 1] for n in subs]
    cdf = pd.DataFrame(rows, columns=list(country_df.columns))
    srows = [[f"{n}.{s}", GDAM[n], s] for n, ss in subs.items() for s in ss]
    sdf = pd.DataFrame(srows, columns=list(state_df.columns))
    return cdf, sdf


def row(crop, variant, area_ha, kcal, basis, cells=""):
    """Return one output row: 2020 area, production and magnitude, and (all grains) the ratio to the 3-month buffer."""
    m = math.log10(area_ha / 100) if area_ha > 0 else float("nan")
    allg = crop == "allgrain"
    return {"crop": crop, "variant": variant, "harvest_area_2020_ha": round(area_ha, 1),
            "production_2020_kcal": f"{kcal:.6e}", "magnitude": round(m, 4),
            "x_3month_buffer": round(kcal / THREE_MONTH_KCAL, 3) if allg else "",
            "x_total_stocks": round(kcal / TOTAL_STOCKS_KCAL, 3) if allg else "",
            "grid_cells": cells, "basis": basis, "what_it_tests": VARIANTS[variant][2]}


def main():
    """Compute every Great Drought footprint variant on SPAM 2020 and write the table."""
    p = argparse.ArgumentParser()
    p.add_argument("--spam-root", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    logging.basicConfig(level=logging.WARNING)
    sys.path.insert(0, str(ROOT))
    from agrichter.core.config import Config
    from agrichter.data.grid_manager import GridDataManager
    from agrichter.data.spatial_mapper import SpatialMapper
    from agrichter.data.events import EventsProcessor
    from agrichter.analysis.event_calculator import EventCalculator

    cdf = pd.read_excel(ROOT / "ancillary/DisruptionCountry.xls", sheet_name=EVENT, engine="xlrd")
    sdf = pd.read_excel(ROOT / "ancillary/DisruptionStateProvince.xls", sheet_name=EVENT, engine="xlrd")
    rows = []
    for crop in CROPS:
        config = Config(crop_type=crop, root_dir=ROOT, use_dynamic_thresholds=True)
        for key, folder in (("production", "production"), ("harvest_area", "harvested_area"), ("yield", "yield")):
            name = config.data_files[key].name
            config.data_files[key] = Path(a.spam_root) / f"spam2020{SPAM_RELEASE}_global_{folder}" / f"spam2020{SPAM_RELEASE}_global_{folder}" / name
        grid = GridDataManager(config)
        grid.load_spam_data()
        mapper = SpatialMapper(config, grid)
        mapper.load_country_codes_mapping()
        calc = EventCalculator(config, grid, mapper)
        for variant in VARIANTS:
            c, s = build_sheets(variant, cdf, sdf)
            ev = EventsProcessor(config, use_footprint_overrides=False).process_event_sheets(
                {"country": {EVENT: c}, "state": {EVENT: s}})[EVENT]
            res = calc.calculate_single_event(EVENT, ev)
            fails = ";".join(f"{int(f['country_code'])}:{f['reason']}" for f in calc.mapping_failures)
            rows.append(row(crop, variant, res["harvest_area_loss_ha"], res["production_loss_kcal"],
                            f"SPAM 2020 {SPAM_RELEASE}" + (f"; mapping failures {fails}" if fails else ""),
                            res.get("grid_cells_count", "")))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
