#!/usr/bin/env python3
"""El Nino 2015-16 exposure under footprints that follow the opened sources.

The workbook footprint (25 countries; US, Brazil, India and Australia by state) is not
edited. Each variant is built in memory from that sheet or from
ancillary/enso2015_footprint_evidence_v1.csv. Values are SPAM 2020 harvested area and
production inside the listed places, counted in full (implicit loss fraction 1).
They are exposure, not observed losses.

    python scripts/audit/enso_footprint_sensitivity.py --spam-root /path/to/spam --out results/enso2015_footprint_sensitivity.csv

Provenance: Nov-Dec 2026 audit (PR 22); documented in docs/ENSO2015_FOOTPRINT_CHECK.md. Its output
results/enso2015_footprint_sensitivity.csv gives Figure 1 the catalogue-footprint marker for El Nino.
Moved to scripts/audit/ in the 2026-12-15 cleanup.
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
EVENT = "ENSO2015_2016"

# All-grain thresholds in kcal, from the same Config as the figures (USDA PSD 2019-2021; read here rather
# than typed in, since the Dec 2026 kcal-factor change moved them)
sys.path.insert(0, str(ROOT))
from agrichter.core.config import Config as _Config  # noqa: E402
_TH = _Config(crop_type="allgrain", root_dir=ROOT, use_dynamic_thresholds=True).thresholds
THREE_MONTH_KCAL = _TH["3 Months"]
TOTAL_STOCKS_KCAL = _TH["Total Stocks"]

GDAM = {"South Africa": 209, "Swaziland": 219, "Zimbabwe": 253, "Malawi": 135,
        "Guatemala": 94, "Honduras": 101, "El Salvador": 70, "Nicaragua": 161, "Haiti": 99,
        "Ethiopia": 74, "Viet Nam": 247, "Indonesia": 106, "Thailand": 226, "Philippines": 177}

# FEWS NET Dec 2015: eastern and central Ethiopia; western Ethiopia had average production
ETHIOPIA_EAST_CENTRAL = ["Tigray", "Afar", "Amhara", "Oromia", "Somali", "Dire Dawa", "Hareri"]

SOUTHERN_AFRICA = ["South Africa", "Swaziland", "Zimbabwe", "Malawi"]
CENTRAL_AMERICA = ["Guatemala", "Honduras", "El Salvador", "Nicaragua", "Haiti"]

# name -> (countries kept whole, {country: subdivisions}, what it tests)
VARIANTS = {
    "workbook": (None, None, "The workbook footprint, as plotted."),
    "minus_us": ("drop", ["United States"],
                 "Workbook without the 11 US states; the 2016 US maize crop was a record (NASS, 12 Jan 2017)."),
    "traced_enso": (SOUTHERN_AFRICA + CENTRAL_AMERICA + ["Viet Nam", "Indonesia"],
                    {"Ethiopia": ETHIOPIA_EAST_CENTRAL},
                    "Places where an opened source ties a 2015 or 2016 cereal shortfall to El Nino."),
    "traced_enso_core": (SOUTHERN_AFRICA + CENTRAL_AMERICA, {"Ethiopia": ETHIOPIA_EAST_CENTRAL},
                         "traced_enso without Viet Nam and Indonesia, whose El Nino loss was about 2 percent."),
    "traced_any_cause": (SOUTHERN_AFRICA + CENTRAL_AMERICA + ["Viet Nam", "Indonesia", "Thailand", "Philippines"],
                         {"Ethiopia": ETHIOPIA_EAST_CENTRAL},
                         "traced_enso plus Thailand and the Philippines (2015 drought decline, El Nino not named)."),
}


def build_sheets(variant, country_df, state_df):
    """Return the (country, state) workbook sheets for one El Nino footprint variant."""
    keep, subs, _ = VARIANTS[variant]
    if keep is None:
        return country_df, state_df
    if keep == "drop":
        codes = [240 if n == "United States" else GDAM[n] for n in subs]
        c = country_df[~country_df.iloc[:, 1].isin(codes)].reset_index(drop=True)
        s = state_df[~state_df.iloc[:, 1].isin(codes)].reset_index(drop=True)
        return c, s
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
    """Compute every El Nino 2015-16 footprint variant on SPAM 2020 and write the table."""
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
