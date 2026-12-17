#!/usr/bin/env python3
"""Recompute every event footprint from the raw SPAM CSVs without the agrichter package.

This is the geographic validation added after the Dec 2026 PNAS review found that 'Kansas' matched
'Arkansas' in the rice subset. That wrong Dust Bowl rice point passed every envelope invariant, so the
envelope checks in Table S2 cannot catch a wrong footprint. This script rebuilds each event's harvested
area and kcal directly from the SPAM CSVs, the footprint tables in ancillary/ and the FAO Annex I
factors, using whole-name country and subdivision matching only, and compares them with
results/historical_events_computed.csv.

    python3 scripts/audit/independent_event_check.py            # exits non-zero on any mismatch

Needs AGRICHTER_SPAM_ROOT (or SPAM in the repository root) and results/historical_events_computed.csv
from scripts/manuscript/step0_event_points.py. Writes results/independent_event_check.csv.
The four PotatoFamine grain rows are skipped by design (the manuscript uses the separate potato
analysis, Fig. S7).

Provenance: ported from AgRichter-review/audit/pnas_code_review/independent.py (ChatGPT, Dec 2026),
reduced to the event check. The kcal factors are typed here on purpose (FAO FBS Handbook Annex I,
kcal/100 g), so the check does not share code with the production path, which reads FoodNutritionDB.
"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RELEASE = os.environ.get('AGRICHTER_SPAM_RELEASE', 'V2r2')
SPAM = Path(os.environ.get('AGRICHTER_SPAM_ROOT', ROOT))
CROPS = ['whea', 'rice', 'maiz', 'barl', 'mill', 'pmil', 'sorg', 'ocer']
KCAL_PER_T = np.array([334, 280, 356, 332, 340, 340, 343, 347]) * 1e4  # kcal per metric ton
SINGLE = {'wheat': 0, 'rice': 1, 'maize': 2}
# Names used in the event tables that SPAM spells differently.
NAMES = {'Czech Republic': 'Czechia', 'United States': 'United States of America',
         'United Kingdom': 'United Kingdom of Great Britain and Northern Ireland',
         'North Korea': 'Dem Peoples Rep of Korea',
         "Democratic People's Republic of Korea": 'Dem Peoples Rep of Korea',
         'Republic of Korea': 'South Korea', 'Laos': 'Lao Peoples Democratic Republic',
         "Lao People's Democratic Republic": 'Lao Peoples Democratic Republic',
         'Burina Faso': 'Burkina Faso', 'Jammu and Kashmir': 'Jammu & Kashmir'}
RTOL = 1e-6


def read(letter):
    """Read one raw SPAM layer (H or P) with the eight grain columns, indexed by grid_code."""
    path, = SPAM.glob(f'spam2020{RELEASE}_global_*/*/spam2020{RELEASE}_global_{letter}_TA.csv')
    cols = ['grid_code', 'ADM0_NAME', 'ADM1_NAME'] + [c.upper() + '_A' for c in CROPS]
    d = pd.read_csv(path, usecols=cols, keep_default_na=False).set_index('grid_code', verify_integrity=True)
    return d.rename(columns={c.upper() + '_A': c for c in CROPS})


def region(name):
    """Whole subdivision name: first part of a bilingual name, without a ' City' or ' Province' suffix."""
    return re.sub(' (City|Province)$', '', name.split(' / ')[0].strip())


def places(event, table, overrides):
    """[(country, [subdivisions])] of an event's footprint, from the overrides if it has one, else from the table."""
    rows = overrides[overrides.event_id == event] if event in set(overrides.event_id) else \
        table[table.event_id == event].rename(columns={'workbook_name': 'name', 'place_level': 'level'})
    subs = rows[rows.level == 'subdivision']
    return [(NAMES.get(r['name'], r['name']),
             [NAMES.get(s, s) for s in subs[subs.gdam_code == r.gdam_code].name])
            for _, r in rows[rows.level != 'subdivision'].iterrows()]


def main():
    """Recompute every event-crop point and exit non-zero if any differs from the production run."""
    h, p = read('H'), read('P')
    geo = h[['ADM0_NAME', 'ADM1_NAME']].combine_first(p[['ADM0_NAME', 'ADM1_NAME']])
    h, p = h.reindex(geo.index, fill_value=0), p.reindex(geo.index, fill_value=0)
    table = pd.read_csv(ROOT / 'ancillary/event_footprints_v1.csv')
    overrides = pd.read_csv(ROOT / 'ancillary/event_footprint_overrides_v1.csv')
    events = pd.read_csv(ROOT / 'results/historical_events_computed.csv')
    province = geo.ADM1_NAME.map(region)
    out = []
    for crop in ['allgrain', 'wheat', 'maize', 'rice']:
        j = SINGLE.get(crop)
        area = (h[CROPS].sum(axis=1) if j is None else h[CROPS[j]]) / 100          # ha -> km2
        kcal = p[CROPS].values @ KCAL_PER_T if j is None else p[CROPS[j]].values * KCAL_PER_T[j]
        keep = (area > 0) & (kcal > 0)  # the envelope's positive-area and positive-production filter
        agg = pd.DataFrame({'country': geo.ADM0_NAME, 'province': province,
                            'a': area.where(keep, 0), 'b': np.where(keep, kcal, 0)}) \
            .groupby(['country', 'province']).sum().reset_index()
        for row in events[events.crop_type == crop].itertuples():
            if row.event_name == 'PotatoFamine':
                continue
            match = np.zeros(len(agg), bool)
            for country, subs in places(row.event_name, table, overrides):
                match |= (agg.country == country) & (agg.province.isin(subs) if subs else True)
            a, b = agg.loc[match, ['a', 'b']].sum()
            ok = np.isclose(a, row.harvest_area_km2, rtol=RTOL, atol=1e-9) and \
                np.isclose(b, row.production_loss_kcal, rtol=RTOL, atol=1e-3)
            out.append(dict(crop=crop, event=row.event_name, km2=a, kcal=b,
                            reported_km2=row.harvest_area_km2, reported_kcal=row.production_loss_kcal, match=ok))
    df = pd.DataFrame(out)
    df.to_csv(ROOT / 'results/independent_event_check.csv', index=False)
    bad = df[~df.match]
    print(f'{len(df) - len(bad)} of {len(df)} event-crop rows match the independent recomputation (rtol {RTOL})')
    if len(bad):
        print(bad.to_string(index=False))
        sys.exit(1)


if __name__ == '__main__':
    main()
