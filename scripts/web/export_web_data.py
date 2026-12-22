#!/usr/bin/env python3
"""Export the data behind the AgRichter web explorer (site/) to site/data/agrichter.json.

The web explorer is a static page (GitHub Pages) that redraws the H-P envelope of Fig. 1 and the buffer view
of Fig. 2 in the browser and lets a reader enter a disrupted area. It runs no science of its own: every number
it shows comes from this file, which is computed with the same package functions as the manuscript figures.

What is exported, for each crop (all grains, wheat, maize, rice):
  * the global H-P envelope from SPAM 2020: upper and lower production bounds (kcal) against disrupted
    harvested area (km2), each on its own area sequence, thinned to about 600 points evenly spaced in M_D;
  * the 1-month and 3-month supply thresholds and total ending stocks (USDA PSD 2019-2021, as in Figs. 1, 2);
  * the historical event footprints from results/historical_events_computed.csv (step0_event_points.py):
    2020 exposure at loss fraction 1, not observed losses;
and, for all grains only (as in Fig. 2):
  * world trend production (kcal), total ending stocks (kcal), and the observed annual shortfalls of world
    production below its linear trend (USDA PSD, 1960 onward).

The calculation is agrichter.workflow.calculate_envelope / calculate_shocks, unchanged. Set
AGRICHTER_SPAM_ROOT if the SPAM 2020 folders are not under the repository root. Runtime is a few minutes.

Provenance: written in December 2026 for the web explorer (site/), Nov-Dec 2026 audit.
"""
import json
import logging
import os
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # the USDA loader reads USDAdata/ relative to the working directory
from agrichter.core.config import Config  # noqa: E402
from agrichter.workflow import calculate_envelope, calculate_shocks  # noqa: E402
from agrichter.visualization.agrichter_scale import AgRichterScaleVisualizer  # noqa: E402

OUT = ROOT / 'site' / 'data' / 'agrichter.json'
CROPS = [('allgrain', 'All grains'), ('wheat', 'Wheat'), ('maize', 'Maize'), ('rice', 'Rice')]
N_POINTS = 600
# Events whose plotted footprint was re-traced in the audit (ancillary/event_footprint_overrides_v1.csv)
TRACED = {
    'Laki1783': 'Footprint re-traced in the 2026 audit (Iceland, Egypt, Chalisa-famine states of India, North China '
                'Plain); the original workbook footprint is kept as a sensitivity. See docs/LAKI_FOOTPRINT_CHECK.md.',
    'Drought18761878': 'Footprint re-traced in the 2026 audit to places where a source reports drought, crop failure or '
                       'famine (northern China, parts of India, northeastern Brazil and others); the original workbook '
                       'footprint of 25 whole countries is kept as a sensitivity. See the Supplementary Information.',
    'ENSO2015_2016': 'Footprint re-traced in the 2026 audit to the documented losses (southern Africa, Central '
                     'America, Ethiopia, Viet Nam, Indonesia). See docs/ENSO2015_FOOTPRINT_CHECK.md.',
}
SHORT = {'ChineseFamine1960': 'China 1959', 'ENSO2015_2016': 'El Niño 2015', 'Drought18761878': 'Great Drought 1876',
         'SovietFamine1921': 'Soviet 1921', 'PotatoFamine': 'Ireland 1845', 'GreatFamine': 'Great Famine 1315',
         'NoSummer': 'No Summer 1816', 'Laki1783': 'Laki 1783', 'MillenniumDrought': 'Australia 2000'}


def thin(area, kcal):
    """Keep about N_POINTS points of a monotone curve, evenly spaced in log10(area), plus its end point."""
    area, kcal = np.asarray(area, float), np.asarray(kcal, float)
    ok = (area > 0) & (kcal > 0)
    area, kcal = area[ok], kcal[ok]
    m = np.log10(area)
    grid = np.linspace(m.min(), m.max(), N_POINTS)
    idx = np.unique(np.r_[np.searchsorted(m, grid).clip(0, len(m) - 1), len(m) - 1])
    return [round(float(x), 4) for x in m[idx]], [float(f'{y:.5g}') for y in kcal[idx]]


def main():
    """Compute every crop's envelope, buffers and events and write site/data/agrichter.json."""
    logging.disable(logging.WARNING)
    stats = calculate_shocks()
    kpt_all = 1e9 * Config(crop_type='allgrain', root_dir='.').get_caloric_content()   # kcal per 1000 MT
    # USDA linear-trend production in the last year (kcal). Exported for reference only: the explorer's share
    # denominator is the SPAM 2020 total ('total_kcal' below), as in Fig. 2 (site/app.js, refProduction).
    world = stats['current_trend_prod'] * kpt_all
    events = pd.read_csv(ROOT / 'results' / 'historical_events_computed.csv')
    viz = AgRichterScaleVisualizer(Config(crop_type='allgrain', root_dir='.'), use_event_types=True)

    out = {'generated': date.today().isoformat(), 'crops': {}}
    for crop, label in CROPS:
        env, cfg, _ = calculate_envelope(crop)
        up_m, up_k = thin(env['upper_bound_harvest'], env['upper_bound_production'])
        lo_m, lo_k = thin(env['lower_bound_harvest'], env['lower_bound_production'])
        thr = dict(cfg.get_thresholds())
        ev = events[(events.crop_type == crop) & (events.production_loss_kcal > 0)]
        out['crops'][crop] = {
            'label': label,
            'total_area_km2': float(np.max(env['upper_bound_harvest'])),
            'total_kcal': float(np.max(env['upper_bound_production'])),
            'upper': {'M': up_m, 'kcal': up_k},
            'lower': {'M': lo_m, 'kcal': lo_k},
            'thresholds': {'1-month supply': float(thr['1 Month']), '3-month supply': float(thr['3 Months']),
                           'Total stocks': float(thr['Total Stocks'])},
            'events': [{'id': r.event_name, 'name': SHORT.get(r.event_name, r.display_name),
                        'M': round(float(r.magnitude_MD), 3), 'area_km2': round(float(r.harvest_area_km2), 1),
                        'kcal': float(f'{r.production_loss_kcal:.4g}'), 'years': f'{r.year_start}–{r.year_end}',
                        'region': r.region, 'driver': viz._consolidate_event_type(r.event_type),
                        'note': TRACED.get(r.event_name, '')}
                       for r in ev.itertuples()],
        }
        print(crop, 'upper', len(up_m), 'lower', len(lo_m), 'events', len(ev), 'thresholds', thr)

    # Fig. 2 quantities (all grains)
    from agrichter.data.usda_wide import load_usda_wide
    p = load_usda_wide('production')
    yrs = p[(p.Commodity == 'Allgrain') & (p.Country == 'World')].sort_values('Year').Year.values
    short = -stats['shocks']
    out['world'] = {
        'trend_production_kcal': float(world),
        'total_stocks_kcal': float(stats['avg_stocks'] * kpt_all),
        'one_month_kcal': float(stats['avg_cons'] / 12 * kpt_all),
        'three_month_kcal': float(stats['avg_cons'] / 4 * kpt_all),
        'shortfalls': [{'year': int(y), 'share': round(float(s), 5)} for y, s in zip(yrs, short) if s > 0],
        'reference_years': '2019–2021',
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(',', ':')))
    print('saved', OUT, f'{OUT.stat().st_size / 1024:.0f} KB')


if __name__ == '__main__':
    main()
