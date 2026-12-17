#!/usr/bin/env python3
"""Per-country all-grain envelope metrics behind Figure 3 and Table S3.

For every country with at least 1,000 km2 of SPAM 2020 grain harvested area, this builds the national
all-grain H-P envelope and records:
  width_10pct    upper / lower envelope production when 10% of the country's grain area is disrupted
                 ("location leverage" at a size-normalised footprint; the Figure 3 map colour).
  width_M4       the same ratio at M_D = 4 (10,000 km2), for countries with more than 20,000 km2 of grain.
  area_cross_1m, area_cross_3m
                 smallest disrupted area whose upper-envelope production reaches the national 1-month or
                 3-month threshold (global USDA threshold x the country's share of SPAM production),
                 linearly interpolated between envelope steps.
  M_cross_3m     log10 of area_cross_3m;  frac_cross_3m = area_cross_3m / national grain area.
plus national area, production, global share, the national thresholds and M_national = log10(area).
Everything is 2020 exposure at loss fraction 1.

Output: results/country_envelope_metrics.csv (sorted by production, largest first).

Provenance: written in the Nov-Dec 2026 audit as scripts/drafts/country_envelope_metrics.py (PR 22); moved
here and commented in the 2026-12-15 cleanup with the calculation unchanged. The envelope itself is the Python
port of Michael J. Puma's MATLAB AgRichter code.
"""
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
logging.disable(logging.WARNING)

from agrichter.core.config import Config  # noqa: E402
from agrichter.data.grid_manager import GridDataManager  # noqa: E402
from agrichter.analysis.envelope_v2 import HPEnvelopeCalculatorV2  # noqa: E402

MIN_AREA_KM2 = 1000.0   # smaller countries give degenerate envelopes and are left out


def interp_at(areas, values, a):
    """Envelope value at disrupted area a (km2), by linear interpolation between envelope steps."""
    return float(np.interp(a, np.r_[0., areas], np.r_[0., values]))


def first_crossing(areas, values, threshold):
    """Smallest area at which the envelope values reach threshold (NaN if they never do).

    Interpolates linearly between the last step below and the first step at or above the threshold.
    """
    idx = np.nonzero(values >= threshold)[0]
    if len(idx) == 0:
        return np.nan
    i = idx[0]
    if i == 0:
        return float(areas[0] * threshold / values[0]) if values[0] else 0.0
    # linear interpolation between i-1 and i
    a0, a1, v0, v1 = areas[i - 1], areas[i], values[i - 1], values[i]
    return float(a0 + (threshold - v0) * (a1 - a0) / (v1 - v0)) if v1 > v0 else float(a1)


def main():
    """Build each country's envelope and write results/country_envelope_metrics.csv."""
    cfg = Config(crop_type='allgrain', root_dir=str(ROOT), use_dynamic_thresholds=True)
    gm = GridDataManager(cfg)
    prod, harv = gm.load_spam_data()
    idx = cfg.get_crop_indices()   # the SPAM crop columns that make up "all grains"
    ha2km2 = cfg.get_unit_conversions()['hectares_to_km2']
    p_global = gm.get_crop_production(prod, idx, convert_to_kcal=True)
    t_global = dict(cfg.thresholds)   # global thresholds in kcal (USDA PSD Allgrain, 2019-2021)
    print('global production kcal %.4e' % p_global, t_global)

    rows = []
    for name, p_c in prod.groupby('ADM0_NAME'):
        h_c = harv.loc[p_c.index]   # the same grid cells in the harvested-area table
        a_nat = gm.get_crop_harvest_area(h_c, idx) * ha2km2
        if a_nat < MIN_AREA_KM2:
            continue
        p_nat = gm.get_crop_production(p_c, idx, convert_to_kcal=True)
        c = Config(crop_type='allgrain', root_dir=str(ROOT), use_dynamic_thresholds=True)
        env = HPEnvelopeCalculatorV2(c).calculate_hp_envelope(p_c, h_c)
        A = np.asarray(env['disruption_areas'], float)
        up = np.asarray(env['upper_bound_production'], float)
        lo = np.asarray(env['lower_bound_production'], float)
        # National thresholds: the global threshold scaled by the country's share of production
        share = p_nat / p_global
        t3 = t_global['3 Months'] * share
        t1 = t_global['1 Month'] * share
        a10 = 0.10 * a_nat
        w10 = interp_at(A, up, a10) / max(interp_at(A, lo, a10), 1e-300)   # guard against a zero lower bound
        wM4 = (interp_at(A, up, 1e4) / interp_at(A, lo, 1e4)) if a_nat > 2e4 else np.nan
        ac3 = first_crossing(A, up, t3)
        ac1 = first_crossing(A, up, t1)
        rows.append(dict(country=name, fips0=p_c['FIPS0'].iloc[0], area_km2=a_nat,
                         production_kcal=p_nat, share_global=share,
                         threshold_1m_kcal=t1, threshold_3m_kcal=t3,
                         width_10pct=w10, width_M4=wM4,
                         area_cross_1m=ac1, area_cross_3m=ac3,
                         # (x == x) is False only for NaN
                         M_cross_3m=np.log10(ac3) if ac3 == ac3 else np.nan,
                         frac_cross_3m=ac3 / a_nat if ac3 == ac3 else np.nan,
                         M_national=np.log10(a_nat)))
    out = pd.DataFrame(rows).sort_values('production_kcal', ascending=False)
    outdir = ROOT / 'results'
    outdir.mkdir(parents=True, exist_ok=True)
    out.to_csv(outdir / 'country_envelope_metrics.csv', index=False)
    print(out.head(25).to_string())
    print(len(out), 'countries')


if __name__ == '__main__':
    main()
