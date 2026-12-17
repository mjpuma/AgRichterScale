#!/usr/bin/env python3
"""Fig. S8 and its table: how much implausible SPAM 2020 cell yields move the all-grain envelope.

SPAM 2020 V2r2 contains grid cells whose yield is physically impossible: maize up to 85 t/ha and sorghum up to
113 t/ha, against world-record field yields of 39 and 16 t/ha (found in the 2026-12-17 bug review,
docs/review/BUG_REVIEW_2026-12-17.md). Most are small cells in Brazil. Because the upper bound takes the
highest-yield cells first, a few such cells raise it at small disrupted areas, while thousands of cells average
them out at large areas.

This script caps each crop's cell yield and redraws the envelope, leaving the main figures unchanged (Michael's
decision, 2026-12-17). For each capped cell the harvested area is kept and the production is reduced to
cap x area, so the capped tonnes are removed, not moved elsewhere. Two caps:

  record   the highest field yield ever recorded for the crop (sources in RECORD_T_HA below). Any cell
           average above it must be a data artefact, so this cap removes only impossible values.
  p99.9    the 99.9th percentile of the crop's cell yields, weighted by harvested area: a stricter cap that
           also trims the extreme but possible tail.

Outputs (results/):
  figureS8_yield_cap_sensitivity.png/.pdf  capped upper and lower bounds divided by the published ones, vs M_D
  figureS8_yield_cap_numbers.csv           the ratios at M_D 1-7, the crossings of the three buffers, the
                                           all-grain event points, and the share of cells and production capped

Everything is 2020 exposure at loss fraction 1, as in the main figures.

Provenance: written by Claude on 2026-12-17 at Michael's request, after the bug review.
"""
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)   # the USDA loaders read USDAdata/ relative to the working directory
from agrichter.core.config import Config  # noqa: E402
from agrichter.data.grid_manager import GridDataManager  # noqa: E402
from agrichter.analysis.envelope_v2 import HPEnvelopeCalculatorV2  # noqa: E402
from agrichter.workflow import load_real_events  # noqa: E402
from agrichter.visualization import journal_style  # noqa: E402

logging.basicConfig(level=logging.WARNING, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger('figS8')

BUSHEL_56LB_PER_ACRE_T_HA = 0.0627666   # 56 lb (25.40117 kg) per acre (0.4046856 ha), maize and sorghum bushels
# Record field yields (t/ha). Each is a whole-field record, so a 5-arcminute cell average above it is impossible.
RECORD_T_HA = {
    'WHEA_A': 17.95,    # Guinness World Records, highest wheat yield: T. Lamyman, Lincolnshire UK, 10 Aug 2022
    'BARL_A': 16.2,     # Guinness World Records, highest barley yield: T. Lamyman, Lincolnshire UK, 13 Jul 2022
    'MAIZ_A': 623.8439 * BUSHEL_56LB_PER_ACRE_T_HA,   # 39.2 t/ha: NCGA National Corn Yield Contest, D. Hula, 2023
    'RICE_A': 1251.5 * 15 / 1000,   # 18.8 t/ha (1,251.5 kg/mu): single-season hybrid rice, Sichuan, Oct 2023
    'SORG_A': 257.77 * BUSHEL_56LB_PER_ACRE_T_HA,    # 16.2 t/ha: National Sorghum Yield Contest record, 2026
}
# No record was found for the millets and other cereals; the sorghum record is used for them (an assumption).
for _col in ('MILL_A', 'PMIL_A', 'OCER_A'):
    RECORD_T_HA[_col] = RECORD_T_HA['SORG_A']
GRAINS = list(RECORD_T_HA)
MD_POINTS = [1, 2, 3, 4, 5, 6, 7]
BUFFERS = {'1 Month': '1-month supply', '3 Months': '3-month supply', 'Total Stocks': 'Total stocks'}


def p999_caps(prod, harv):
    """Per-crop 99.9th percentile of cell yield (t/ha), weighted by harvested area, over cells with area."""
    caps = {}
    for col in GRAINS:
        a, p = harv[col].to_numpy(float), prod[col].to_numpy(float)
        ok = a > 0
        y, w = p[ok] / a[ok], a[ok]
        order = np.argsort(y)
        cum = np.cumsum(w[order]) / w.sum()
        caps[col] = float(y[order][np.searchsorted(cum, 0.999)])
    return caps


def capped(prod, harv, caps):
    """Copy of the production table with each crop's production limited to cap x harvested area."""
    out = prod.copy()
    for col, cap in caps.items():
        limit = harv[col].to_numpy(float) * cap
        out[col] = np.minimum(prod[col].to_numpy(float), limit).astype(prod[col].dtype)
    return out


def crossing(M, P, v):
    """M_D at which the increasing curve P(M) first reaches v (linear interpolation); NaN if never."""
    if v > P.max():
        return np.nan
    i = int(np.argmax(P >= v))
    return float(M[0]) if i == 0 else float(np.interp(v, P[i - 1:i + 1], M[i - 1:i + 1]))


def main():
    """Build the published and the two capped envelopes and events; write the figure and the table."""
    journal_style.apply()
    config = Config(crop_type='allgrain', root_dir='.', use_dynamic_thresholds=True)
    gm = GridDataManager(config)
    prod, harv = gm.load_spam_data()
    thresholds = dict(config.thresholds)
    scenarios = {'published': None, 'record': RECORD_T_HA, 'p99.9': p999_caps(prod, harv)}

    envs, events, rows = {}, {}, []
    p_kcal = {}
    for name, caps in scenarios.items():
        pr = prod if caps is None else capped(prod, harv, caps)
        env = HPEnvelopeCalculatorV2(config).calculate_hp_envelope(pr, harv)
        envs[name] = env
        p_kcal[name] = float(np.max(env['upper_bound_production']))
        # events on the same (capped) table: load_real_events reads the grid manager's tables
        gm.production_df = pr
        gm._cache = {}
        events[name] = load_real_events('allgrain', config, gm).set_index('event_name')
        if caps is not None:
            hit = np.zeros(len(prod), bool)
            for col, cap in caps.items():
                a = harv[col].to_numpy(float)
                hit |= prod[col].to_numpy(float) > cap * a
            for col, cap in caps.items():
                rows.append(dict(kind='cap_t_per_ha', scenario=name, item=col, value=cap))
            rows.append(dict(kind='cells_capped', scenario=name, item='allgrain', value=int(hit.sum())))
            rows.append(dict(kind='world_production_change', scenario=name, item='allgrain',
                             value=p_kcal[name] / p_kcal['published'] - 1))
    gm.production_df = prod

    base = envs['published']
    for name, env in envs.items():
        for bound in ('upper', 'lower'):
            M = np.log10(env[f'{bound}_bound_harvest'])
            P = env[f'{bound}_bound_production']
            M0 = np.log10(base[f'{bound}_bound_harvest'])
            P0 = base[f'{bound}_bound_production']
            for m in MD_POINTS:
                if M0[0] <= m <= M0[-1]:
                    rows.append(dict(kind=f'{bound}_ratio_at_MD', scenario=name, item=m,
                                     value=float(np.interp(m, M, P) / np.interp(m, M0, P0))))
            for key, label in BUFFERS.items():
                rows.append(dict(kind=f'{bound}_crossing_MD', scenario=name, item=label,
                                 value=crossing(M, P, thresholds[key])))
        for ev, r in events[name].iterrows():
            rows.append(dict(kind='event_kcal_ratio', scenario=name, item=ev,
                             value=r['production_loss_kcal'] / events['published'].loc[ev, 'production_loss_kcal']
                             if events['published'].loc[ev, 'production_loss_kcal'] > 0 else np.nan))
    table = pd.DataFrame(rows)
    table.to_csv('results/figureS8_yield_cap_numbers.csv', index=False)

    # Figure: capped bound / published bound against M_D, on the published area grid
    fig, ax = plt.subplots(figsize=(9, 6))
    M0u = np.log10(base['upper_bound_harvest'])
    M0l = np.log10(base['lower_bound_harvest'])
    style = {'record': ('#08306b', '-'), 'p99.9': ('#d94801', '--')}
    label = {'record': 'Cap at record field yield', 'p99.9': 'Cap at 99.9th percentile yield'}
    for name in ('record', 'p99.9'):
        env = envs[name]
        color, ls = style[name]
        up = np.interp(M0u, np.log10(env['upper_bound_harvest']), env['upper_bound_production'])
        lo = np.interp(M0l, np.log10(env['lower_bound_harvest']), env['lower_bound_production'])
        ax.plot(M0u, up / base['upper_bound_production'], color=color, ls=ls, lw=2.4,
                label=f'{label[name]}: upper bound')
        ax.plot(M0l, lo / base['lower_bound_production'], color=color, ls=ls, lw=1.2, alpha=0.7,
                label=f'{label[name]}: lower bound')
    ax.axhline(1, color='0.5', lw=0.8)
    ax.set_xlim(1, 7)
    ax.set_ylim(0.4, 1.05)
    ax.set_xlabel(r'Magnitude ($M_D$)')
    ax.set_ylabel('Capped / published production')
    ax.legend(loc='lower right', fontsize=12)
    out = Path('results/figureS8_yield_cap_sensitivity.png')
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(out.with_suffix('.pdf'), bbox_inches='tight', facecolor='white')
    plt.close(fig)
    with pd.option_context('display.width', 200, 'display.max_rows', 400):
        print(table[~table.kind.isin(['event_kcal_ratio'])].to_string(index=False))
        ev = table[table.kind == 'event_kcal_ratio'].pivot(index='item', columns='scenario', values='value')
        print(ev.round(4).to_string())
    return 0


if __name__ == '__main__':
    sys.exit(main())
