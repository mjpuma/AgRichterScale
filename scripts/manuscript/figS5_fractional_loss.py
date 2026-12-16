#!/usr/bin/env python3
"""
Figure S5: Sensitivity of the event points and the buffer crossings to loss severity

M_D = log10(A_H / km^2) is the size of a disruption: the harvested area its footprint covers. The share of
the harvest lost inside that area, f, is its severity and is treated separately (Methods). The main-text
figures use f = 1 (complete loss), so their points are 2020 exposure and their envelopes bounds.

At a uniform severity f, the production lost inside any area A is f times the production of that area, so

    M_D(f) = M_D(1)        L(f) = f * L(1)

Each event drops straight down by log10 f on the log production axis, and so does the envelope: the band at
severity f runs from f * lower(A) to f * upper(A). Containment is immediate (f * lower <= f * L <= f * upper).
A buffer T is reached where f * upper(A) = T, so the crossing magnitude rises as f falls, and no area of any
size reaches T once f * (world production) < T.

Until Dec 2026 this figure used an "effective area" convention, M_D(f) = M_D(1) + log10 f (events sliding down
and left along unit slope against the unscaled envelope). For a uniform f the two are one-to-one and give the
same containment and buffer verdicts; the fixed-M_D form is used because it keeps M_D a property of the hazard's
footprint (like seismic magnitude), matches the general loss-fraction form in SI section 1.3, and stays defined
when f varies in space.

Output: results/figureS5_fractional_loss_sensitivity.png / .svg / .pdf, and the numbers quoted in the caption in
results/figureS5_numbers.csv.

Provenance: July 2026 fixes; labelled as exposure at three loss fractions in the Nov-Dec 2026 audit (PR 19);
switched to fixed M_D in the Dec 2026 math recheck. Overleaf: figures/figureS5_fractional_loss_sensitivity_2026-12.png.
"""

import logging
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np
import pandas as pd

# Repository root (scripts/manuscript/ is two levels down); work from there, because the output and
# input paths below (results/, ancillary/, USDAdata/) are relative to it.
REPO_ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO_ROOT_DIR))
os.chdir(REPO_ROOT_DIR)

from agrichter.core.config import Config
from agrichter.data.grid_manager import GridDataManager
from agrichter.analysis.envelope_v2 import HPEnvelopeCalculatorV2
from agrichter.visualization import journal_style

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger('figS5')

FRACTIONS = [1.0, 0.5, 0.25]
SHADE = {1.0: '#1f4e79', 0.5: '#4f8fc0', 0.25: '#a6c8e4'}
BAND = {1.0: '#d5e3f0', 0.5: '#b9d1e8', 0.25: '#9fc1e0'}
BUFFER_STYLE = {'1 Month': ('1-month supply', '#e0a100', (0, (6, 3))),
                '3 Months': ('3-month supply', '#d4441c', (0, (6, 3))),
                'Total Stocks': ('Total stocks', '#6a1b9a', (0, (2, 2)))}


def crossing(M, P, v):
    """M_D at which the increasing curve P(M) first reaches v (linear interpolation), or None."""
    if v > P.max():
        return None
    i = int(np.argmax(P >= v))
    return float(M[0]) if i == 0 else float(np.interp(v, P[i - 1:i + 1], M[i - 1:i + 1]))


def main():
    """Draw Fig. S5: event points and envelope at severities 1, 0.5 and 0.25, with M_D held fixed."""
    logger.info("Generating Figure S5: severity sensitivity (fixed M_D)...")
    journal_style.apply()

    config = Config(crop_type='allgrain', root_dir='.', use_dynamic_thresholds=True)
    grid_manager = GridDataManager(config)
    prod_df, harv_df = grid_manager.load_spam_data()
    env = HPEnvelopeCalculatorV2(config).calculate_hp_envelope(prod_df, harv_df)
    M_up, P_up = np.log10(env['upper_bound_harvest']), env['upper_bound_production']
    M_low, P_low = np.log10(env['lower_bound_harvest']), env['lower_bound_production']
    thresholds = dict(config.thresholds)

    events = pd.read_csv('results/historical_events_computed.csv')
    events = events[(events['crop_type'] == 'allgrain') & (events['harvest_area_km2'] > 0)].copy()
    logger.info(f"Loaded {len(events)} allgrain events")

    fig, ax = plt.subplots(figsize=(10, 8))
    Mq = np.linspace(max(M_up.min(), M_low.min()), min(M_up.max(), M_low.max()), 600)
    lo_q, up_q = np.interp(Mq, M_low, P_low), np.interp(Mq, M_up, P_up)
    # band at complete loss; the bounds at f = 0.5 and 0.25 are the same curves moved down by log10 f
    ax.fill_between(Mq, lo_q, up_q, color=BAND[1.0], lw=0, zorder=1)
    LS = {1.0: '-', 0.5: (0, (6, 2)), 0.25: (0, (2, 2))}
    for f in FRACTIONS:
        ax.plot(M_up, f * P_up, color=SHADE[f], lw=2.4 if f == 1 else 1.6, ls=LS[f], zorder=3)
        ax.plot(M_low, f * P_low, color=SHADE[f], lw=2.0 if f == 1 else 1.4, ls=LS[f], zorder=3)

    # buffer lines, labelled at the left edge; labels closer than a factor 1.6 are pushed apart
    label_y = []
    for key, value in sorted(thresholds.items(), key=lambda kv: kv[1]):
        name, color, ls = BUFFER_STYLE[key]
        ax.axhline(value, color=color, ls=ls, lw=2, zorder=2)
        y = value * 1.25
        if label_y and y < label_y[-1] * 1.9:
            y = label_y[-1] * 1.9
        label_y.append(y)
        ax.text(1.08, y, name, color=color, fontsize=14, va='bottom', ha='left', zorder=6)

    # each event keeps its magnitude; production lost scales with f (a vertical segment on the log axis)
    for _, row in events.iterrows():
        M1, L1 = row['magnitude_MD'], row['production_loss_kcal']
        ax.plot([M1, M1], [L1 * FRACTIONS[-1], L1], color='0.45', lw=0.9, zorder=4)
        for f in FRACTIONS:
            ax.scatter(M1, L1 * f, s=70 if f == 1 else 45, color=SHADE[f], edgecolors='black', linewidths=0.6, zorder=5)

    handles = [mlines.Line2D([0], [0], marker='o', color=SHADE[f], ls=LS[f], lw=1.6, markerfacecolor=SHADE[f],
                             markeredgecolor='black', markersize=9 if f == 1 else 7.5,
                             label=f'Share lost {f:g}: events and bounds') for f in FRACTIONS]
    ax.legend(handles=handles, loc='lower right', fontsize=14, handlelength=3)
    ax.set_yscale('log')
    ax.set_xlim(1, 7)
    ax.set_ylim(1e8, 2e16)
    ax.set_xlabel(r'Magnitude $M_D$ = log$_{10}$(harvested area affected, km$^2$)')
    ax.set_ylabel('Production lost (kcal)')

    out = Path('results/figureS5_fractional_loss_sensitivity.png')
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    for ext in ('.svg', '.pdf'):
        fig.savefig(out.with_suffix(ext), bbox_inches='tight', facecolor='white')
    plt.close(fig)
    logger.info(f"Saved {out}")

    # numbers quoted in the caption and text: buffer crossings and event ratios at each severity
    rows = []
    for f in FRACTIONS:
        for key, value in thresholds.items():
            rows.append(dict(kind='crossing', severity=f, item=BUFFER_STYLE[key][0],
                             upper_MD=crossing(M_up, P_up, value / f), lower_MD=crossing(M_low, P_low, value / f)))
        for _, r in events.iterrows():
            rows.append(dict(kind='event', severity=f, item=r['event_name'], upper_MD=r['magnitude_MD'],
                             ratio_3month=f * r['production_loss_kcal'] / thresholds['3 Months'],
                             ratio_1month=f * r['production_loss_kcal'] / thresholds['1 Month']))
    rows.append(dict(kind='min_severity_any_area', item='Total stocks', ratio_3month=thresholds['Total Stocks'] / P_up.max()))
    rows.append(dict(kind='min_severity_any_area', item='3-month supply', ratio_3month=thresholds['3 Months'] / P_up.max()))
    pd.DataFrame(rows).to_csv('results/figureS5_numbers.csv', index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
