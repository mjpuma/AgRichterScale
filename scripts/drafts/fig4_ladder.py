#!/usr/bin/env python3
"""Draft alternative Figure 4: the fragility gap as a ladder on one axis.

One horizontal axis, the share of world grain production lost in a year, carries:
  * the observed annual global shortfalls, 1960-2025 (detrended USDA Allgrain, world; as in fig4_overhaul.py);
  * the 2020 exposure of the historical event footprints at full loss (results/historical_events_computed.csv);
  * the 1-month, 3-month and total-stocks lines (USDA PSD 2019-2021, as in Figs 2 and 4);
  * on the top axis, the smallest footprint (M_D, global upper envelope) that could cause each share.
The gap it shows: no observed year exceeds 12%, but footprints of the size history has produced could
expose 25-50% at worst-case intensity. Exposure is not loss (Fig S5 shows partial intensities).
"""
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.chdir(ROOT)
from fig4_overhaul import calculate_shocks  # noqa: E402
from agrichter.core.config import Config  # noqa: E402
from agrichter.data.grid_manager import GridDataManager  # noqa: E402
from agrichter.data.usda_wide import load_usda_wide  # noqa: E402
from agrichter.analysis.envelope_v2 import HPEnvelopeCalculatorV2  # noqa: E402
from agrichter.visualization.agrichter_scale import AgRichterScaleVisualizer  # noqa: E402
import matplotlib as mpl  # noqa: E402
import classic_style  # noqa: E402

logging.disable(logging.ERROR)
mpl.rcParams.update(mpl.rcParamsDefault)
classic_style.apply()
OUT = ROOT / 'results/drafts'
TH_COL = {'1-month supply': '#fdb863', '3-month supply': '#e08214', 'Total stocks': '#762a83'}
SHORT = {'ChineseFamine1960': 'China 1959', 'ENSO2015_2016': 'El Niño 2015', 'Drought18761878': 'Great Drought 1876',
         'SovietFamine1921': 'Soviet 1921', 'PotatoFamine': 'Ireland 1845', 'GreatFamine': 'Great Famine 1315',
         'NoSummer': 'No Summer 1816', 'Laki1783': 'Laki 1783', 'MillenniumDrought': 'Australia 2000',
         'DustBowl': 'Dust Bowl 1930', 'SahelDrought2010': 'Sahel 2010', 'Bangladesh': 'Bangladesh 1974',
         'Ethiopia': 'Ethiopia 1983'}


def main():
    stats = calculate_shocks()
    config = Config(crop_type='allgrain', root_dir='.')
    kcal_per_tmt = 1e9 * config.get_caloric_content()
    world = stats['current_trend_prod'] * kcal_per_tmt
    prod_df, harv_df = GridDataManager(config).load_spam_data()
    env = HPEnvelopeCalculatorV2(config).calculate_hp_envelope(prod_df, harv_df)
    M_env, P_up = np.log10(env['upper_bound_harvest']), env['upper_bound_production']
    th = {'1-month supply': stats['avg_cons'] / 12, '3-month supply': stats['avg_cons'] / 4, 'Total stocks': stats['avg_stocks']}
    th = {k: v * kcal_per_tmt / world for k, v in th.items()}
    K = -np.log(0.32)
    rp = {k: np.exp(v / (stats['sigma'] / K)) for k, v in th.items()}

    p = load_usda_wide('production')
    a = p[(p.Commodity == 'Allgrain') & (p.Country == 'World')].sort_values('Year')
    yrs = a.Year.values
    obs = -stats['shocks']
    obs_y, obs_v = yrs[obs > 0], obs[obs > 0]

    ev = pd.read_csv('results/historical_events_computed.csv')
    ev = ev[(ev.crop_type == 'allgrain') & (ev.production_loss_kcal > 0)].copy()
    ev['share'] = ev.production_loss_kcal / world
    viz = AgRichterScaleVisualizer(Config(crop_type='allgrain', root_dir='.'), use_event_types=True)
    ev['cls'] = ev.event_type.map(viz._consolidate_event_type)
    styles = {k: dict(v) for k, v in viz.event_type_styles.items()}
    styles['Compound/Other']['marker'] = 'h'
    ev = ev[ev.share >= 0.01].sort_values('share')

    XMAX = 0.56
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.set_xlim(0, XMAX)
    ax.set_ylim(0.0, 1.95)
    # fragility gap: beyond total stocks
    ax.axvspan(th['Total stocks'], XMAX, color='crimson', alpha=0.07, lw=0)
    ax.text(th['Total stocks'] + 0.008, 1.62, 'Fragility gap:\nlarger than total stocks', color='#a50f15',
            fontsize=13, va='top')
    for k, v in th.items():
        ax.axvline(v, color=TH_COL[k], ls='--', lw=2.2, zorder=1)
        lab = k if k == '1-month supply' else f'{k}\n(RP {"~%.0f" % rp[k] if rp[k] < 1000 else ">1,000"} yr)'
        right = k == 'Total stocks'
        ax.text(v + (0.006 if right else -0.006), 1.9, lab, color=TH_COL[k] if k != '1-month supply' else '#c47c0e',
                ha='left' if right else 'right', va='top', fontsize=12.5, linespacing=1.05)

    # row 1: observed shortfalls
    y1 = 0.35
    ax.scatter(obs_v, np.full_like(obs_v, y1), s=60, facecolor='white', edgecolor='#222222', lw=1.1, zorder=3)
    for i in np.argsort(obs_v)[-1:]:
        ax.annotate(f'{int(obs_y[i])}: {obs_v[i] * 100:.0f}%', (obs_v[i], y1), xytext=(0, 14), textcoords='offset points',
                    ha='center', fontsize=12)
    ax.text(0.003, y1 + 0.28, 'Observed global shortfalls, 1960–2025', fontsize=14, fontweight='bold', va='bottom')

    # row 2: event footprints (exposure at full loss)
    y2 = 1.15
    for _, r in ev.iterrows():
        st = styles[r.cls]
        ax.scatter(r.share, y2, marker=st['marker'], s=120, color=st['color'], edgecolor='#222222', lw=0.6, zorder=3)
    big = ev[ev.share >= 0.08].sort_values('share')
    for k, (_, r) in enumerate(big.iterrows()):
        ax.annotate(SHORT.get(r.event_name, r.display_name), (r.share, y2), xytext=(0, -16 if k % 2 else 15),
                    textcoords='offset points', ha='center', va='center', fontsize=12)
    ax.text(0.003, y2 + 0.36, 'Historical footprints, 2020 exposure at full loss', fontsize=14, fontweight='bold',
            va='bottom')

    ax.set_yticks([])
    for sp in ('left', 'right'):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel('Share of world grain production (kcal)')
    ticks = [0, 0.1, 0.2, 0.3, 0.4, 0.5]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f'{int(t * 100)}%' for t in ticks])
    ax.tick_params(left=False, right=False, top=False)
    # top axis: smallest footprint (upper envelope) that could cause each share
    top = ax.twiny()
    top.set_xlim(ax.get_xlim())
    ms = [5.0, 5.5, 6.0, 6.5]
    top.set_xticks([float(np.interp(m, M_env, P_up)) / world for m in ms])
    top.set_xticklabels([f'{m:g}' for m in ms])
    top.tick_params(top=True, bottom=False)
    top.set_xlabel('Smallest footprint that could cause it, $M_D$ (worst-case location)')
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'fig4_ladder.{ext}', dpi=300 if ext == 'png' else None, bbox_inches='tight', facecolor='white')
    print({k: round(v, 3) for k, v in th.items()}, {k: round(v) for k, v in rp.items()})
    print(ev[['event_name', 'share']].round(3).to_string(index=False))
    print('max obs', obs_v.max(), obs_y[obs_v.argmax()])


if __name__ == '__main__':
    main()
