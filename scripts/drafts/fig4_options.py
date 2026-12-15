#!/usr/bin/env python3
"""Three layout options for the redesigned Figure 4 (share of world grain production lost).

All use the same numbers as scripts/drafts/fig4_ladder.py:
  observed global shortfalls (detrended USDA Allgrain, world, 1960-2025), historical footprints at full loss
  (results/historical_events_computed.csv, 2020 exposure), and the 1-month, 3-month and total-stocks lines.
  A  ladder: two rows on one horizontal share axis
  B  ranked bars: one bar per footprint plus the worst observed year, buffers as vertical lines
  C  envelope view: worst-case share against M_D (global upper envelope) with footprints on it, and the
     observed record as a strip on the same share axis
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
TH_COL = {'1-month supply': '#d9941e', '3-month supply': '#e08214', 'Total stocks': '#762a83'}
TH_LS = {'1-month supply': ':', '3-month supply': '--', 'Total stocks': '--'}
NAVY, FILL, GAPC = '#08306b', '#c6dbef', 'crimson'
SHORT = {'ChineseFamine1960': 'China 1959', 'ENSO2015_2016': 'El Niño 2015', 'Drought18761878': 'Great Drought 1876',
         'SovietFamine1921': 'Soviet 1921', 'PotatoFamine': 'Ireland 1845', 'GreatFamine': 'Great Famine 1315',
         'NoSummer': 'No Summer 1816', 'Laki1783': 'Laki 1783', 'MillenniumDrought': 'Australia 2000',
         'DustBowl': 'Dust Bowl 1930', 'SahelDrought2010': 'Sahel 2010', 'Bangladesh': 'Bangladesh 1974',
         'Ethiopia': 'Ethiopia 1983'}


def data():
    stats = calculate_shocks()
    config = Config(crop_type='allgrain', root_dir='.')
    kpt = 1e9 * config.get_caloric_content()
    world = stats['current_trend_prod'] * kpt
    prod_df, harv_df = GridDataManager(config).load_spam_data()
    env = HPEnvelopeCalculatorV2(config).calculate_hp_envelope(prod_df, harv_df)
    M_env = np.log10(env['upper_bound_harvest'])
    up = env['upper_bound_production'] / world
    lo_M = np.log10(env['lower_bound_harvest'])
    lo = env['lower_bound_production'] / world
    th = {'1-month supply': stats['avg_cons'] / 12 * kpt / world, '3-month supply': stats['avg_cons'] / 4 * kpt / world,
          'Total stocks': stats['avg_stocks'] * kpt / world}
    p = load_usda_wide('production')
    a = p[(p.Commodity == 'Allgrain') & (p.Country == 'World')].sort_values('Year')
    obs = -stats['shocks']
    yrs = a.Year.values
    ev = pd.read_csv('results/historical_events_computed.csv')
    ev = ev[(ev.crop_type == 'allgrain') & (ev.production_loss_kcal > 0)].copy()
    ev['share'] = ev.production_loss_kcal / world
    viz = AgRichterScaleVisualizer(Config(crop_type='allgrain', root_dir='.'), use_event_types=True)
    ev['cls'] = ev.event_type.map(viz._consolidate_event_type)
    styles = {k: dict(v) for k, v in viz.event_type_styles.items()}
    styles['Compound/Other']['marker'] = 'h'
    ev['name'] = [SHORT.get(e, d) for e, d in zip(ev.event_name, ev.display_name)]
    return dict(M_env=M_env, up=up, lo_M=lo_M, lo=lo, th=th, obs=obs[obs > 0], yrs=yrs[obs > 0], ev=ev, styles=styles)


def thresholds_v(ax, th, ymax_text, xmax):
    ax.axvspan(th['Total stocks'], xmax, color=GAPC, alpha=0.07, lw=0, zorder=0)
    for k, v in th.items():
        ax.axvline(v, color=TH_COL[k], ls=TH_LS[k], lw=2.2, zorder=1)
        right = k == 'Total stocks'
        ax.text(v + (0.005 if right else -0.005), ymax_text, k, color=TH_COL[k], ha='left' if right else 'right',
                va='top', fontsize=13)


def option_a(d):
    XMAX = 0.56
    fig, ax = plt.subplots(figsize=(11, 5.0))
    ax.set_xlim(0, XMAX)
    ax.set_ylim(0, 1.6)
    thresholds_v(ax, d['th'], 1.56, XMAX)
    ax.text(d['th']['Total stocks'] + 0.005, 1.40, 'Larger than total stocks', color='#a50f15', fontsize=13, va='top')
    y1, y2 = 0.35, 1.0
    ax.scatter(d['obs'], np.full_like(d['obs'], y1), s=60, facecolor='white', edgecolor='#222222', lw=1.1, zorder=3)
    i = d['obs'].argmax()
    ax.annotate(f'Worst year, {int(d["yrs"][i])}: {d["obs"][i] * 100:.0f}%', (d['obs'][i], y1), xytext=(8, 0),
                textcoords='offset points', va='center', fontsize=12)
    ax.text(0.003, y1 + 0.17, 'Observed global shortfalls, 1960–2025', fontsize=14, fontweight='bold')
    ev = d['ev'][d['ev'].share >= 0.01]
    for _, r in ev.iterrows():
        st = d['styles'][r.cls]
        ax.scatter(r.share, y2, marker=st['marker'], s=120, color=st['color'], edgecolor='#222222', lw=0.6, zorder=3)
    for k, (_, r) in enumerate(ev[ev.share >= 0.08].sort_values('share').iterrows()):
        ax.annotate(r['name'], (r.share, y2), xytext=(0, 15 if k % 2 == 0 else -16), textcoords='offset points',
                    ha='center', va='center', fontsize=12)
    ax.text(0.003, y2 + 0.2, 'Historical footprints at full loss (2020 exposure)', fontsize=14, fontweight='bold')
    style_share_x(ax)
    ax.set_yticks([])
    fig.savefig(OUT / 'fig4_option_A_ladder.png', dpi=250, bbox_inches='tight', facecolor='white')


def style_share_x(ax, label='Share of world grain production lost in a year'):
    ticks = [0, 0.1, 0.2, 0.3, 0.4, 0.5]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f'{int(t * 100)}%' for t in ticks])
    ax.set_xlabel(label)
    ax.tick_params(left=False, right=False, top=False)


def option_b(d):
    ev = d['ev'][d['ev'].share >= 0.01].sort_values('share')
    rows = [(r['name'], r.share, d['styles'][r.cls]['color']) for _, r in ev.iterrows()]
    i = d['obs'].argmax()
    rows = [(f'Worst observed year ({int(d["yrs"][i])})', d['obs'][i], '#ffffff')] + rows
    XMAX = 0.56
    fig, ax = plt.subplots(figsize=(10, 7.2))
    ax.set_xlim(0, XMAX)
    y = np.arange(len(rows))
    ax.set_ylim(-0.7, len(rows) + 0.4)
    thresholds_v(ax, d['th'], len(rows) + 0.35, XMAX)
    for yy, (name, v, c) in zip(y, rows):
        ax.barh(yy, v, color=c, edgecolor='#222222', lw=0.8, height=0.62, zorder=2,
                hatch='///' if c == '#ffffff' else None)
        ax.text(v + 0.006, yy, f'{v * 100:.0f}%', va='center', fontsize=12)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=13)
    ax.axhline(0.5, color='#999999', lw=0.8)
    style_share_x(ax, 'Share of world grain production (2020), footprint at full loss')
    ax.tick_params(axis='y', length=0)
    handles = [mpl.patches.Patch(facecolor=v['color'], edgecolor='#222222', label=k) for k, v in d['styles'].items()
               if k in set(d['ev'].cls)]
    ax.legend(handles=handles, loc='lower right', fontsize=12, frameon=False, bbox_to_anchor=(1.0, 0.08))
    fig.savefig(OUT / 'fig4_option_B_bars.png', dpi=250, bbox_inches='tight', facecolor='white')


def option_c(d):
    fig = plt.figure(figsize=(11, 6.2))
    ax = fig.add_axes([0.08, 0.12, 0.66, 0.8])
    ax2 = fig.add_axes([0.76, 0.12, 0.12, 0.8], sharey=ax)
    M, up = d['M_env'], d['up']
    lo = np.interp(M, d['lo_M'], d['lo'])
    ax.fill_between(M, lo, up, color=FILL, lw=0, zorder=0)
    ax.plot(M, up, color=NAVY, lw=2.2)
    ax.plot(M, lo, color=NAVY, lw=1.2)
    for k, v in d['th'].items():
        for a in (ax, ax2):
            a.axhline(v, color=TH_COL[k], ls=TH_LS[k], lw=2.0, zorder=1)
        ax.text(4.02, v * 1.04, k, color=TH_COL[k], fontsize=12.5, va='bottom')
    ax.axhspan(d['th']['Total stocks'], 1, color=GAPC, alpha=0.06, lw=0)
    ev = d['ev'][d['ev'].share >= 0.005]
    for _, r in ev.iterrows():
        st = d['styles'][r.cls]
        ax.scatter(r.magnitude_MD, r.share, marker=st['marker'], s=90, color=st['color'], edgecolor='#222222', lw=0.6, zorder=3)
    for _, r in ev[ev.share >= 0.08].iterrows():
        right = r.event_name == 'Laki1783'
        ax.annotate(r['name'], (r.magnitude_MD, r.share), xytext=(8 if right else -8, 4 if right else 0),
                    textcoords='offset points', ha='left' if right else 'right', va='center', fontsize=12,
                    bbox=dict(boxstyle='square,pad=0.05', fc='white', ec='none', alpha=0.8))
    ax.set_xlim(4, 7)
    ax.set_ylim(0, 0.6)
    ax.set_xlabel('Magnitude ($M_D$)')
    ax.set_ylabel('Share of world grain production')
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    ax.set_yticklabels([f'{int(t * 100)}%' for t in ax.get_yticks()])
    ax.text(4.05, 0.57, 'Historical footprints at full loss, within the envelope', fontsize=13, fontweight='bold', va='top')
    rng = np.random.default_rng(1)
    ax2.scatter(rng.uniform(-0.25, 0.25, len(d['obs'])), d['obs'], s=40, facecolor='white', edgecolor='#222222', lw=1.0, zorder=3)
    ax2.set_xlim(-0.6, 0.6)
    ax2.set_xticks([])
    ax2.tick_params(labelleft=False, left=False, right=False)
    ax2.set_title('Observed\nyears,\n1960–2025', fontsize=12.5, pad=6)
    fig.savefig(OUT / 'fig4_option_C_envelope.png', dpi=250, bbox_inches='tight', facecolor='white')


if __name__ == '__main__':
    d = data()
    option_a(d)
    option_b(d)
    option_c(d)
    print('saved A, B, C')
