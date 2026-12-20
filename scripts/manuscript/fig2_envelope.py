#!/usr/bin/env python3
"""Figure 2: where the magnitude scale meets the global grain buffers.

Left panel: share of world grain production (log scale) against magnitude M_D, with
  - the global all-grain H-P envelope (upper bound thick, lower bound thin, band between them),
    each expressed as a share of SPAM 2020 world all-grain production (kcal), so the envelope ends at 100%
    when all grain area is disrupted (since Dec 2026; earlier versions divided by the USDA trend value for
    the last year);
  - the 1-month supply, 3-month supply and total ending stocks lines (2019-2021 USDA means) and a faint red
    band above total stocks;
  - a grey band between the M_D at which the upper and the lower envelope reach total stocks: inside it,
    location alone decides whether a disruption of that size exceeds world stocks (M_D about 5.95-6.62);
  - the historical footprints with M_D >= 4.8 at full loss (2020 exposure, not observed losses).
Right panel: the observed record on the same share axis, each year's shortfall of world Allgrain production
below its linear trend, 1960-2025 (only shortfalls of at least 0.5% are drawn; the worst year is labelled).

Output: results/figure2_envelope.png and .pdf (Overleaf: figures/figure2_envelope_2026-12-17.png).
Data: SPAM 2020 (envelope), USDAdata/ (shocks and buffers, via agrichter.workflow.calculate_shocks),
results/historical_events_computed.csv (step0_event_points.py).

Provenance: the shock model (linear detrending of USDA world production) is from the Jan 2026 "Fragility Gap"
Figure 2 of the Python port (scripts/fig4_overhaul.py). This redesign, "option C", was written in the Nov-Dec
2026 audit (scripts/drafts/fig4_options.py and fig2_envelope.py, branch drafts/figure-1-and-3-options) and
approved by Michael on 2026-12-15; it had not reached main before the 2026-12-15 cleanup, which merged the
data step and the drawing into this one file without changing either.
"""
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # the USDA loader reads USDAdata/ relative to the working directory
from agrichter.core.config import Config  # noqa: E402
from agrichter.data.grid_manager import GridDataManager  # noqa: E402
from agrichter.data.usda_wide import load_usda_wide  # noqa: E402
from agrichter.analysis.envelope_v2 import HPEnvelopeCalculatorV2  # noqa: E402
from agrichter.visualization.agrichter_scale import AgRichterScaleVisualizer  # noqa: E402
from agrichter.visualization import journal_style  # noqa: E402
from agrichter.workflow import calculate_shocks  # noqa: E402

logging.disable(logging.ERROR)
mpl.rcParams.update(mpl.rcParamsDefault)
journal_style.apply()

OUT = ROOT / 'results'
# Buffer line colours and styles
TH_COL = {'1-month supply': '#d9941e', '3-month supply': '#e08214', 'Total stocks': '#762a83'}
TH_LS = {'1-month supply': ':', '3-month supply': '--', 'Total stocks': '--'}
NAVY, FILL, GAPC = '#08306b', '#c6dbef', 'crimson'   # envelope lines, envelope band, above-stocks band
# Short event names for the labels
SHORT = {'ChineseFamine1960': 'China 1959', 'ENSO2015_2016': 'El Niño 2015', 'Drought18761878': 'Great Drought 1876',
         'SovietFamine1921': 'Soviet 1921', 'PotatoFamine': 'Ireland 1845', 'GreatFamine': 'Great Famine 1315',
         'NoSummer': 'No Summer 1816', 'Laki1783': 'Laki 1783', 'MillenniumDrought': 'Australia 2000',
         'DustBowl': 'Dust Bowl 1930', 'SahelDrought2010': 'Sahel 2010', 'Bangladesh': 'Bangladesh 1974',
         'Ethiopia': 'Ethiopia 1983'}


# The Potato Famine is a potato failure; it is checked against the potato envelope in Fig. S7 and is left out of the
# grain figures (Michael, 2026-12-20). The main-text grain analysis therefore has 22 events.
NOT_GRAIN = {'PotatoFamine'}

def data():
    """Collect everything the figure plots, with every quantity as a share of world grain production.

    World production is the SPAM 2020 all-grain total in kcal (the envelope's end point), the same
    denominator as the web explorer. The USDA buffers are converted to kcal with the all-grain caloric
    content (1000 MT -> kcal: 1e9 g x kcal/g), which is defined so that SPAM and USDA share one calorie basis. Returns a dict with the envelope (M_env, up, lo_M, lo),
    the buffers (th), the observed shortfalls and their years (obs, yrs; positive = below trend), the events
    with their share, driver class and short name (ev), and the driver-class marker styles (styles).
    """
    stats = calculate_shocks()
    config = Config(crop_type='allgrain', root_dir='.')
    kpt = 1e9 * config.get_caloric_content()   # kcal per 1000 metric tons
    prod_df, harv_df = GridDataManager(config).load_spam_data()
    env = HPEnvelopeCalculatorV2(config).calculate_hp_envelope(prod_df, harv_df)
    world = float(np.max(env['upper_bound_production']))   # SPAM 2020 world all-grain production, kcal
    # upper and lower bounds have their own area sequences
    M_env = np.log10(env['upper_bound_harvest'])
    up = env['upper_bound_production'] / world
    lo_M = np.log10(env['lower_bound_harvest'])
    lo = env['lower_bound_production'] / world
    # 1 month = annual consumption / 12, 3 months = / 4; total stocks = mean ending stocks
    th = {'1-month supply': stats['avg_cons'] / 12 * kpt / world, '3-month supply': stats['avg_cons'] / 4 * kpt / world,
          'Total stocks': stats['avg_stocks'] * kpt / world}
    p = load_usda_wide('production')
    a = p[(p.Commodity == 'Allgrain') & (p.Country == 'World')].sort_values('Year')
    # Shortfall below trend is positive. It is a share of that year's USDA trend value, while the envelope and
    # buffers are shares of the SPAM 2020 total; the two denominators differ by a few percent (USDA trend 2025
    # vs SPAM 2020 kcal), which does not show on the log axis.
    obs = -stats['shocks']
    yrs = a.Year.values
    ev = pd.read_csv('results/historical_events_computed.csv')
    ev = ev[(ev.crop_type == 'allgrain') & (ev.production_loss_kcal > 0) & ~ev.event_name.isin(NOT_GRAIN)].copy()
    ev['share'] = ev.production_loss_kcal / world
    viz = AgRichterScaleVisualizer(Config(crop_type='allgrain', root_dir='.'), use_event_types=True)
    ev['cls'] = ev.event_type.map(viz._consolidate_event_type)
    styles = {k: dict(v) for k, v in viz.event_type_styles.items()}
    styles['Compound/Other']['marker'] = 'h'   # hexagon, as in Figs 1 and 4
    ev['name'] = [SHORT.get(e, d) for e, d in zip(ev.event_name, ev.display_name)]
    # only the years with a shortfall are kept
    return dict(M_env=M_env, up=up, lo_M=lo_M, lo=lo, th=th, obs=obs[obs > 0], yrs=yrs[obs > 0], ev=ev, styles=styles)


# Label offsets in points (dx, dy, horizontal alignment) for the events in the left panel
LABEL = {'Drought18761878': (-10, 0, 'right'), 'ChineseFamine1960': (-10, 0, 'right'), 'Laki1783': (10, -2, 'left'),
         'NoSummer': (-10, 4, 'right'), 'ENSO2015_2016': (9, -10, 'left'), 'GreatFamine': (-14, 12, 'right'),
         'PotatoFamine': (-10, 0, 'right'), 'DustBowl': (-10, -2, 'right'), 'SovietFamine1921': (8, -12, 'left'),
         'SahelDrought2010': (9, -4, 'left'), 'Bangladesh': (-10, 2, 'right'), 'MillenniumDrought': (9, -6, 'left'),
         'Ethiopia': (9, -8, 'left')}
X0, X1, Y0, Y1 = 4.8, 7.0, 0.005, 1.0   # axis limits: M_D and share


def cross(M, P, v):
    """M_D at which the increasing curve P(M) reaches value v (linear interpolation)."""
    i = np.searchsorted(P, v)
    return float(np.interp(v, P[i - 1:i + 1], M[i - 1:i + 1]))


def main():
    """Draw the figure and print the envelope crossings of the three buffers."""
    d = data()
    M, up = d['M_env'], d['up']
    lo_M, lo = d['lo_M'], d['lo']
    th = d['th']
    fig = plt.figure(figsize=(11, 7.4))
    # ax: envelope against M_D; ax2: observed record against year, sharing the share axis
    ax = fig.add_axes([0.10, 0.13, 0.62, 0.82])
    ax2 = fig.add_axes([0.76, 0.13, 0.19, 0.82], sharey=ax)

    # band between the bounds, with the lower bound interpolated onto the upper bound's M_D grid
    ax.fill_between(M, np.interp(M, lo_M, lo), up, color=FILL, lw=0, zorder=0)
    ax.plot(M, up, color=NAVY, lw=2.4, zorder=1)
    ax.plot(lo_M, lo, color=NAVY, lw=1.6, zorder=1)
    for a in (ax, ax2):
        a.axhspan(th['Total stocks'], Y1, color=GAPC, alpha=0.07, lw=0, zorder=0)

    # where the envelope bounds reach total stocks: between them, location decides
    m_up, m_lo = cross(M, up, th['Total stocks']), cross(lo_M, lo, th['Total stocks'])
    ax.axvspan(m_up, m_lo, ymin=0, ymax=1, color='#999999', alpha=0.12, lw=0, zorder=0)
    for m in (m_up, m_lo):
        ax.plot([m, m], [Y0, th['Total stocks']], color='#555555', lw=1.0, ls='-', zorder=0.5)
    ax.annotate('', xy=(m_lo, 0.0075), xytext=(m_up, 0.0075),
                arrowprops=dict(arrowstyle='<->', color='#444444', lw=1.2))
    ax.text((m_up + m_lo) / 2, 0.0085, f'$M_D$ {m_up:.1f}–{m_lo:.1f}', ha='center', va='bottom', fontsize=14,
            color='#333333')

    # buffer lines in both panels; names at the left edge (3-month below its line, the others above)
    for k, v in th.items():
        for a in (ax, ax2):
            a.axhline(v, color=TH_COL[k], ls=TH_LS[k], lw=2.2, zorder=1)
        below = k == '3-month supply'
        ax.text(X0 + 0.03, v * (0.93 if below else 1.07), k, color=TH_COL[k], fontsize=15,
                va='top' if below else 'bottom')

    # historical footprints inside the axis window
    ev = d['ev'][(d['ev'].magnitude_MD >= X0) & (d['ev'].share >= Y0)]
    for _, r in ev.iterrows():
        st = d['styles'][r.cls]
        ax.scatter(r.magnitude_MD, r.share, marker=st['marker'], s=130 if st['marker'] == 'h' else 110,
                   color=st['color'], edgecolor='#222222', lw=0.7, zorder=3)
        dx, dy, ha = LABEL.get(r.event_name, (8, 0, 'left'))
        ax.annotate(r['name'], (r.magnitude_MD, r.share), xytext=(dx, dy), textcoords='offset points', ha=ha,
                    va='center', fontsize=13, zorder=4,
                    bbox=dict(boxstyle='square,pad=0.05', fc='white', ec='none', alpha=0.8))

    ax.set_xscale('linear')
    ax.set_yscale('log')
    ax.set_xlim(X0, X1)
    ax.set_xticks([5.0, 5.5, 6.0, 6.5])
    ax.set_ylim(Y0, Y1)
    yt = [0.01, 0.03, 0.1, 0.3, 1.0]
    ax.set_yticks(yt)
    ax.set_yticklabels(['1%', '3%', '10%', '30%', '100%'])
    ax.minorticks_off()
    ax.set_xlabel('Magnitude ($M_D$)')
    ax.set_ylabel('Share of world grain production')

    # observed record: shortfall below trend against year (same share axis)
    keep = d['obs'] >= Y0
    obs, yrs = d['obs'][keep], d['yrs'][keep]
    ax2.vlines(yrs, Y0, obs, color='#888888', lw=0.9, zorder=2)
    ax2.scatter(yrs, obs, s=40, facecolor='white', edgecolor='#222222', lw=1.1, zorder=3)
    i = obs.argmax()
    ax2.annotate(f'{int(yrs[i])}', (yrs[i], obs[i]), xytext=(0, 11), textcoords='offset points',
                 ha='center', fontsize=13)
    ax2.set_xlim(1957, 2028)
    ax2.set_xticks([1960, 1990, 2020])
    ax2.tick_params(axis='x', labelsize=13)
    ax2.set_xlabel('Year (observed)')
    ax2.tick_params(labelleft=False, left=False, right=False)

    # legend: driver classes present, plus the observed-year marker
    styles = d['styles']
    handles = [mpl.lines.Line2D([0], [0], marker=v['marker'], color='w', markerfacecolor=v['color'],
                                markeredgecolor='#222222', markersize=11, label=k)
               for k, v in styles.items() if k in set(ev.cls)]
    handles.append(mpl.lines.Line2D([0], [0], marker='o', color='w', markerfacecolor='white', markeredgecolor='#222222',
                                    markersize=10, label='Observed annual shortfall'))
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.51, 0.045), ncol=3, frameon=False, fontsize=13.5)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'figure2_envelope.{ext}', dpi=300 if ext == 'png' else None, bbox_inches='tight', facecolor='white')
    print('upper/lower crossing of total stocks', round(m_up, 3), round(m_lo, 3),
          {k: round(cross(M, up, v), 3) for k, v in th.items()}, {k: round(cross(lo_M, lo, v), 3) for k, v in th.items()})
    print('area km2 at crossings', round(10 ** m_up), round(10 ** m_lo), 'world grain area km2', round(10 ** M.max()))


if __name__ == '__main__':
    main()
