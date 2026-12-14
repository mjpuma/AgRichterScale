#!/usr/bin/env python3
"""Draft Figure 1 replacement: the 23 plotted events on a timeline.

x: years of the event (bar from start to end, marker at the start year).
y: M_D of the all-grain footprint (SPAM 2020 harvested area at loss fraction 1),
from results/historical_events_computed.csv (Laki on its traced footprint).
Dashed lines: the M_D at which the global upper envelope first reaches the
1-month and 3-month Allgrain supply thresholds.
"""
import logging, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
logging.disable(logging.ERROR)
from agrichter.core.config import Config
from agrichter.data.grid_manager import GridDataManager
from agrichter.analysis.envelope_v2 import HPEnvelopeCalculatorV2
from agrichter.visualization.agrichter_scale import AgRichterScaleVisualizer

mpl.rcParams.update({'font.size': 11, 'axes.linewidth': 0.8})
SEGMENTS = [(1305, 1330), (1775, 1885), (1915, 2026)]
WIDTHS = [0.6, 2.2, 4.4]
ONGOING_END = 2024
# label offsets in points (dx, dy, ha); default sits above-right of the onset marker
LABEL_POS = {
    'GreatFamine': (-8, -16, 'left'), 'Laki1783': (-6, 12, 'left'), 'NoSummer': (-6, 12, 'left'),
    'PotatoFamine': (-6, 12, 'left'), 'Drought18761878': (-6, 12, 'right'),
    'SovietFamine1921': (-4, 12, 'left'), 'DustBowl': (-4, 12, 'left'), 'ChineseFamine1960': (-4, 12, 'left'),
    'Bangladesh': (-8, 10, 'right'), 'Ethiopia': (-8, -10, 'right'), 'MillenniumDrought': (-8, 9, 'right'),
    'SahelDrought2010': (-8, 9, 'right'), 'ENSO2015_2016': (-8, 10, 'right'),
    'Syria': (-8, 8, 'right'), 'NorthKorea1990s': (-8, 8, 'right'), 'SierraLeone': (-8, -9, 'right'),
    'Liberia': (-8, -9, 'right'), 'Laos': (-8, 4, 'right'), 'Yemen': (-8, 4, 'right'), 'Haiti': (-8, -8, 'right'),
    'EastTimor': (-8, 0, 'right'), 'Solomon': (-8, -6, 'right'), 'Vanuatu': (-8, 8, 'right'),
}


def envelope_crossings():
    cfg = Config(crop_type='allgrain', root_dir=str(ROOT), use_dynamic_thresholds=True)
    prod, harv = GridDataManager(cfg).load_spam_data()
    env = HPEnvelopeCalculatorV2(cfg).calculate_hp_envelope(prod, harv)
    A = np.asarray(env['disruption_areas'], float); up = np.asarray(env['upper_bound_production'], float)
    out = {}
    for k in ('1 Month', '3 Months'):
        i = int(np.nonzero(up >= cfg.thresholds[k])[0][0])
        out[k] = float(np.log10(A[i]))
    return out


def main():
    ev = pd.read_csv(ROOT / 'results/historical_events_computed.csv')
    ev = ev[ev.crop_type == 'allgrain'].copy()
    ev['y0'] = ev.year_start.astype(int)
    ev['y1'] = pd.to_numeric(ev.year_end, errors='coerce').fillna(ONGOING_END).astype(int)
    ev['ongoing'] = ev.year_end.astype(str).str.contains('ongoing')
    viz = AgRichterScaleVisualizer(Config(crop_type='allgrain', root_dir=str(ROOT)), use_event_types=True)
    ev['cls'] = ev.event_type.map(viz._consolidate_event_type)
    styles = viz.event_type_styles
    cross = envelope_crossings()
    print(cross)

    fig, axes = plt.subplots(1, 3, figsize=(13, 5.6), sharey=True, gridspec_kw={'width_ratios': WIDTHS, 'wspace': 0.05})
    for ax, (lo, hi) in zip(axes, SEGMENTS):
        ax.set_xlim(lo, hi); ax.set_ylim(0.8, 7.0)
        for k, lab in (('1 Month', '1-month supply'), ('3 Months', '3-month supply')):
            ax.axhline(cross[k], color='#888888', lw=0.9, ls='--', zorder=0)
        texts = []
        sub = ev[(ev.y0 >= lo) & (ev.y0 <= hi)]
        for _, r in sub.iterrows():
            st = styles[r.cls]
            ax.plot([r.y0, r.y1], [r.magnitude_MD] * 2, color=st['color'], lw=3, alpha=0.45, solid_capstyle='round', zorder=1)
            if r.ongoing:
                ax.annotate('', xy=(r.y1 + 2, r.magnitude_MD), xytext=(r.y1, r.magnitude_MD),
                            arrowprops=dict(arrowstyle='->', color=st['color'], lw=1))
            ax.scatter(r.y0, r.magnitude_MD, marker=st['marker'], s=70 if st['marker'] != '*' else 140,
                       color=st['color'], edgecolor='white', linewidth=0.8, zorder=3)
            dx, dy, ha = LABEL_POS.get(r.event_name, (0, 8, 'left'))
            ax.annotate(r.display_name.replace('Great Famine ', 'Great Famine\n'), (r.y0, r.magnitude_MD), xytext=(dx, dy), textcoords='offset points',
                        fontsize=8.5, color='#222222', ha=ha, va='center')
        for s in ('top', 'right'): ax.spines[s].set_visible(False)
        if ax is not axes[0]:
            ax.spines['left'].set_visible(False); ax.tick_params(left=False)
    axes[0].set_xticks([1310, 1325]); axes[1].set_xticks([1780, 1820, 1860]); axes[2].set_xticks([1920, 1950, 1980, 2010])
    axes[2].text(1918, cross['1 Month'] - 0.06, f"upper envelope reaches 1-month supply (M$_D$ {cross['1 Month']:.1f})", fontsize=8, color='#666666', va='top')
    axes[2].text(1966, cross['3 Months'] + 0.05, f"upper envelope reaches\n3-month supply (M$_D$ {cross['3 Months']:.1f})", fontsize=8, color='#666666', va='bottom')
    # break marks
    for ax in axes[1:]:
        ax.plot([0, 0], [-0.02, 0.02], transform=ax.transAxes, color='k', lw=0.8, clip_on=False)
    axes[0].set_ylabel('$M_D$ = log$_{10}$ SPAM 2020 grain area in footprint (km$^2$)')
    fig.supxlabel('Year of event onset (bars span the event; axis broken at 1330 and 1885)', fontsize=11)
    handles = [mpl.lines.Line2D([0], [0], marker=v['marker'], color='w', markerfacecolor=v['color'], markersize=9, label=k)
               for k, v in styles.items() if k in set(ev.cls)]
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(ROOT / 'results/drafts/fig1_option_timeline.png', dpi=200, bbox_inches='tight', facecolor='white')
    print('saved')


if __name__ == '__main__':
    main()
