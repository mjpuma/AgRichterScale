#!/usr/bin/env python3
"""Draft Figure 1 replacement: the 23 plotted events on a timeline.

x: years of the event (bar from start to end, marker at the start year).
y: M_D of the all-grain footprint (SPAM 2020 harvested area at loss fraction 1),
from results/historical_events_computed.csv (Laki and El Niño 2015-16 on their traced footprints).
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import classic_style
classic_style.apply()
SEGMENTS = [(1305, 1330), (1775, 1885), (1915, 2026)]
WIDTHS = [1.0, 2.2, 4.4]
ONGOING_END = 2024
# label offsets in points (dx, dy, ha); default sits above-right of the onset marker
LABEL_POS = {
    'GreatFamine': (0, -44, 'center'), 'Laki1783': (8, 36, 'left'), 'NoSummer': (-6, 14, 'left'),
    'PotatoFamine': (12, -14, 'center'), 'Drought18761878': (-6, 14, 'right'),
    'SovietFamine1921': (-4, 14, 'left'), 'DustBowl': (-4, 14, 'left'), 'ChineseFamine1960': (-4, 14, 'left'),
    'Bangladesh': (-8, 12, 'right'), 'Ethiopia': (-8, -12, 'right'), 'MillenniumDrought': (-8, 8, 'right'),
    'SahelDrought2010': (-10, 4, 'right'), 'ENSO2015_2016': (-12, 30, 'right'),
    'Syria': (-8, 10, 'right'), 'NorthKorea1990s': (-10, 0, 'right'), 'SierraLeone': (-8, -12, 'right'),
    'Liberia': (-8, -12, 'right'), 'Laos': (-10, 0, 'right'), 'Yemen': (-8, 0, 'right'), 'Haiti': (0, -18, 'center'),
    'EastTimor': (-8, 0, 'right'), 'Solomon': (-8, -9, 'right'), 'Vanuatu': (-8, 9, 'right'),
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
    styles = {k: dict(v) for k, v in viz.event_type_styles.items()}
    styles['Compound/Other']['marker'] = 'h'   # the star was too small to read
    # Events plotted on a source-traced footprint also show their workbook catalogue footprint (open marker)
    alt = {}
    for event, path in (('Laki1783', 'results/laki_footprint_sensitivity.csv'),
                        ('ENSO2015_2016', 'results/enso2015_footprint_sensitivity.csv')):
        sens = pd.read_csv(ROOT / path)
        alt[event] = float(sens[(sens.crop == 'allgrain') & (sens.variant == 'workbook')].magnitude.iloc[0])
    cross = envelope_crossings()
    print(cross)

    fig, axes = plt.subplots(1, 3, figsize=(11, 6.5), sharey=True, gridspec_kw={'width_ratios': WIDTHS, 'wspace': 0.05})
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
            if r.event_name in alt:
                ax.plot([r.y0, r.y0], [r.magnitude_MD, alt[r.event_name]], color=st['color'], lw=1.5, zorder=2)
                ax.scatter(r.y0, alt[r.event_name], marker=st['marker'], s=110, facecolor='white',
                           edgecolor=st['color'], linewidth=1.5, zorder=3)
            ax.scatter(r.y0, r.magnitude_MD, marker=st['marker'], s=130 if st['marker'] == 'h' else 110,
                       color=st['color'], edgecolor='#222222', linewidth=0.6, zorder=3)
            dx, dy, ha = LABEL_POS.get(r.event_name, (0, 8, 'left'))
            ax.annotate(r.display_name.replace('Great Famine ', 'Great\nFamine\n'), (r.y0, r.magnitude_MD), xytext=(dx, dy), textcoords='offset points', color='#222222', ha=ha, va='center', fontsize=12, zorder=4,
                        bbox=dict(boxstyle='square,pad=0.05', facecolor='white', edgecolor='none'))
        if ax is not axes[0]:
            ax.tick_params(left=False)
        if ax is not axes[-1]:
            ax.tick_params(right=False)
    axes[0].set_xticks([1310, 1325]); axes[1].set_xticks([1780, 1820, 1860]); axes[2].set_xticks([1920, 1950, 1980, 2010])
    for k, lab in (('1 Month', '1-month\nsupply'), ('3 Months', '3-month\nsupply')):
        axes[2].text(SEGMENTS[-1][1] + 1.5, cross[k], lab, color='#333333', va='center', ha='left', fontsize=12, clip_on=False)
    # break marks
    axes[0].set_ylabel('Magnitude $M_D$')
    fig.supxlabel('Year of onset')
    handles = [mpl.lines.Line2D([0], [0], marker=v['marker'], color='w', markerfacecolor=v['color'], markeredgecolor='#222222',
                                markeredgewidth=0.6, markersize=11, label=k)
               for k, v in styles.items() if k in set(ev.cls)]
    handles.append(mpl.lines.Line2D([0], [0], marker='o', color='#555555', lw=1.5, markerfacecolor='white', markersize=10,
                                    label='Catalogue footprint (Laki, El Niño)'))
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03), fontsize=13)
    fig.savefig(ROOT / 'results/drafts/fig1_option_timeline.png', dpi=200, bbox_inches='tight', facecolor='white')
    print('saved')


if __name__ == '__main__':
    main()
