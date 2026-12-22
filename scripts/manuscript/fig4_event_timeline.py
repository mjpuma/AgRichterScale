#!/usr/bin/env python3
"""Figure 4: the 23 plotted historical events on a timeline of magnitude against year of onset.

x: years of each event (a bar from start to end year, a marker at the onset year; an arrow marks an
   event that is still ongoing). The axis is broken into three segments (1305-1330, 1775-1885, 1915-2026)
   whose widths are set by WIDTHS.
y: magnitude M_D = log10(all-grain SPAM 2020 harvested area of the footprint, km2), read from
   results/historical_events_computed.csv (step0_event_points.py).
Laki 1783, the Great Drought 1876-78 and El Nino 2015-16 are plotted on their source-traced footprints; an open
marker joined by a thin line shows each one's original workbook ("catalogue") footprint, read from the audit's
sensitivity tables results/{laki,great_drought,enso2015}_footprint_sensitivity.csv.
Dashed lines: the M_D at which the global all-grain upper envelope first reaches the 1-month and 3-month
USDA PSD Allgrain supply thresholds.
Markers follow the event driver classes (climate & weather, conflict & policy, pest & disease, geophysical,
compound/other). All values are 2020 exposure at loss fraction 1, not observed losses.

Output: results/figure4_event_timeline.png (Overleaf: figures/figure4_event_timeline_2026-12-17.png).

Provenance: written in the Nov-Dec 2026 audit as scripts/drafts/fig1_option_timeline.py (PR 22) and adopted
by Michael as Figure 4 on 2026-12-14. Moved here and commented in the 2026-12-15 cleanup; the drawing code is
unchanged. The envelope and the event-type styles come from the Python port of Michael's MATLAB AgRichter code.
"""
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
logging.disable(logging.ERROR)  # the library logs every step; the figure scripts stay quiet
from agrichter.core.config import Config  # noqa: E402
from agrichter.data.grid_manager import GridDataManager  # noqa: E402
from agrichter.analysis.envelope_v2 import HPEnvelopeCalculatorV2  # noqa: E402
from agrichter.visualization.agrichter_scale import AgRichterScaleVisualizer  # noqa: E402
from agrichter.visualization import journal_style  # noqa: E402

journal_style.apply()

OUT = ROOT / 'results' / 'figure4_event_timeline.png'
# Broken x axis: the three year ranges and their relative panel widths
SEGMENTS = [(1305, 1330), (1775, 1885), (1915, 2026)]
WIDTHS = [1.0, 2.2, 4.4]
ONGOING_END = 2024  # end year drawn for events whose year_end is "ongoing"
# Label offsets in points (dx, dy, horizontal alignment); the default sits above-right of the onset marker.
# Hand-placed so that no label overlaps a marker, a bar or a threshold line.
LABEL_POS = {
    'GreatFamine': (0, -44, 'center'), 'Laki1783': (8, 36, 'left'), 'NoSummer': (-6, 14, 'left'),
    'PotatoFamine': (12, -14, 'center'), 'Drought18761878': (-6, 36, 'right'),
    'SovietFamine1921': (-4, 14, 'left'), 'DustBowl': (-4, 14, 'left'), 'ChineseFamine1960': (-4, 14, 'left'),
    'Bangladesh': (-8, 12, 'right'), 'Ethiopia': (-8, -12, 'right'), 'MillenniumDrought': (-8, 8, 'right'),
    'SahelDrought2010': (-10, -6, 'right'), 'ENSO2015_2016': (-12, 30, 'right'),
    'Syria': (-8, 10, 'right'), 'NorthKorea1990s': (-10, 0, 'right'), 'SierraLeone': (-8, -12, 'right'),
    'Liberia': (-8, -12, 'right'), 'Laos': (-10, 0, 'right'), 'Yemen': (-8, 0, 'right'), 'Haiti': (0, -18, 'center'),
    'EastTimor': (-8, 0, 'right'), 'Solomon': (-8, -9, 'right'), 'Vanuatu': (-8, 9, 'right'),
}


# The Potato Famine is a potato failure; it is checked against the potato envelope in Fig. S7 and is left out of the
# grain figures (Michael, 2026-12-20). The main-text grain analysis therefore has 22 events.
NOT_GRAIN = {'PotatoFamine'}

def envelope_crossings():
    """Return {'1 Month': M_D, '3 Months': M_D}: where the global all-grain upper envelope first reaches
    each supply threshold (first envelope step at or above it, no interpolation).

    The envelope has 1,000 points spaced evenly in log10(area), so this step value lies at most about 0.007
    M_D above the interpolated crossing used in Fig. 2, Fig. S5 and the text (5.24 vs 5.235, 5.84 vs 5.839):
    invisible at the figure's scale. Noted in the 2026-12-17 bug review."""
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
    # --- events: all-grain rows only, with numeric start and end years
    """Draw Figure 4: each event's M_D against its onset year, with the 1-month and 3-month crossing lines."""
    ev = pd.read_csv(ROOT / 'results/historical_events_computed.csv')
    ev = ev[(ev.crop_type == 'allgrain') & ~ev.event_name.isin(NOT_GRAIN)].copy()
    ev['y0'] = ev.year_start.astype(int)
    ev['y1'] = pd.to_numeric(ev.year_end, errors='coerce').fillna(ONGOING_END).astype(int)
    ev['ongoing'] = ev.year_end.astype(str).str.contains('ongoing')
    # Driver classes and their colours/markers are shared with the library's AgRichter scale plot
    viz = AgRichterScaleVisualizer(Config(crop_type='allgrain', root_dir=str(ROOT)), use_event_types=True)
    ev['cls'] = ev.event_type.map(viz._consolidate_event_type)
    styles = {k: dict(v) for k, v in viz.event_type_styles.items()}
    styles['Compound/Other']['marker'] = 'h'   # the star was too small to read
    # Events plotted on a source-traced footprint also show their workbook catalogue footprint (open marker)
    alt = {}
    for event, path in (('Laki1783', 'results/laki_footprint_sensitivity.csv'),
                        ('Drought18761878', 'results/great_drought_footprint_sensitivity.csv'),
                        ('ENSO2015_2016', 'results/enso2015_footprint_sensitivity.csv')):
        sens = pd.read_csv(ROOT / path)
        alt[event] = float(sens[(sens.crop == 'allgrain') & (sens.variant == 'workbook')].magnitude.iloc[0])
    cross = envelope_crossings()
    print(cross)

    # --- one panel per year segment, sharing the M_D axis
    fig, axes = plt.subplots(1, 3, figsize=(11, 6.5), sharey=True, gridspec_kw={'width_ratios': WIDTHS, 'wspace': 0.05})
    for ax, (lo, hi) in zip(axes, SEGMENTS):
        ax.set_xlim(lo, hi); ax.set_ylim(0.8, 7.0)
        for k, lab in (('1 Month', '1-month supply'), ('3 Months', '3-month supply')):
            ax.axhline(cross[k], color='#888888', lw=0.9, ls='--', zorder=0)
        texts = []
        sub = ev[(ev.y0 >= lo) & (ev.y0 <= hi)]
        for _, r in sub.iterrows():
            st = styles[r.cls]
            # duration bar from onset to end year
            ax.plot([r.y0, r.y1], [r.magnitude_MD] * 2, color=st['color'], lw=3, alpha=0.45, solid_capstyle='round', zorder=1)
            if r.ongoing:
                ax.annotate('', xy=(r.y1 + 2, r.magnitude_MD), xytext=(r.y1, r.magnitude_MD),
                            arrowprops=dict(arrowstyle='->', color=st['color'], lw=1))
            if r.event_name in alt:
                # catalogue footprint: open marker joined to the traced one
                ax.plot([r.y0, r.y0], [r.magnitude_MD, alt[r.event_name]], color=st['color'], lw=1.5, zorder=2)
                ax.scatter(r.y0, alt[r.event_name], marker=st['marker'], s=110, facecolor='white',
                           edgecolor=st['color'], linewidth=1.5, zorder=3)
            ax.scatter(r.y0, r.magnitude_MD, marker=st['marker'], s=130 if st['marker'] == 'h' else 110,
                       color=st['color'], edgecolor='#222222', linewidth=0.6, zorder=3)
            dx, dy, ha = LABEL_POS.get(r.event_name, (0, 8, 'left'))
            # white box behind each label masks the threshold lines it crosses
            ax.annotate(r.display_name.replace('Great Famine ', 'Great\nFamine\n'), (r.y0, r.magnitude_MD), xytext=(dx, dy), textcoords='offset points', color='#222222', ha=ha, va='center', fontsize=12, zorder=4,
                        bbox=dict(boxstyle='square,pad=0.05', facecolor='white', edgecolor='none'))
        # inner panels carry no y ticks at the breaks
        if ax is not axes[0]:
            ax.tick_params(left=False)
        if ax is not axes[-1]:
            ax.tick_params(right=False)
    axes[0].set_xticks([1310, 1325]); axes[1].set_xticks([1780, 1820, 1860]); axes[2].set_xticks([1920, 1950, 1980, 2010])
    # threshold names at the right edge of the last panel
    for k, lab in (('1 Month', '1-month\nsupply'), ('3 Months', '3-month\nsupply')):
        axes[2].text(SEGMENTS[-1][1] + 1.5, cross[k], lab, color='#333333', va='center', ha='left', fontsize=12, clip_on=False)
    axes[0].set_ylabel('Magnitude $M_D$')
    fig.supxlabel('Year of onset')
    handles = [mpl.lines.Line2D([0], [0], marker=v['marker'], color='w', markerfacecolor=v['color'], markeredgecolor='#222222',
                                markeredgewidth=0.6, markersize=11, label=k)
               for k, v in styles.items() if k in set(ev.cls)]
    handles.append(mpl.lines.Line2D([0], [0], marker='o', color='#555555', lw=1.5, markerfacecolor='white', markersize=10,
                                    label='Catalogue footprint'))
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03), fontsize=13)
    fig.savefig(OUT, dpi=200, bbox_inches='tight', facecolor='white')
    print('saved', OUT)


if __name__ == '__main__':
    main()
