#!/usr/bin/env python3
"""Figure 1: global H-P (harvest-production) envelopes for all grains, wheat, maize and rice.

Each panel plots production disrupted (kcal, log scale) against magnitude M_D = log10(disrupted harvested
area, km2). The shaded band is the H-P envelope from SPAM 2020: its upper bound adds grid cells from the
highest yield down (the most production a disruption of that area could remove), its lower bound from the
lowest yield up. Horizontal lines are the 1-month and 3-month USDA PSD supply thresholds for the crop
(2019-2021 consumption). Markers are the historical event footprints from step0's event calculation, coloured
by driver class; they are 2020 exposure at loss fraction 1, not observed losses.

The large All grains panel names every event: small events (M_D < 4.6) beside their markers, the crowded
mid-size cluster (4.6 <= M_D < 5.8) by number with a key at lower right, and the largest events
(M_D >= 5.8) in a column with leader lines. The three crop panels below carry no names.

Output: results/figure1_hp_envelopes.png and .pdf (Overleaf: figures/figure1_hp_envelopes_2026-12-17.png).
The envelopes and events are cached in results/cache/fig1_envelopes.pkl; pass --recompute to rebuild them
(set AGRICHTER_SPAM_ROOT if SPAM is not under the repository root).

Provenance: the envelope algorithm is the Python port of Michael J. Puma's MATLAB AgRichter code (Oct 2025),
with the Jan-Jul 2026 fixes (unit conversions, FIPS mapping, per-crop kcal, float64 conservation). This
layout was written in the Nov-Dec 2026 audit as scripts/drafts/fig2_refined.py (PR 22; the "numbers" mode
chosen for the manuscript). The 2026-12-15 cleanup kept only that mode, dropped the unused zoom-inset and
slim variants, and moved the data steps into agrichter.workflow; the drawing code is otherwise unchanged.
"""
import logging
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from agrichter.visualization import journal_style  # noqa: E402

OUT = ROOT / 'results'
CACHE = OUT / 'cache' / 'fig1_envelopes.pkl'
# The Potato Famine is a potato failure; it is checked against the potato envelope in Fig. S7 and is left out of the
# grain figures (Michael, 2026-12-20). The main-text grain analysis therefore has 22 events.
NOT_GRAIN = {'PotatoFamine'}
CROPS = [('allgrain', 'All grains'), ('wheat', 'Wheat'), ('maize', 'Maize'), ('rice', 'Rice')]
NAVY, FILL = '#08306b', '#c6dbef'   # envelope bounds and band
# Config threshold key -> (legend label, colour, line style)
THRESH = {'1 Month': ('1-month supply', '#fdb863', ':'), '3 Months': ('3-month supply', '#e08214', '--')}
# Driver classes as in the event registry figures; compound is a hexagon as in Fig 4
STYLES = {
    'Climate & Weather': ('#1f77b4', 'o'),
    'Conflict & Policy': ('#d62728', 's'),
    'Pest & Disease': ('#2ca02c', 'D'),
    'Geophysical': ('#ff7f0e', '^'),
    'Compound/Other': ('#7f7f7f', 'h'),
}
# Short names for the larger events (otherwise the library's display_name is used)
SHORT = {'ChineseFamine1960': 'China 1959', 'ENSO2015_2016': 'El Niño 2015', 'Drought18761878': 'Great Drought 1876',
         'SovietFamine1921': 'Soviet 1921', 'PotatoFamine': 'Ireland 1845', 'GreatFamine': 'Great Famine 1315',
         'NoSummer': 'No Summer 1816', 'Laki1783': 'Laki 1783', 'MillenniumDrought': 'Australia 2000'}
# All grains: every event is named. Small events (M_D < 4.6) are labelled beside their markers (offsets in
# points); mid-size events are numbered; the largest (M_D >= 5.8) go in a column at lower right, ordered by
# M_D, so the leaders do not cross. The crop panels carry no names.
DIRECT = {'Solomon': (10, 5, 'left'), 'Vanuatu': (10, -6, 'left'), 'EastTimor': (8, -12, 'left'),
          'Liberia': (-8, 0, 'right'), 'Haiti': (-8, 12, 'right'), 'Yemen': (8, -14, 'left'),
          'SierraLeone': (10, -2, 'left'), 'Laos': (-8, 12, 'right'), 'NorthKorea1990s': (4, 12, 'left'),
          'Syria': (10, -4, 'left')}
SPLIT_LOW, SPLIT_HIGH = 4.6, 5.8
YLIM = (1e8, 3e16)
# log10 heights of the right-column labels (largest M_D first)
RIGHT_Y = [14.3, 13.6, 12.9]
# Number offsets (points) for the mid-size cluster, numbered in order of M_D
NUM_OFF = {'Ethiopia': (0, -11), 'Bangladesh': (-9, 0), 'MillenniumDrought': (0, -11), 'DustBowl': (-9, 2),
           'PotatoFamine': (2, -12), 'GreatFamine': (-4, 11), 'SahelDrought2010': (0, -11),
           'SovietFamine1921': (9, -2), 'NoSummer': (0, 12), 'ENSO2015_2016': (-1, 12)}


def consolidate(event_type):
    """Map a registry event_type to one of the five driver classes in STYLES (library rule)."""
    from agrichter.visualization.hp_envelope import HPEnvelopeVisualizer
    return HPEnvelopeVisualizer._consolidate_event_type(None, event_type)


def compute():
    """Compute the envelope, thresholds and event points for every crop and cache them.

    Returns {crop: dict(A=disrupted areas km2, up=upper bound kcal, lo=lower bound kcal,
    thr=thresholds kcal, ev=event table)}.
    """
    from agrichter.workflow import calculate_envelope, load_real_events
    logging.disable(logging.WARNING)
    out = {}
    for crop, _ in CROPS:
        env, cfg, gm = calculate_envelope(crop)
        ev = load_real_events(crop, cfg, gm)
        if 'harvest_area_km2' not in ev.columns:
            ev['harvest_area_km2'] = ev['harvest_area_loss_ha'] * 0.01
        ev['display_name'] = ev['event_name'].apply(cfg.get_event_label)
        out[crop] = dict(A=np.asarray(env['disruption_areas'], float),
                         up=np.asarray(env['upper_bound_production'], float),
                         lo=np.asarray(env['lower_bound_production'], float),
                         thr=dict(cfg.get_thresholds()),
                         ev=ev[['event_name', 'display_name', 'event_type', 'harvest_area_km2', 'production_loss_kcal']].copy())
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE, 'wb') as fh:
        pickle.dump(out, fh)
    return out


def panel(ax, crop, title, d):
    """Draw one crop panel: envelope band, threshold lines, event markers and (all grains only) names."""
    M = np.log10(d['A'])
    ax.fill_between(M, d['lo'], d['up'], color=FILL, lw=0, zorder=0)
    ax.plot(M, d['up'], color=NAVY, lw=1.8, zorder=1)
    ax.plot(M, d['lo'], color=NAVY, lw=1.8, zorder=1)
    for key, (lab, col, ls) in THRESH.items():
        y = d['thr'][key]
        ax.axhline(y, color=col, ls=ls, lw=2.0, zorder=0.5)
    ev = d['ev'].copy()
    ev['M'] = np.log10(ev.harvest_area_km2)
    ev['cls'] = ev.event_type.apply(consolidate)
    ev = ev[ev.production_loss_kcal > 0]   # events with no production of this crop are not plotted
    for cls, (col, mk) in STYLES.items():
        e = ev[ev.cls == cls]
        ax.scatter(e.M, e.production_loss_kcal, s=70 if mk != 'h' else 85, marker=mk, color=col,
                   edgecolor='#222222', linewidth=0.6, zorder=3)
    if crop == 'allgrain':
        box = dict(boxstyle='square,pad=0.1', fc='white', ec='none', alpha=0.85)
        lead = dict(arrowstyle='-', color='#777777', lw=0.7, shrinkA=2, shrinkB=4)
        # small events: name beside the marker
        for _, r in ev.iterrows():
            if r.event_name in DIRECT:
                dx, dy, ha = DIRECT[r.event_name]
                ax.annotate(SHORT.get(r.event_name, r.display_name), (r.M, r.production_loss_kcal), xytext=(dx, dy),
                            textcoords='offset points', fontsize=12, color='#222222', ha=ha, va='center', bbox=box, zorder=4)
        # mid-size cluster: numbers and a key
        mid = ev[(ev.M >= SPLIT_LOW) & (ev.M < SPLIT_HIGH)]
        number_cluster(ax, mid)
        # Right column, top to bottom by M: each leader leaves the label's left edge and runs up-left,
        # so it passes beside the labels above it; the top label (largest M) runs up-right.
        big = ev[ev.M >= SPLIT_HIGH].sort_values('M', ascending=False)
        for k, (_, r) in enumerate(big.iterrows()):
            name = SHORT.get(r.event_name, r.display_name)
            if k == 0:
                name = name.replace(' ', '\n', 1) if len(name) > 14 else name
            ax.annotate(name, (r.M, r.production_loss_kcal),
                        xytext=(6.13 if k == 0 else 6.05, 10 ** RIGHT_Y[k]), textcoords='data', fontsize=12, color='#222222',
                        ha='left', va='center', bbox=box, zorder=4,
                        arrowprops=dict(lead, relpos=(0.5, 1) if k == 0 else (0, 0.5)))
    ax.set_yscale('log')
    ax.set_xlim(1, 7)
    ax.set_ylim(*YLIM)
    ax.set_xticks(range(1, 8))
    ax.set_yticks([1e8, 1e10, 1e12, 1e14, 1e16])
    ax.minorticks_off()
    # panel title inside the axes: top left for all grains, bottom right for the small crop panels
    if crop == 'allgrain':
        ax.text(0.03, 0.96, title, transform=ax.transAxes, ha='left', va='top', fontsize=16, fontweight='bold')
    else:
        ax.text(0.96, 0.04, title, transform=ax.transAxes, ha='right', va='bottom', fontsize=16, fontweight='bold')


def number_cluster(ax, mid):
    """Number the crowded mid-size events by M_D and list the names in a small key at lower right."""
    mid = mid.sort_values('M')
    names = []
    for k, (_, r) in enumerate(mid.iterrows(), 1):
        dx, dy = NUM_OFF[r.event_name]
        ax.annotate(str(k), (r.M, r.production_loss_kcal), xytext=(dx, dy), textcoords='offset points',
                    fontsize=12, fontweight='bold', color='#222222', ha='center', va='center', zorder=4)
        names.append(f'{k}  {SHORT.get(r.event_name, r.display_name)}')
    # key in two columns
    half = (len(names) + 1) // 2
    for c, col in enumerate((names[:half], names[half:])):
        ax.text(0.535 + c * 0.225, 0.26, '\n'.join(col), transform=ax.transAxes, ha='left', va='top',
                fontsize=13, color='#222222', linespacing=1.45)


def main():
    """Draw Figure 1 from the cache (rebuilt with --recompute or when missing)."""
    d = compute() if ('--recompute' in sys.argv or not CACHE.exists()) else pickle.load(open(CACHE, 'rb'))
    for v in d.values():
        v['ev'] = v['ev'][~v['ev'].event_name.isin(NOT_GRAIN)]
    # Reset any style set while computing, then apply the journal style
    mpl.rcParams.update(mpl.rcParamsDefault)
    journal_style.apply()
    # one large All grains panel on top, three crop panels below
    fig = plt.figure(figsize=(9, 10))
    top = fig.add_axes([0.09, 0.485, 0.89, 0.495])
    bottom = [fig.add_axes([0.09 + i * 0.305, 0.155, 0.28, 0.265]) for i in range(3)]
    axes = [top] + bottom
    for ax, (crop, title) in zip(axes, CROPS):
        panel(ax, crop, title, d[crop])
    top.set_xlabel('Magnitude ($M_D$)')
    top.set_ylabel('Production disrupted (kcal)')
    for i, ax in enumerate(bottom):
        ax.set_xlabel('Magnitude ($M_D$)')
        ax.set_xticks([1, 3, 5, 7])
        if i == 0:
            ax.set_ylabel('Production disrupted (kcal)')
        else:
            ax.set_yticklabels([])
        ax.texts[-1].set_fontsize(14)   # the panel title is the last text added

    # The envelope and its bounds are described in the caption, not the legend
    # Only driver classes that appear in the figure (none is Pest & Disease once the Potato Famine is left out)
    present = {c for v in d.values() for c in v['ev'].event_type.apply(consolidate)}
    h = [mpl.lines.Line2D([0], [0], color=c, ls=ls, lw=2.0, label=lab) for lab, c, ls in THRESH.values()]
    h += [mpl.lines.Line2D([0], [0], marker=mk, color='w', markerfacecolor=c, markeredgecolor='#222222',
                           markeredgewidth=0.6, markersize=10, label=k) for k, (c, mk) in STYLES.items()
          if k in present]
    fig.legend(handles=h, loc='lower center', ncol=4, fontsize=13, frameon=False, bbox_to_anchor=(0.54, 0.02),
               columnspacing=1.8, handlelength=2.4)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'figure1_hp_envelopes.{ext}', dpi=300 if ext == 'png' else None, bbox_inches='tight', facecolor='white')
    print('saved', OUT / 'figure1_hp_envelopes.png')


if __name__ == '__main__':
    main()
