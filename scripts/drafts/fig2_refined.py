#!/usr/bin/env python3
"""Draft Figure 2 (refined): global H-P envelopes for all grains, wheat, maize and rice.

Same data as scripts/fig2_hp_envelopes.py (imported from it): SPAM 2020 envelopes and the registry events
with the traced Laki footprint. Restyled to match the draft Figures 1, 3 and 4: journal type, navy bounds
on a light fill as in Fig 3, threshold names and colours as in Fig 4, driver markers as in Fig 1, and only four
anchor events named (Fig 1 names them all). Axis definitions go in the caption.

The envelopes and events are cached in results/drafts/fig2_cache.pkl; pass --recompute to rebuild them
(set AGRICHTER_SPAM_ROOT if SPAM is not under the repo root).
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
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.chdir(ROOT)
import classic_style  # noqa: E402

OUT = ROOT / 'results/drafts'
CACHE = OUT / 'fig2_cache.pkl'
CROPS = [('allgrain', 'All grains'), ('wheat', 'Wheat'), ('maize', 'Maize'), ('rice', 'Rice')]
NAVY, FILL = '#08306b', '#c6dbef'
THRESH = {'1 Month': ('1-month supply', '#fdb863', ':'), '3 Months': ('3-month supply', '#e08214', '--')}
# Driver classes as in the event registry figures; compound is a hexagon as in the draft Fig 1
STYLES = {
    'Climate & Weather': ('#1f77b4', 'o'),
    'Conflict & Policy': ('#d62728', 's'),
    'Pest & Disease': ('#2ca02c', 'D'),
    'Geophysical': ('#ff7f0e', '^'),
    'Compound/Other': ('#7f7f7f', 'h'),
}
SHORT = {'ChineseFamine1960': 'China 1959', 'ENSO2015_2016': 'El Niño 2015', 'Drought18761878': 'Great Drought 1876',
         'SovietFamine1921': 'Soviet 1921', 'PotatoFamine': 'Ireland 1845', 'GreatFamine': 'Great Famine 1315',
         'NoSummer': 'No Summer 1816', 'Laki1783': 'Laki 1783', 'MillenniumDrought': 'Australia 2000'}
# All grains: every event is named. Small events (M_D < 4.6) are labelled beside their markers (offsets in
# points); mid-size events go in a column at upper left, ordered by production; the largest (M_D >= 5.75) in a
# column at lower right, ordered by M_D, so the leaders do not cross. The crop panels carry no names.
DIRECT = {'Solomon': (10, 5, 'left'), 'Vanuatu': (10, -6, 'left'), 'EastTimor': (8, -12, 'left'),
          'Liberia': (-8, 0, 'right'), 'Haiti': (-8, 12, 'right'), 'Yemen': (8, -14, 'left'),
          'SierraLeone': (10, -2, 'left'), 'Laos': (-8, 12, 'right'), 'NorthKorea1990s': (4, 12, 'left'),
          'Syria': (10, -4, 'left')}
SPLIT_LOW, SPLIT_HIGH = 4.6, 5.75
YLIM = (1e8, 3e16)
# log10 heights of the right-column labels (largest M_D first)
RIGHT_Y = [14.3, 13.6, 12.9]
# Zoom inset for the crowded mid-size cluster (4.6 <= M_D < 5.75): data window and label offsets (points)
ZOOM_X, ZOOM_Y = (4.95, 5.85), (10 ** 13.8, 10 ** 15.25)
INSET_RECT = [0.555, 0.045, 0.425, 0.355]
INSET_RECT_SLIM = [0.60, 0.05, 0.38, 0.30]
MODE = next((a.split('=')[1] for a in sys.argv if a.startswith('--mode=')), 'inset')
# Numbered variant: number offsets (points) for the cluster, numbered by M_D
SUFFIX = '' if MODE == 'inset' else f'_{MODE}'
NUM_OFF = {'Ethiopia': (0, -11), 'Bangladesh': (-9, 0), 'MillenniumDrought': (0, -11), 'DustBowl': (-9, 2),
           'PotatoFamine': (2, -12), 'GreatFamine': (-4, 11), 'SahelDrought2010': (0, -11),
           'SovietFamine1921': (9, -2), 'NoSummer': (2, 14), 'ENSO2015_2016': (3, 11)}
INSET = {'Ethiopia': (8, -12, 'left'), 'MillenniumDrought': (9, 0, 'left'), 'Bangladesh': (9, 0, 'left'),
         'DustBowl': (0, -14, 'center'), 'PotatoFamine': (-10, 3, 'right'), 'GreatFamine': (9, 0, 'left'),
         'SovietFamine1921': (0, -14, 'center'), 'NoSummer': (-9, 0, 'right'), 'SahelDrought2010': (6, -14, 'left')}


def consolidate(event_type):
    from agrichter.visualization.hp_envelope import HPEnvelopeVisualizer
    return HPEnvelopeVisualizer._consolidate_event_type(None, event_type)


def compute():
    import fig2_hp_envelopes as F
    logging.disable(logging.WARNING)
    out = {}
    for crop, _ in CROPS:
        env, cfg, gm = F.calculate_envelope(crop)
        ev = F.load_real_events(crop, cfg, gm)
        if 'harvest_area_km2' not in ev.columns:
            ev['harvest_area_km2'] = ev['harvest_area_loss_ha'] * 0.01
        ev['display_name'] = ev['event_name'].apply(cfg.get_event_label)
        out[crop] = dict(A=np.asarray(env['disruption_areas'], float),
                         up=np.asarray(env['upper_bound_production'], float),
                         lo=np.asarray(env['lower_bound_production'], float),
                         thr=dict(cfg.get_thresholds()),
                         ev=ev[['event_name', 'display_name', 'event_type', 'harvest_area_km2', 'production_loss_kcal']].copy())
    with open(CACHE, 'wb') as fh:
        pickle.dump(out, fh)
    return out


def panel(ax, crop, title, d):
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
    ev = ev[ev.production_loss_kcal > 0]
    for cls, (col, mk) in STYLES.items():
        e = ev[ev.cls == cls]
        ax.scatter(e.M, e.production_loss_kcal, s=70 if mk != 'h' else 85, marker=mk, color=col,
                   edgecolor='#222222', linewidth=0.6, zorder=3)
    if crop == 'allgrain':
        box = dict(boxstyle='square,pad=0.1', fc='white', ec='none', alpha=0.85)
        lead = dict(arrowstyle='-', color='#777777', lw=0.7, shrinkA=2, shrinkB=4)
        for _, r in ev.iterrows():
            if r.event_name in DIRECT:
                dx, dy, ha = DIRECT[r.event_name]
                ax.annotate(SHORT.get(r.event_name, r.display_name), (r.M, r.production_loss_kcal), xytext=(dx, dy),
                            textcoords='offset points', fontsize=12, color='#222222', ha=ha, va='center', bbox=box, zorder=4)
        mid = ev[(ev.M >= SPLIT_LOW) & (ev.M < SPLIT_HIGH)]
        if MODE == 'numbers':
            number_cluster(ax, mid)
        else:
            zoom_inset(ax, d, mid, box, lead, slim=(MODE == 'slim'))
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
    half = (len(names) + 1) // 2
    for c, col in enumerate((names[:half], names[half:])):
        ax.text(0.535 + c * 0.225, 0.26, '\n'.join(col), transform=ax.transAxes, ha='left', va='top',
                fontsize=13, color='#222222', linespacing=1.45)


def zoom_inset(ax, d, mid, box, lead, slim=False):
    """Magnify the mid-size cluster in the empty lower right of the All grains panel and name each event."""
    rect = INSET_RECT_SLIM if slim else INSET_RECT
    ins = ax.inset_axes(rect)
    if not slim:
        M = np.log10(d['A'])
        ins.fill_between(M, d['lo'], d['up'], color=FILL, lw=0, zorder=0)
        ins.plot(M, d['up'], color=NAVY, lw=1.5, zorder=1)
        ins.plot(M, d['lo'], color=NAVY, lw=1.5, zorder=1)
        for key, (lab, col, ls) in THRESH.items():
            ins.axhline(d['thr'][key], color=col, ls=ls, lw=1.8, zorder=0.5)
    for cls, (col, mk) in STYLES.items():
        e = mid[mid.cls == cls]
        ins.scatter(e.M, e.production_loss_kcal, s=70 if mk != 'h' else 85, marker=mk, color=col,
                    edgecolor='#222222', linewidth=0.6, zorder=3)
    for _, r in mid.iterrows():
        dx, dy, ha = INSET[r.event_name]
        ins.annotate(SHORT.get(r.event_name, r.display_name), (r.M, r.production_loss_kcal), xytext=(dx, dy),
                     textcoords='offset points', fontsize=11, color='#222222', ha=ha, va='center', bbox=box,
                     zorder=4, arrowprops=None)
    ins.set_yscale('log')
    if slim:  # wider data margins so the names stay inside the smaller frame
        ins.set_xlim(4.80, 6.02)
        ins.set_ylim(10 ** 13.62, 10 ** 15.3)
    else:
        ins.set_xlim(*ZOOM_X)
        ins.set_ylim(*ZOOM_Y)
    if slim:
        ins.set_xticks([])
        ins.set_yticks([])
        ins.minorticks_off()
    else:
        ins.set_xticks([5.0, 5.25, 5.5, 5.75])
        ins.set_yticks([1e14, 1e15])
        ins.minorticks_off()
        ins.tick_params(labelsize=11, direction='in', length=3)
    ins.set_facecolor('white')
    for sp in ins.spines.values():
        sp.set_color('#888888' if slim else '#444444')
    # Outline the zoomed window and join it to the inset with one vertical line that clears the labels
    import matplotlib.patches as mpatches
    ax.add_patch(mpatches.Rectangle((ZOOM_X[0], ZOOM_Y[0]), ZOOM_X[1] - ZOOM_X[0], ZOOM_Y[1] - ZOOM_Y[0],
                                    fill=False, ec='#444444', lw=0.9, zorder=2.5))
    xm = 0.5 * (ZOOM_X[0] + ZOOM_X[1])
    y_top = 10 ** (np.log10(YLIM[0]) + (rect[1] + rect[3]) * np.ptp(np.log10(YLIM)))
    ax.plot([xm, xm], [ZOOM_Y[0], y_top], color='#444444', lw=0.9, zorder=2.5)


def _cross(a, b, c, d):
    def o(p, q, r):
        return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
    return o(a, b, c) * o(a, b, d) < 0 and o(c, d, a) * o(c, d, b) < 0


def uncrossed(df, x0, ys):
    """Assign label slots to events so that leader lines cross as little as possible."""
    import itertools
    rows = list(df.iterrows())
    pts = [(r.M, np.log10(r.production_loss_kcal)) for _, r in rows]
    best, best_n = None, None
    for perm in itertools.permutations(range(len(rows))):
        segs = [((x0, y), pts[i]) for y, i in zip(ys, perm)]
        n = sum(_cross(*segs[a], *segs[b]) for a in range(len(segs)) for b in range(a + 1, len(segs)))
        if best_n is None or n < best_n:
            best, best_n = perm, n
            if n == 0:
                break
    return [rows[i] for i in best]


def main():
    d = compute() if ('--recompute' in sys.argv or not CACHE.exists()) else pickle.load(open(CACHE, 'rb'))
    mpl.rcParams.update(mpl.rcParamsDefault)
    classic_style.apply()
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
        ax.texts[-1].set_fontsize(14)

    # The envelope and its bounds are described in the caption, not the legend
    h = [mpl.lines.Line2D([0], [0], color=c, ls=ls, lw=2.0, label=lab) for lab, c, ls in THRESH.values()]
    h += [mpl.lines.Line2D([0], [0], marker=mk, color='w', markerfacecolor=c, markeredgecolor='#222222',
                           markeredgewidth=0.6, markersize=10, label=k) for k, (c, mk) in STYLES.items()]
    fig.legend(handles=h, loc='lower center', ncol=4, fontsize=13, frameon=False, bbox_to_anchor=(0.54, 0.02),
               columnspacing=1.8, handlelength=2.4)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'fig2_refined{SUFFIX}.{ext}', dpi=300 if ext == 'png' else None, bbox_inches='tight', facecolor='white')
    print('saved', OUT / f'fig2_refined{SUFFIX}.png')


if __name__ == '__main__':
    main()
