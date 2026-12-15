#!/usr/bin/env python3
"""Draft Figure 2 (refined): global H-P envelopes for all grains, wheat, maize and rice.

Same data as scripts/fig2_hp_envelopes.py (imported from it): SPAM 2020 envelopes and the registry events
with the traced Laki footprint. Restyled to match the draft Figures 1, 3 and 4: journal type, navy bounds
on a light fill as in Fig 3, threshold names and colours as in Fig 4, driver markers as in Fig 1, and fewer,
shorter event labels. Axis definitions go in the caption.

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
         'NoSummer': '1816', 'Laki1783': 'Laki 1783', 'MillenniumDrought': 'Australia 2000'}
# Events labelled per panel. Labels sit in two columns in the empty corners: events at M_D >= SPLIT to the
# lower right (ordered by M_D), the rest to the upper left (ordered by production), so leaders do not cross.
LABELS = {
    'allgrain': ['Drought18761878', 'ChineseFamine1960', 'ENSO2015_2016', 'Laki1783', 'NoSummer', 'SovietFamine1921',
                 'SahelDrought2010', 'GreatFamine', 'PotatoFamine', 'DustBowl', 'MillenniumDrought', 'Bangladesh',
                 'Ethiopia'],
    'wheat': ['Drought18761878', 'GreatFamine', 'SovietFamine1921', 'DustBowl', 'MillenniumDrought', 'Ethiopia'],
    'maize': ['ChineseFamine1960', 'ENSO2015_2016', 'GreatFamine', 'DustBowl', 'SahelDrought2010', 'Ethiopia'],
    'rice': ['Drought18761878', 'ChineseFamine1960', 'ENSO2015_2016', 'Bangladesh'],
}
SPLIT = 5.75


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
    lab = ev[ev.event_name.isin(LABELS[crop])].copy()
    lab['logP'] = np.log10(lab.production_loss_kcal)
    right = lab[lab.M >= SPLIT].sort_values('M', ascending=False)
    left = lab[lab.M < SPLIT].sort_values('logP', ascending=False)
    for group, x_txt, y0, ha in ((right, 5.6, 13.2, 'left'), (left, 1.15, 15.75, 'left')):
        for k, (_, r) in enumerate(group.iterrows()):
            y_txt = 10 ** (y0 - (0.62 if group is right else 0.44) * k)
            text = SHORT.get(r.event_name, r.display_name)
            if group is right and len(text) > 13:          # keep the right column inside the panel
                text = '\n'.join(text.rsplit(' ', 1))
            ax.annotate(text, (r.M, r.production_loss_kcal), xytext=(x_txt, y_txt),
                        textcoords='data', fontsize=12, color='#222222', ha=ha, va='center', zorder=4, linespacing=1.0,
                        bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none'), annotation_clip=False,
                        arrowprops=dict(arrowstyle='-', color='#777777', lw=0.7, shrinkA=2, shrinkB=4,
                                        relpos=(0, 0.5) if group is right else (1, 0.5)))

    ax.set_yscale('log')
    ax.set_xlim(1, 7)
    ax.set_ylim(1e8, 3e16)
    ax.set_xticks(range(1, 8))
    ax.set_yticks([1e8, 1e10, 1e12, 1e14, 1e16])
    ax.minorticks_off()
    ax.text(0.96, 0.04, title, transform=ax.transAxes, ha='right', va='bottom', fontsize=16, fontweight='bold')


def main():
    d = compute() if ('--recompute' in sys.argv or not CACHE.exists()) else pickle.load(open(CACHE, 'rb'))
    mpl.rcParams.update(mpl.rcParamsDefault)
    classic_style.apply()
    fig, axes = plt.subplots(2, 2, figsize=(12, 10.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.98, bottom=0.17, wspace=0.08, hspace=0.08)
    for ax, (crop, title) in zip(axes.flat, CROPS):
        panel(ax, crop, title, d[crop])
    for ax in axes[:, 0]:
        ax.set_zorder(2)   # right-column labels may run past the panel edge; keep them above the next panel
    for ax in axes[1]:
        ax.set_xlabel('Magnitude ($M_D$)')
    for ax in axes[:, 0]:
        ax.set_ylabel('Production disrupted (kcal)')

    h = [mpl.lines.Line2D([0], [0], color=NAVY, lw=1.8, label='Envelope bounds'),
         mpl.patches.Patch(color=FILL, label='Envelope')]
    h += [mpl.lines.Line2D([0], [0], color=c, ls=ls, lw=2.0, label=lab) for lab, c, ls in THRESH.values()]
    h += [mpl.lines.Line2D([0], [0], marker=mk, color='w', markerfacecolor=c, markeredgecolor='#222222',
                           markeredgewidth=0.6, markersize=10, label=k) for k, (c, mk) in STYLES.items()]
    fig.legend(handles=h, loc='lower center', ncol=3, fontsize=13, frameon=False, bbox_to_anchor=(0.54, 0.0),
               columnspacing=1.8, handlelength=2.4)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'fig2_refined.{ext}', dpi=300 if ext == 'png' else None, bbox_inches='tight', facecolor='white')
    print('saved', OUT / 'fig2_refined.png')


if __name__ == '__main__':
    main()
