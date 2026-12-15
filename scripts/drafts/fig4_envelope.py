#!/usr/bin/env python3
"""Draft Figure 4 (redesign, option C finished): where the magnitude scale meets the global buffers.

Share of world grain production (log) against magnitude M_D, with the global all-grain H-P envelope,
the 1-month, 3-month and total-stocks lines, the historical footprints at full loss (2020 exposure),
and the observed annual global shortfalls 1960-2025 as a strip on the same share axis.
Marks on the axis give the M_D at which the upper and the lower envelope reach total stocks: between
them, location alone decides whether a disruption of that size exceeds world stocks.
Data as in scripts/drafts/fig4_options.py. Run from the repo root with AGRICHTER_SPAM_ROOT set if needed.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig4_options import data, OUT, TH_COL, TH_LS, NAVY, FILL, GAPC  # noqa: E402

LABEL = {'Drought18761878': (-10, 0, 'right'), 'ChineseFamine1960': (-10, 0, 'right'), 'Laki1783': (10, -2, 'left'),
         'NoSummer': (-10, 4, 'right'), 'ENSO2015_2016': (9, -10, 'left'), 'GreatFamine': (-14, 12, 'right'),
         'PotatoFamine': (-10, 0, 'right'), 'DustBowl': (-10, -2, 'right'), 'SovietFamine1921': (8, -12, 'left'),
         'SahelDrought2010': (9, -4, 'left'), 'Bangladesh': (-10, 2, 'right'), 'MillenniumDrought': (9, -6, 'left'),
         'Ethiopia': (9, -8, 'left')}
X0, X1, Y0, Y1 = 4.8, 7.0, 0.005, 1.0


def cross(M, P, v):
    i = np.searchsorted(P, v)
    return float(np.interp(v, P[i - 1:i + 1], M[i - 1:i + 1]))


def main():
    d = data()
    M, up = d['M_env'], d['up']
    lo_M, lo = d['lo_M'], d['lo']
    th = d['th']
    fig = plt.figure(figsize=(11, 7.4))
    ax = fig.add_axes([0.10, 0.13, 0.62, 0.82])
    ax2 = fig.add_axes([0.76, 0.13, 0.19, 0.82], sharey=ax)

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

    for k, v in th.items():
        for a in (ax, ax2):
            a.axhline(v, color=TH_COL[k], ls=TH_LS[k], lw=2.2, zorder=1)
        below = k == '3-month supply'
        ax.text(X0 + 0.03, v * (0.93 if below else 1.07), k, color=TH_COL[k], fontsize=15,
                va='top' if below else 'bottom')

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

    styles = d['styles']
    handles = [mpl.lines.Line2D([0], [0], marker=v['marker'], color='w', markerfacecolor=v['color'],
                                markeredgecolor='#222222', markersize=11, label=k)
               for k, v in styles.items() if k in set(ev.cls)]
    handles.append(mpl.lines.Line2D([0], [0], marker='o', color='w', markerfacecolor='white', markeredgecolor='#222222',
                                    markersize=10, label='Observed annual shortfall'))
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.51, 0.045), ncol=3, frameon=False, fontsize=13.5)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'fig4_envelope.{ext}', dpi=300 if ext == 'png' else None, bbox_inches='tight', facecolor='white')
    print('upper/lower crossing of total stocks', round(m_up, 3), round(m_lo, 3),
          {k: round(cross(M, up, v), 3) for k, v in th.items()}, {k: round(cross(lo_M, lo, v), 3) for k, v in th.items()})
    print('area km2 at crossings', round(10 ** m_up), round(10 ** m_lo), 'world grain area km2', round(10 ** M.max()))


if __name__ == '__main__':
    main()
