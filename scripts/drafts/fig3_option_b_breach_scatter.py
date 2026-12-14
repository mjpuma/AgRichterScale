#!/usr/bin/env python3
"""Draft Figure 3, option B: the magnitude that can breach each country's 3-month supply.

x: M_D of the country's whole grain area. y: M_D of the smallest disruption whose
upper-envelope production reaches the national 3-month threshold (global 3-month
supply x SPAM production share). Diagonals mark the share of national grain area.
Colour is envelope width at 10% of national area. Reads country_envelope_metrics.csv.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm

ROOT = Path(__file__).resolve().parents[2]
mpl.rcParams.update({'font.size': 11, 'axes.linewidth': 0.8})
LABEL = ['China', 'United States of America', 'India', 'Brazil', 'Russian Federation', 'France',
         'Egypt', 'Belarus', 'Pakistan', 'Ethiopia', 'Nigeria', 'Sudan', 'Mexico', 'South Africa', 'Ukraine']
SHORT = {'United States of America': 'USA', 'Russian Federation': 'Russia'}


def main():
    m = pd.read_csv(ROOT / 'results/drafts/country_envelope_metrics.csv')
    m = m[m.M_cross_3m.notna()]
    bounds = [1, 1.5, 2, 3, 5, 8, 13, 20, 40]
    cmap = mpl.colors.ListedColormap(plt.get_cmap('Blues')(np.linspace(0.18, 1.0, len(bounds))))
    norm = BoundaryNorm(bounds, cmap.N, extend='max')

    fig, ax = plt.subplots(figsize=(8, 5.5))
    uniform = (m.threshold_3m_kcal / m.production_kcal).iloc[0]  # 3-month supply / annual production
    ax.axhline(uniform * 100, color='#999999', lw=0.9, ls='--', zorder=0)
    ax.text(6.18, uniform * 100 + 0.3, f'uniform yields: {uniform:.1%} of area', fontsize=8.5, color='#666666', ha='right', va='bottom')
    size = 12 + 900 * np.sqrt(m.share_global / m.share_global.max())
    ax.scatter(m.M_national, m.frac_cross_3m * 100, s=size, color='#4292c6', alpha=0.85,
               edgecolor='white', linewidth=1.0, zorder=2)
    offsets = {'Russian Federation': (-45, 12), 'Pakistan': (-58, 6), 'Nigeria': (8, -10), 'United States of America': (-12, -16), 'India': (-30, -14), 'China': (-10, 20),
               'Egypt': (6, 2), 'Belarus': (6, -3), 'Ukraine': (6, 4), 'France': (-36, 6), 'Brazil': (8, -4)}
    for _, r in m[m.country.isin(LABEL)].iterrows():
        ax.annotate(SHORT.get(r.country, r.country), (r.M_national, r.frac_cross_3m * 100),
                    xytext=offsets.get(r.country, (6, -3)), textcoords='offset points', fontsize=9, color='#222222')
    ax.set_xlim(2.9, 6.2); ax.set_ylim(0, 25)
    ax.set_xlabel('$M_D$ of national grain area (log$_{10}$ km$^2$)')
    ax.set_ylabel('Share of national grain area whose loss\ncan reach the national 3-month supply (%)')
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    ax.text(2.95, 1.0, 'Marker area: share of global grain production. Lower = fewer, richer cells can breach the buffer.',
            fontsize=8, color='#555555')
    fig.savefig(ROOT / 'results/drafts/fig3_option_b_breach_scatter.png', dpi=200, bbox_inches='tight', facecolor='white')
    print('saved; uniform fraction', uniform)


if __name__ == '__main__':
    main()
