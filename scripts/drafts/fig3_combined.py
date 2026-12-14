#!/usr/bin/env python3
"""Draft Figure 3: national location leverage, combining options A and B.

a  Map of envelope width (upper / lower production at 10% of national grain area).
b  Normalised envelopes for three example countries.
c  Share of national grain area whose loss can reach the national 3-month supply.
Reads results/drafts/country_envelope_metrics.csv (country_envelope_metrics.py).
"""
import logging, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import cartopy.crs as ccrs
import cartopy.io.shapereader as shpreader
import geopandas as gpd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
logging.disable(logging.ERROR)
from agrichter.core.config import Config
from agrichter.data.grid_manager import GridDataManager
from agrichter.analysis.envelope_v2 import HPEnvelopeCalculatorV2

mpl.rcParams.update({'font.size': 11, 'axes.linewidth': 0.8})
EXAMPLES = ['Belarus', 'Egypt', 'Pakistan']
BOUNDS = [1, 1.5, 2, 3, 5, 8, 13, 20, 40]
CMAP = mpl.colors.ListedColormap(plt.get_cmap('Blues')(np.linspace(0.18, 1.0, len(BOUNDS))))
NORM = BoundaryNorm(BOUNDS, CMAP.N, extend='max')
LABEL = ['China', 'United States of America', 'India', 'Brazil', 'Russian Federation', 'France', 'Egypt',
         'Belarus', 'Pakistan', 'Ethiopia', 'Nigeria', 'Sudan', 'Mexico', 'South Africa', 'Ukraine']
SHORT = {'United States of America': 'USA', 'Russian Federation': 'Russia'}
OFFSETS = {'Russian Federation': (-45, 12), 'Pakistan': (-14, 14), 'Nigeria': (8, -10), 'United States of America': (-12, -16),
           'India': (-30, -14), 'China': (-10, 20), 'Egypt': (6, 2), 'Belarus': (6, -3), 'Ukraine': (6, 4),
           'France': (-36, 6), 'Brazil': (8, -4)}


def panel_map(fig, rect, m):
    world = gpd.read_file(shpreader.natural_earth('50m', 'cultural', 'admin_0_countries'))
    world = world[world['ADMIN'] != 'Antarctica'].copy()
    for admin, code in (('Norway', 'NO'), ('South Sudan', 'OD'), ('Togo', 'TO')):
        world.loc[world.ADMIN == admin, 'FIPS_10'] = code
    world = world.merge(m[['fips0', 'width_10pct']], left_on='FIPS_10', right_on='fips0', how='left')
    ax = fig.add_axes(rect, projection=ccrs.Robinson())
    ax.set_global(); ax.axis('off')
    for geom, v in zip(world.geometry, world.width_10pct):
        fc = '#eeeeee' if pd.isna(v) else CMAP(NORM(v))
        ax.add_geometries([geom], ccrs.PlateCarree(), facecolor=fc, edgecolor='white', linewidth=0.3)
    ax.set_title('a  Envelope width: location leverage of national grain production', loc='left', fontsize=12)
    return ax


def panel_examples(fig, x0, y_top, w, h, gap, m):
    cfg = Config(crop_type='allgrain', root_dir=str(ROOT))
    prod, harv = GridDataManager(cfg).load_spam_data()
    for i, name in enumerate(EXAMPLES):
        bx = fig.add_axes([x0, y_top - h - i * (h + gap), w, h])
        p = prod[prod.ADM0_NAME == name]; hh = harv.loc[p.index]
        env = HPEnvelopeCalculatorV2(Config(crop_type='allgrain', root_dir=str(ROOT))).calculate_hp_envelope(p, hh)
        A = np.asarray(env['disruption_areas']); up = np.asarray(env['upper_bound_production']); lo = np.asarray(env['lower_bound_production'])
        a, u, l = A / A[-1] * 100, up / up[-1] * 100, lo / lo[-1] * 100
        wv = float(m.loc[m.country == name, 'width_10pct'].iloc[0])
        bx.fill_between(a, l, u, color=CMAP(NORM(wv)), linewidth=0)
        bx.plot(a, u, color='#08306b', lw=1.1); bx.plot(a, l, color='#08306b', lw=1.1)
        bx.axvline(10, color='#555555', lw=0.8, ls='--')
        bx.set_xlim(0, 100); bx.set_ylim(0, 100); bx.set_xticks([0, 10, 50, 100]); bx.set_yticks([0, 50, 100])
        bx.tick_params(labelsize=9)
        bx.text(0.97, 0.06, f'{name}\n{wv:.1f}x', transform=bx.transAxes, ha='right', fontsize=9)
        for sp in ('top', 'right'): bx.spines[sp].set_visible(False)
        if i == 0: bx.set_title('b  Normalised envelopes', loc='left', fontsize=12)
        if i == 1: bx.set_ylabel('Production disrupted (%)', fontsize=10)
        if i == len(EXAMPLES) - 1: bx.set_xlabel('Grain area disrupted (%)', fontsize=10)
        else: bx.set_xticklabels([])


def panel_breach(fig, rect, m):
    ax = fig.add_axes(rect)
    m = m[m.frac_cross_3m.notna()]
    uniform = (m.threshold_3m_kcal / m.production_kcal).iloc[0]
    ax.axhline(uniform * 100, color='#999999', lw=0.9, ls='--', zorder=0)
    ax.text(6.18, uniform * 100 + 0.3, f'uniform yields: {uniform:.1%} of area', fontsize=8.5, color='#666666', ha='right', va='bottom')
    size = 12 + 700 * np.sqrt(m.share_global / m.share_global.max())
    ax.scatter(m.M_national, m.frac_cross_3m * 100, s=size, c=m.width_10pct, cmap=CMAP, norm=NORM,
               edgecolor='#08306b', linewidth=0.4, zorder=2)
    for _, r in m[m.country.isin(LABEL)].iterrows():
        ax.annotate(SHORT.get(r.country, r.country), (r.M_national, r.frac_cross_3m * 100),
                    xytext=OFFSETS.get(r.country, (6, -3)), textcoords='offset points', fontsize=9, color='#222222')
    ax.set_xlim(2.9, 6.2); ax.set_ylim(0, 25)
    ax.set_xlabel('$M_D$ of national grain area (log$_{10}$ km$^2$)')
    ax.set_ylabel('Share of national grain area whose\nloss can reach 3-month supply (%)')
    ax.set_title('c  How little of a country must fail to breach its 3-month supply (upper envelope)', loc='left', fontsize=12)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    ax.text(2.95, 1.0, 'Marker area: share of global grain production; colour: envelope width as in a',
            fontsize=8, color='#555555')
    return ax


def main():
    m = pd.read_csv(ROOT / 'results/drafts/country_envelope_metrics.csv')
    fig = plt.figure(figsize=(12, 9.5))
    panel_map(fig, [0.0, 0.50, 0.70, 0.46], m)
    cax = fig.add_axes([0.10, 0.52, 0.50, 0.015])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=NORM, cmap=CMAP), cax=cax, orientation='horizontal', extend='max')
    cb.set_label('Upper / lower envelope production when 10% of national grain area is disrupted\n(grey: under 1,000 km$^2$ of grain or no SPAM match)', fontsize=10)
    panel_examples(fig, 0.78, 0.93, 0.20, 0.12, 0.03, m)
    panel_breach(fig, [0.08, 0.05, 0.90, 0.33], m)
    out = ROOT / 'results/drafts'
    fig.savefig(out / 'fig3_combined.png', dpi=200, bbox_inches='tight', facecolor='white')
    fig.savefig(out / 'fig3_combined.svg', bbox_inches='tight', facecolor='white')
    print('saved')


if __name__ == '__main__':
    main()
