#!/usr/bin/env python3
"""Draft Figure 3, option A: map of national envelope width (location leverage).

Panel a: every country with >= 1,000 km2 of SPAM 2020 grain area, shaded by
upper / lower envelope production at a disruption of 10% of its grain area.
Panel b: normalised envelopes for three example countries, to show what the
number means. Reads results/drafts/country_envelope_metrics.csv.
"""
import logging, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, BoundaryNorm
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
EXAMPLES = [('Belarus', '#9ecae1'), ('Egypt', '#4292c6'), ('Pakistan', '#08306b')]


def main():
    m = pd.read_csv(ROOT / 'results/drafts/country_envelope_metrics.csv')
    world = gpd.read_file(shpreader.natural_earth('50m', 'cultural', 'admin_0_countries'))
    world = world[world['ADMIN'] != 'Antarctica']
    world.loc[world.ADMIN == 'Norway', 'FIPS_10'] = 'NO'
    world.loc[world.ADMIN == 'South Sudan', 'FIPS_10'] = 'OD'
    world.loc[world.ADMIN == 'Togo', 'FIPS_10'] = 'TO'
    world = world.merge(m[['fips0', 'width_10pct', 'country']], left_on='FIPS_10', right_on='fips0', how='left')
    miss = set(m.fips0) - set(world.FIPS_10)
    print('metrics rows not on map:', sorted(m[m.fips0.isin(miss)].country))

    fig = plt.figure(figsize=(12, 5.2))
    ax = fig.add_axes([0.0, 0.05, 0.66, 0.9], projection=ccrs.Robinson())
    ax.set_global(); ax.axis('off')
    bounds = [1, 1.5, 2, 3, 5, 8, 13, 20, 40]
    cmap = mpl.colors.ListedColormap(plt.get_cmap('Blues')(np.linspace(0.18, 1.0, len(bounds))))
    norm = BoundaryNorm(bounds, cmap.N, extend='max')
    nodata = world[world.width_10pct.isna()]
    has = world[world.width_10pct.notna()]
    ax.add_geometries(nodata.geometry, ccrs.PlateCarree(), facecolor='#eeeeee', edgecolor='white', linewidth=0.3)
    for geom, v in zip(has.geometry, has.width_10pct):
        ax.add_geometries([geom], ccrs.PlateCarree(), facecolor=cmap(norm(v)), edgecolor='white', linewidth=0.3)
    cax = fig.add_axes([0.1, 0.08, 0.46, 0.025])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation='horizontal', extend='max')
    cb.set_label('Envelope width: upper / lower production when 10% of national grain area is disrupted')
    ax.set_title('a  Location leverage of national grain production (SPAM 2020, all grains)', loc='left', fontsize=12)
    ax.text(0.0, 0.02, 'Grey: under 1,000 km$^2$ of grain or no SPAM country match', transform=ax.transAxes, fontsize=8, color='#555555')

    # Panel b: normalised envelopes, one small panel per example
    cfg = Config(crop_type='allgrain', root_dir=str(ROOT))
    gm = GridDataManager(cfg)
    prod, harv = gm.load_spam_data()
    for i, (name, col) in enumerate(EXAMPLES):
        bx = fig.add_axes([0.73, 0.66 - i * 0.29, 0.22, 0.22])
        p = prod[prod.ADM0_NAME == name]; h = harv.loc[p.index]
        env = HPEnvelopeCalculatorV2(Config(crop_type='allgrain', root_dir=str(ROOT))).calculate_hp_envelope(p, h)
        A = np.asarray(env['disruption_areas']); up = np.asarray(env['upper_bound_production']); lo = np.asarray(env['lower_bound_production'])
        a = A / A[-1] * 100; u = up / up[-1] * 100; l = lo / lo[-1] * 100
        w = float(m.loc[m.country == name, 'width_10pct'].iloc[0])
        bx.fill_between(a, l, u, color=cmap(norm(w)), alpha=0.9, linewidth=0)
        bx.plot(a, u, color='#08306b', lw=1.2); bx.plot(a, l, color='#08306b', lw=1.2)
        bx.axvline(10, color='#555555', lw=0.8, ls='--')
        bx.set_xlim(0, 100); bx.set_ylim(0, 100); bx.set_xticks([0, 10, 50, 100]); bx.set_yticks([0, 50, 100])
        bx.text(0.97, 0.06, f'{name}\nwidth {w:.1f}x', transform=bx.transAxes, ha='right', fontsize=9)
        for sp in ('top', 'right'): bx.spines[sp].set_visible(False)
        if i == 0:
            bx.set_title('b  Normalised envelopes', loc='left', fontsize=12)
        if i == 1:
            bx.set_ylabel('National grain production disrupted (%)')
        if i == 2:
            bx.set_xlabel('National grain area disrupted (%)')
        else:
            bx.set_xticklabels([])

    out = ROOT / 'results/drafts'
    fig.savefig(out / 'fig3_option_a_width_map.png', dpi=200, bbox_inches='tight', facecolor='white')
    print('saved')


if __name__ == '__main__':
    main()
