#!/usr/bin/env python3
"""Draft Figure 3 (refined): envelope-width map with four normalised example envelopes and leader lines.

Map: envelope width (upper / lower production at 10% of national grain area), as in fig3_combined.py.
Countries with under 0.1% of world grain production keep their colour but carry white hatching, so small
producers do not dominate the eye (set HATCH_SMALL = False to turn this off).
Examples: six of the seven largest grain producers in SPAM 2020 (China, USA, India, Brazil, Russia, Ukraine),
Ethiopia (Africa's largest producer, and an event in the registry), and Pakistan (the widest envelope among
producers above 1% of world grain). Northern countries sit in a row above the map and
southern ones in a row below, each ordered west to east, so leader lines do not cross.

Reads results/drafts/country_envelope_metrics.csv (country_envelope_metrics.py).
The example envelopes are cached in results/drafts/fig3_example_envelopes.csv; pass --recompute to rebuild
them from SPAM 2020 (set AGRICHTER_SPAM_ROOT if SPAM is not under the repo root).
"""
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, to_rgba
from matplotlib.patches import ConnectionPatch
import cartopy.crs as ccrs
import cartopy.io.shapereader as shpreader
import geopandas as gpd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
logging.disable(logging.ERROR)
import classic_style

classic_style.apply()

OUT = ROOT / 'results/drafts'
CACHE = OUT / 'fig3_example_envelopes.csv'
# (SPAM ADM0_NAME, label, anchor lon/lat for the leader line)
TOP = [
    ('United States of America', 'USA', (-98.0, 39.0)),
    ('France', 'France', (2.5, 46.6)),
    ('Ukraine', 'Ukraine', (31.5, 49.0)),
    ('Russian Federation', 'Russia', (45.0, 53.0)),     # anchored in the grain belt, not the centroid
    ('China', 'China', (104.0, 34.0)),
]
BOTTOM = [
    ('Brazil', 'Brazil', (-51.0, -11.0)),
    ('Nigeria', 'Nigeria', (8.0, 9.5)),
    ('South Africa', 'South Africa', (26.0, -28.5)),
    ('Pakistan', 'Pakistan', (69.5, 30.0)),
    ('India', 'India', (78.5, 21.0)),
]
EXAMPLES = TOP + BOTTOM
BOUNDS = [1, 1.5, 2, 3, 5, 8, 13, 20, 40]
CMAP = mpl.colors.ListedColormap(plt.get_cmap('Blues')(np.linspace(0.18, 1.0, len(BOUNDS))))
NORM = BoundaryNorm(BOUNDS, CMAP.N, extend='max')
SMALL_SHARE = 0.001          # below 0.1% of world grain production: hatched
HATCH_SMALL = True
LINE = '#08306b'
GREY = '#e6e6e6'


def compute_envelopes():
    from agrichter.core.config import Config
    from agrichter.data.grid_manager import GridDataManager
    from agrichter.analysis.envelope_v2 import HPEnvelopeCalculatorV2
    cfg = Config(crop_type='allgrain', root_dir=str(ROOT))
    prod, harv = GridDataManager(cfg).load_spam_data()
    rows = []
    for name, _, _ in EXAMPLES:
        p = prod[prod.ADM0_NAME == name]
        h = harv.loc[p.index]
        env = HPEnvelopeCalculatorV2(Config(crop_type='allgrain', root_dir=str(ROOT))).calculate_hp_envelope(p, h)
        A = np.asarray(env['disruption_areas'], float)
        up = np.asarray(env['upper_bound_production'], float)
        lo = np.asarray(env['lower_bound_production'], float)
        for a, u, l in zip(A / A[-1] * 100, up / up[-1] * 100, lo / lo[-1] * 100):
            rows.append((name, a, u, l))
    df = pd.DataFrame(rows, columns=['country', 'area_pct', 'upper_pct', 'lower_pct'])
    df.to_csv(CACHE, index=False)
    return df


def draw_map(fig, rect, m):
    world = gpd.read_file(shpreader.natural_earth('50m', 'cultural', 'admin_0_countries'))
    world = world[world['ADMIN'] != 'Antarctica'].copy()
    for admin, code in (('Norway', 'NO'), ('South Sudan', 'OD'), ('Togo', 'TO')):
        world.loc[world.ADMIN == admin, 'FIPS_10'] = code
    world = world.merge(m[['fips0', 'width_10pct', 'share_global']], left_on='FIPS_10', right_on='fips0', how='left')
    ax = fig.add_axes(rect, projection=ccrs.Robinson())
    ax.set_global()
    ax.axis('off')
    for geom, w, s in zip(world.geometry, world.width_10pct, world.share_global):
        fc = GREY if pd.isna(w) else CMAP(NORM(w))
        ax.add_geometries([geom], ccrs.PlateCarree(), facecolor=fc, edgecolor='white', linewidth=0.3)
        if HATCH_SMALL and not pd.isna(w) and s < SMALL_SHARE:
            ax.add_geometries([geom], ccrs.PlateCarree(), facecolor='none', edgecolor='white', hatch='////',
                              linewidth=0)
    ex_names = [e[0] for e in EXAMPLES]
    ex_fips = m.loc[m.country.isin(ex_names), 'fips0'].tolist()
    for geom in world.loc[world.FIPS_10.isin(ex_fips), 'geometry']:
        ax.add_geometries([geom], ccrs.PlateCarree(), facecolor='none', edgecolor='black', linewidth=1.1, zorder=5)
    return ax


def draw_example(ax, env, wv):
    color = CMAP(NORM(wv))
    ax.fill_between(env.area_pct, env.lower_pct, env.upper_pct, color=color, linewidth=0)
    ax.plot(env.area_pct, env.upper_pct, color=LINE, lw=1.3)
    ax.plot(env.area_pct, env.lower_pct, color=LINE, lw=1.3)
    ax.plot([0, 100], [0, 100], color='#888888', lw=0.8, ls=':', zorder=0)
    ax.axvline(10, color='#333333', lw=0.9, ls='--')
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 10, 50, 100])
    ax.set_yticks([0, 50, 100])
    ax.set_aspect('equal')


def add_row(fig, ax_map, row, m, env, y0, top):
    n = len(row)
    w, h = 0.135, 0.165
    xs = np.linspace(0.05, 0.86 - w - 0.01, n)
    pc = ccrs.PlateCarree()._as_mpl_transform(ax_map)
    for i, ((name, label, (lon, lat)), x) in enumerate(zip(row, xs)):
        ax = fig.add_axes([x, y0, w, h])
        wv = float(m.loc[m.country == name, 'width_10pct'].iloc[0])
        draw_example(ax, env[env.country == name], wv)
        ax.text(0.05, 0.95, label, transform=ax.transAxes, ha='left', va='top', fontsize=14, fontweight='bold')
        ax.text(0.95, 0.05, (f'{wv:.0f}x' if wv >= 20 else f'{wv:.1f}x'), transform=ax.transAxes, ha='right', va='bottom', fontsize=14)
        ax.tick_params(labelsize=12)
        if i == 0:
            ax.set_ylabel('Production (%)', fontsize=14)
        else:
            ax.set_yticklabels([])
        if top:
            ax.set_xticklabels([])   # same axes as the row below; leader lines leave from the bottom edge
        else:
            ax.set_xlabel('Grain area (%)', fontsize=14)
        ax_map.plot(lon, lat, 'o', ms=4.5, color='black', transform=ccrs.PlateCarree(), zorder=6)
        con = ConnectionPatch(xyA=(lon, lat), coordsA=pc, xyB=(0.5, 0.0 if top else 1.0), coordsB=ax.transAxes,
                              color='#333333', lw=0.9, zorder=6)
        fig.add_artist(con)


def main():
    m = pd.read_csv(OUT / 'country_envelope_metrics.csv')
    env = pd.read_csv(CACHE) if CACHE.exists() else None
    if '--recompute' in sys.argv or env is None or not set(e[0] for e in EXAMPLES) <= set(env.country):
        env = compute_envelopes()

    fig = plt.figure(figsize=(13.0, 11.0))
    mpl.rcParams['hatch.linewidth'] = 0.6
    ax_map = draw_map(fig, [0.0, 0.25, 0.86, 0.52], m)

    cax = fig.add_axes([0.875, 0.31, 0.018, 0.40])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=NORM, cmap=CMAP), cax=cax, orientation='vertical', extend='max')
    cb.set_ticks(BOUNDS)
    cb.set_ticklabels([f'{b:g}' for b in BOUNDS])
    cb.set_label('Envelope width at 10% of grain area (x)')
    cb.ax.tick_params(labelsize=13, direction='out', right=True, left=False)
    cb.outline.set_linewidth(0.8)

    add_row(fig, ax_map, TOP, m, env, 0.785, top=True)
    add_row(fig, ax_map, BOTTOM, m, env, 0.115, top=False)


    for ext in ('png', 'svg', 'pdf'):
        fig.savefig(OUT / f'fig3_refined.{ext}', dpi=300 if ext == 'png' else None, bbox_inches='tight', facecolor='white')
    print('saved', OUT / 'fig3_refined.png')


if __name__ == '__main__':
    main()
