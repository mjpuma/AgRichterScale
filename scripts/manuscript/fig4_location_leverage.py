#!/usr/bin/env python3
"""Figure 4: location leverage. A world map of envelope width with nine normalised national envelopes.

Map: each country is coloured by its all-grain envelope width at 10% of national grain area (upper /
lower envelope production; results/country_envelope_metrics.csv). Wide envelopes mean that where a
disruption falls inside the country matters a great deal; narrow ones mean it hardly matters. Countries
with under 0.1% of world grain production keep their colour but carry white hatching, so that small
producers do not dominate the eye (set HATCH_SMALL = False to turn this off). Grey: no metric.
Insets: the national envelopes of eight example countries with both axes in percent of the national total
(grain area disrupted, production disrupted), the 1:1 line (uniform yields) dotted and 10% of area dashed;
the number at lower right is the width at 10%. Examples (chosen with Michael, 2026-12-15; South Africa and
Zimbabwe settled 2026-12-17): USA, France, Russia, China above the map and Brazil, Nigeria, South Africa,
Zimbabwe, India below, each row west to east so the leader lines do not cross.

South Africa: its published-input width (103x, the widest on the map) comes from SPAM 2020's provincial
allocation of maize (Mpumalanga and Limpopo maize at about 0.05 t/ha in every cell, Northern Cape at about
20 t/ha); see docs/review/south_africa/. The South Africa inset therefore also draws, dashed in orange, the
envelope with maize and wheat moved between provinces to the official Crop Estimates Committee shares
(ancillary/south_africa_official_provincial_production_v1.csv; national totals and mapped areas unchanged),
which is 9.9x. The map colour and Table S3 keep the published inputs.

Output: results/figure4_location_leverage.png, .svg and .pdf
(Overleaf: figures/figure4_location_leverage_2026-12-17b.png).
The example envelopes are cached in results/cache/fig4_example_envelopes.csv; pass --recompute to rebuild
them from SPAM 2020 (set AGRICHTER_SPAM_ROOT if SPAM is not under the repository root).
Borders: Natural Earth 1:50m admin-0 countries, downloaded by cartopy on first use and joined to SPAM on the
FIPS 10-4 country code.

Provenance: written in the Nov-Dec 2026 audit as scripts/drafts/fig3_refined.py (PR 22), rebuilding in code
the hand-finished Inkscape map of February 2026. Moved here and commented in the 2026-12-15 cleanup; the
drawing code is unchanged. The national envelopes are the Python port of Michael J. Puma's MATLAB AgRichter
code applied to each country.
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
logging.disable(logging.ERROR)
from agrichter.visualization import journal_style  # noqa: E402

journal_style.apply()

OUT = ROOT / 'results'
CACHE = OUT / 'cache' / 'fig4_example_envelopes.csv'
# (SPAM ADM0_NAME, label, anchor lon/lat for the leader line)
TOP = [
    ('United States of America', 'USA', (-98.0, 39.0)),
    ('France', 'France', (2.5, 46.6)),
    ('Russian Federation', 'Russia', (45.0, 53.0)),     # anchored in the grain belt, not the centroid
    ('China', 'China', (104.0, 34.0)),
]
BOTTOM = [
    ('Brazil', 'Brazil', (-51.0, -11.0)),
    ('Nigeria', 'Nigeria', (8.0, 9.5)),
    ('South Africa', 'South Africa', (26.0, -28.5)),
    ('Zimbabwe', 'Zimbabwe', (29.9, -19.0)),   # a regional neighbour at the width South Africa has once corrected
    ('India', 'India', (78.5, 21.0)),
]
EXAMPLES = TOP + BOTTOM
# South Africa with maize and wheat at official provincial shares (see the module docstring)
SA_NAME = 'South Africa'
SA_CORRECTED = 'South Africa (official provincial shares)'
SA_OFFICIAL = ROOT / 'ancillary' / 'south_africa_official_provincial_production_v1.csv'
SA_COLOR = '#d95f0e'
# Colour classes for envelope width (x); the top class is open-ended
BOUNDS = [1, 1.5, 2, 3, 5, 8, 13, 20, 40]
CMAP = mpl.colors.ListedColormap(plt.get_cmap('Blues')(np.linspace(0.18, 1.0, len(BOUNDS))))
NORM = BoundaryNorm(BOUNDS, CMAP.N, extend='max')
SMALL_SHARE = 0.001          # below 0.1% of world grain production: hatched
HATCH_SMALL = True
LINE = '#08306b'    # envelope bounds in the insets
GREY = '#e6e6e6'    # countries without a metric


def compute_envelopes():
    """National all-grain envelopes of the example countries, each normalised to percent of its own total
    area and production, written to CACHE and returned as a long table (country, area_pct, upper_pct,
    lower_pct)."""
    from agrichter.core.config import Config
    from agrichter.data.grid_manager import GridDataManager
    from agrichter.analysis.envelope_v2 import HPEnvelopeCalculatorV2
    cfg = Config(crop_type='allgrain', root_dir=str(ROOT))
    prod, harv = GridDataManager(cfg).load_spam_data()
    rows = []
    cases = [(name, prod[prod.ADM0_NAME == name]) for name, _, _ in EXAMPLES]
    cases.append((SA_CORRECTED, sa_official_shares(prod[prod.ADM0_NAME == SA_NAME])))
    for name, p in cases:   # p: the country's grid cells
        h = harv.loc[p.index]
        env = HPEnvelopeCalculatorV2(Config(crop_type='allgrain', root_dir=str(ROOT))).calculate_hp_envelope(p, h)
        A = np.asarray(env['disruption_areas'], float)
        up = np.asarray(env['upper_bound_production'], float)
        lo = np.asarray(env['lower_bound_production'], float)
        for a, u, l in zip(A / A[-1] * 100, up / up[-1] * 100, lo / lo[-1] * 100):
            rows.append((name, a, u, l))
    df = pd.DataFrame(rows, columns=['country', 'area_pct', 'upper_pct', 'lower_pct'])
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CACHE, index=False)
    return df


def sa_official_shares(p):
    """South Africa's SPAM production with maize and wheat moved between provinces to the official shares.

    Each cell's crop production is multiplied by (official provincial share / SPAM provincial share) and the
    crop is then rescaled to its SPAM national total, so national totals, harvested areas and the pattern
    within each province are unchanged. Official figures: Crop Estimates Committee, Abstract of Agricultural
    Statistics 2024, Tables 8 and 11 (maize 2018/19-2020/21, wheat 2019-2021 means), as compiled in the
    PNAS review audit (docs/review/south_africa/provinces.csv).
    """
    off = pd.read_csv(SA_OFFICIAL).set_index('ADM1_NAME')
    q = p.copy()
    prov = q.ADM1_NAME.astype(str)
    for col, off_col in (('MAIZ_A', 'maize_official_mean_t'), ('WHEA_A', 'wheat_official_mean_t')):
        spam = q.groupby(prov)[col].sum()
        factor = (off[off_col] / off[off_col].sum()) / (spam / spam.sum())
        f = factor.reindex(prov).fillna(1.0).values   # provinces without an official figure stay as they are
        q[col] = q[col].values * f * spam.sum() / (q[col].values * f).sum()
    return q


def width_at_10(env):
    """Envelope width (upper / lower production) at 10% of grain area, from a normalised envelope."""
    return float(np.interp(10, env.area_pct, env.upper_pct) / np.interp(10, env.area_pct, env.lower_pct))


def draw_map(fig, rect, m):
    """Draw the Robinson-projection width map in figure rectangle rect; return its axes."""
    world = gpd.read_file(shpreader.natural_earth('50m', 'cultural', 'admin_0_countries'))
    world = world[world['ADMIN'] != 'Antarctica'].copy()
    # Natural Earth's FIPS_10 field does not give SPAM's code for these three; set it so they join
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
    # black outline on the example countries
    ex_names = [e[0] for e in EXAMPLES]
    ex_fips = m.loc[m.country.isin(ex_names), 'fips0'].tolist()
    for geom in world.loc[world.FIPS_10.isin(ex_fips), 'geometry']:
        ax.add_geometries([geom], ccrs.PlateCarree(), facecolor='none', edgecolor='black', linewidth=1.1, zorder=5)
    return ax


def draw_example(ax, env, wv):
    """Draw one normalised national envelope, filled in the map colour of its width wv."""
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
    """Place a row of example insets at figure height y0 and join each to its anchor point on the map.

    top=True: the row above the map (no x tick labels; leader lines leave the inset's bottom edge).
    """
    n = len(row)
    w, h = 0.13, 0.16   # sized so five insets fit under the map
    xs = np.linspace(0.06, 0.86 - w, n)
    pc = ccrs.PlateCarree()._as_mpl_transform(ax_map)   # lon/lat -> map display coordinates
    for i, ((name, label, (lon, lat)), x) in enumerate(zip(row, xs)):
        ax = fig.add_axes([x, y0, w, h])
        wv = float(m.loc[m.country == name, 'width_10pct'].iloc[0])
        draw_example(ax, env[env.country == name], wv)
        ax.text(0.05, 0.95, label, transform=ax.transAxes, ha='left', va='top', fontsize=15, fontweight='bold',
                bbox=dict(boxstyle='square,pad=0.15', fc='white', ec='none', alpha=0.85))
        ax.text(0.95, 0.05, (f'{wv:.0f}x' if wv >= 20 else f'{wv:.1f}x'), transform=ax.transAxes, ha='right', va='bottom', fontsize=15,
                bbox=dict(boxstyle='square,pad=0.15', fc='white', ec='none', alpha=0.85))
        if name == SA_NAME:   # the official-shares envelope, dashed, with its width above the published one
            sa = env[env.country == SA_CORRECTED]
            ax.plot(sa.area_pct, sa.upper_pct, color=SA_COLOR, lw=1.6, ls='--')
            ax.plot(sa.area_pct, sa.lower_pct, color=SA_COLOR, lw=1.6, ls='--')
            ax.text(0.95, 0.20, f'{width_at_10(sa):.1f}x', color=SA_COLOR, transform=ax.transAxes, ha='right',
                    va='bottom', fontsize=15, bbox=dict(boxstyle='square,pad=0.15', fc='white', ec='none', alpha=0.85))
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
    """Draw Figure 4: the envelope-width map and the normalised country examples."""
    m = pd.read_csv(OUT / 'country_envelope_metrics.csv')
    # use the cached example envelopes unless asked to recompute or an example is missing from the cache
    env = pd.read_csv(CACHE) if CACHE.exists() else None
    needed = {e[0] for e in EXAMPLES} | {SA_CORRECTED}
    if '--recompute' in sys.argv or env is None or not needed <= set(env.country):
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
        fig.savefig(OUT / f'figure4_location_leverage.{ext}', dpi=300 if ext == 'png' else None, bbox_inches='tight', facecolor='white')
    print('saved', OUT / 'figure4_location_leverage.png')


if __name__ == '__main__':
    main()
