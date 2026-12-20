#!/usr/bin/env python3
"""Figure S6: where the land behind the envelope bounds lies.

Two world maps (Robinson) of SPAM 2020 all-grain land at its native 5-arcminute grid:
  a) the land behind the upper bound at the magnitude where the upper bound first reaches world total stocks:
     the most productive cells (highest kcal per hectare) taken first until their harvested area is 10^M_D km^2;
  b) the land behind the lower bound at the magnitude where the lower bound reaches total stocks: the least
     productive cells taken first.
These are the two edges of the grey band in Figure 1. Grey shading in the background is all-grain production
(log scale). The cells are ranked exactly as agrichter.analysis.envelope_v2 ranks them (yield P/H, stable sort),
so each map holds the production its bound plots at that magnitude; the script checks this.

Output: results/figureS6_productive_land.png / .pdf, and results/figureS6_numbers.csv (crossings, areas,
production, the five countries holding most of each highlighted area).

Provenance: written in the Dec 2026 math recheck from the web explorer's "Where the land is" map
(scripts/web/export_web_map.py), at Michael's request (2026-12-16).
"""
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import cartopy.crs as ccrs
import cartopy.feature as cfeature

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from agrichter.core.config import Config  # noqa: E402
from agrichter.data.grid_manager import GridDataManager  # noqa: E402
from agrichter.analysis.envelope_v2 import HPEnvelopeCalculatorV2  # noqa: E402
from agrichter.visualization import journal_style  # noqa: E402

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger('figS6')

GRAINS = ['WHEA_A', 'RICE_A', 'MAIZ_A', 'BARL_A', 'MILL_A', 'PMIL_A', 'SORG_A', 'OCER_A']
RES = 1 / 12   # SPAM 2020 grid, degrees
NX, NY = 4320, 2160
UPPER_COLOR, LOWER_COLOR = '#08306b', '#d94801'


def crossing(M, P, v):
    """M_D at which the increasing curve P(M) first reaches v (linear interpolation)."""
    i = int(np.argmax(P >= v))
    return float(np.interp(v, P[i - 1:i + 1], M[i - 1:i + 1]))


def main():
    """Draw Fig. S6 and write the land behind the upper and lower bounds where each reaches total stocks."""
    journal_style.apply()
    config = Config(crop_type='allgrain', root_dir='.', use_dynamic_thresholds=True)
    prod_df, harv_df = GridDataManager(config).load_spam_data()
    calc = HPEnvelopeCalculatorV2(config)
    env = calc.calculate_hp_envelope(prod_df, harv_df)
    stocks = config.thresholds['Total Stocks']
    M_up = crossing(np.log10(env['upper_bound_harvest']), env['upper_bound_production'], stocks)
    M_lo = crossing(np.log10(env['lower_bound_harvest']), env['lower_bound_production'], stocks)
    logger.info(f"Total stocks reached at M_D {M_up:.3f} (upper) and {M_lo:.3f} (lower)")

    keep = (prod_df[GRAINS].sum(axis=1).values > 0) & (harv_df[GRAINS].sum(axis=1).values > 0)
    P, H = calc._prepare_cell_data(prod_df[keep], harv_df[keep])   # kcal, ha: the envelope's own conversion
    P = np.asarray(P, dtype=float)   # double precision for the cumulative sums (PNAS review, Dec 2026)
    A = np.asarray(H, dtype=float) * 0.01
    x, y = prod_df.loc[keep, 'x'].values, prod_df.loc[keep, 'y'].values
    country = prod_df.loc[keep, 'ADM0_NAME'].astype(str).values
    Y = P / H
    i = np.clip(((x + 180) / RES).astype(int), 0, NX - 1)
    j = np.clip(((90 - y) / RES).astype(int), 0, NY - 1)

    bg = np.full((NY, NX), np.nan)
    bg[j, i] = np.log10(P)
    rows, masks = [], {}
    for name, order, M in (('upper', np.argsort(-Y, kind='stable'), M_up), ('lower', np.argsort(Y, kind='stable'), M_lo)):
        # Exact crossing on the ranked cells, with the last cell taken fractionally, rather than the
        # sampled-envelope M_D (PNAS review, Dec 2026).
        target = np.interp(stocks, np.cumsum(P[order], dtype=float), np.cumsum(A[order], dtype=float))
        M = np.log10(target)
        cum = np.cumsum(A[order])
        take = order[cum - A[order] < target]   # cells taken, the last one partly
        frac_last = (target - (cum[len(take) - 1] - A[take[-1]])) / A[take[-1]]
        prod_taken = P[take].sum() - (1 - frac_last) * P[take[-1]]
        assert abs(prod_taken / stocks - 1) < 1e-8, f'{name}: map production {prod_taken:.4e} != stocks {stocks:.4e}'
        mask = np.zeros((NY, NX), bool)
        mask[j[take], i[take]] = True
        masks[name] = mask
        weights = A[take].copy()
        weights[-1] *= frac_last   # count only the part of the last cell that is taken
        top = pd.Series(weights, index=country[take]).groupby(level=0).sum().sort_values(ascending=False)
        rows.append(dict(bound=name, M_D=M, area_km2=target, share_world_area=target / A.sum(),
                         cells=len(take), production_kcal=prod_taken, share_world_production=prod_taken / P.sum(),
                         top_countries='; '.join(f'{c} {100 * a / target:.0f}%' for c, a in top.head(5).items())))
    numbers = pd.DataFrame(rows)
    numbers.to_csv('results/figureS6_numbers.csv', index=False)
    logger.info('\n' + numbers.to_string())

    fig = plt.figure(figsize=(12, 12.2))
    grey = ListedColormap(plt.cm.Greys(np.linspace(0.12, 0.55, 256)))
    vmin, vmax = np.nanpercentile(bg, [2, 99.5])
    panels = (('a', 'upper', UPPER_COLOR, 'Most productive land first'),
              ('b', 'lower', LOWER_COLOR, 'Least productive land first'))
    for k, (lab, name, color, title) in enumerate(panels):
        ax = fig.add_axes([0.02, 0.52 - 0.47 * k, 0.96, 0.43], projection=ccrs.Robinson())
        ax.set_global()
        ax.add_feature(cfeature.LAND.with_scale('110m'), facecolor='#f2f1ec', edgecolor='none', zorder=0)
        ext = [-180, 180, -90, 90]
        ax.imshow(np.ma.masked_invalid(bg), extent=ext, transform=ccrs.PlateCarree(), cmap=grey, vmin=vmin, vmax=vmax,
                  origin='upper', interpolation='nearest', regrid_shape=2400, zorder=1)
        hi = np.where(masks[name], 1.0, np.nan)
        ax.imshow(np.ma.masked_invalid(hi), extent=ext, transform=ccrs.PlateCarree(), cmap=ListedColormap([color]),
                  origin='upper', interpolation='nearest', regrid_shape=2400, zorder=2)
        ax.add_feature(cfeature.COASTLINE.with_scale('110m'), linewidth=0.35, edgecolor='#555555', zorder=3)
        ax.add_feature(cfeature.BORDERS.with_scale('110m'), linewidth=0.25, edgecolor='#888888', zorder=3)
        ax.set_extent([-180, 180, -58, 84], crs=ccrs.PlateCarree())
        ax.spines['geo'].set_linewidth(0.6)
        r = numbers.iloc[k]
        ax.set_title(f'{title}:  $M_D$ = {r.M_D:.1f},  {r.area_km2 / 1e6:.1f} million km$^2$', fontsize=17, loc='left', pad=8)
        ax.text(-0.005, 1.04, lab, transform=ax.transAxes, fontsize=22, fontweight='bold', ha='right', va='bottom')
    handles = [mpatches.Patch(color=UPPER_COLOR, label='Most productive land (a)'),
               mpatches.Patch(color=LOWER_COLOR, label='Least productive land (b)'),
               mpatches.Patch(color=plt.cm.Greys(0.45), label='Other grain land (darker = more production)')]
    fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=14, bbox_to_anchor=(0.5, 0.0))
    out = Path('results/figureS6_productive_land.png')
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(out.with_suffix('.pdf'), bbox_inches='tight', facecolor='white')
    logger.info(f'Saved {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
