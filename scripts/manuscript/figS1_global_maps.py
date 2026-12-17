#!/usr/bin/env python3
"""
Figure S1: Global Production and Harvest Area Maps (8 panels)

Generates publication-ready global maps showing production and harvest area
for wheat, maize, rice, and all grains combined.

Provenance: Python port (Dec 2025). Moved from scripts/ in the 2026-12-15 cleanup (now runnable from any
folder). Output: results/figureS1_global_maps.png (Overleaf: figures/figureS1_global_maps.png).
"""

import logging
import os
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib as mpl

# Add parent directory to path to allow importing from agrichter
# Repository root (scripts/manuscript/ is two levels down); work from there, because the output and
# input paths below (results/, ancillary/, USDAdata/) are relative to it.
REPO_ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO_ROOT_DIR))
os.chdir(REPO_ROOT_DIR)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger('figureS1')

import numpy as np
import pandas as pd
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from agrichter.core.config import Config
from agrichter.data.grid_manager import GridDataManager
from agrichter.visualization import journal_style


def main():
    """Draw Fig. S1: SPAM 2020 production and harvested-area maps for each crop basket, and log the totals."""
    journal_style.apply()
    fig, axes = plt.subplots(4, 2, figsize=(14, 15), subplot_kw=dict(projection=ccrs.Robinson()))
    fig.subplots_adjust(left=.015, right=.985, top=.96, bottom=.085, hspace=.09, wspace=.035)
    totals = []
    maps = []
    crops = [('allgrain', 'All grains'), ('wheat', 'Wheat'), ('maize', 'Maize'), ('rice', 'Rice')]
    for row, (key, label) in enumerate(crops):
        config = Config(crop_type=key, root_dir='.')
        gm = GridDataManager(config)
        prod, area = gm.load_spam_data()
        columns = gm._get_crop_column_names(config.get_crop_indices())
        record = dict(crop=key, cells=len(prod), columns=' '.join(columns))
        for col, (frame, unit, palette) in enumerate([(prod, 'tonnes', 'Blues'), (area, 'ha', 'YlOrBr')]):
            values = frame[columns].sum(axis=1).to_numpy(dtype=float)
            record[unit] = values.sum()
            ax = axes[row, col]
            ax.set_global()
            ax.add_feature(cfeature.LAND.with_scale('110m'), facecolor='#eeeeeb', zorder=0)
            ax.add_feature(cfeature.COASTLINE.with_scale('110m'), linewidth=.35, edgecolor='#666666', zorder=3)
            ax.spines['geo'].set_visible(False)
            # Paint larger values last. Keep every eligible cell, including the tails.
            order = np.argsort(values)
            points = ax.scatter(frame.x.to_numpy()[order], frame.y.to_numpy()[order],
                                c=values[order], transform=ccrs.PlateCarree(), s=.45, lw=0,
                                norm=mpl.colors.LogNorm(1, 100000, clip=True), cmap=palette,
                                rasterized=True)
            if row == 0:
                maps.append(points)
            if col == 0:
                ax.text(.01, .97, label, transform=ax.transAxes, weight='bold', va='top')
        totals.append(record)
    for col, title in enumerate(['Production (tonnes per cell)', 'Harvested area (ha per cell)']):
        bar = fig.colorbar(maps[col], cax=fig.add_axes([.08+.49*col, .055, .35, .012]),
                           orientation='horizontal', extend='both')
        bar.set_label(title)
        bar.minorticks_off()
    out = Path('results/figureS1_global_maps.png')
    fig.savefig(out, dpi=300, bbox_inches='tight', facecolor='white')
    pd.DataFrame(totals).to_csv(out.with_name('figureS1_totals.csv'), index=False)
    plt.close(fig)


if __name__ == '__main__':
    main()
