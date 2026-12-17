#!/usr/bin/env python3
"""Step 0: compute the historical-event points that Figures 1, 2 and 4, Fig. S5 and Table S2 plot.

For each crop (all grains, wheat, maize, rice) and each event in the footprint workbooks, this sums the SPAM
2020 harvested area and production inside the event's countries and states. The magnitude is
M_D = log10(harvested area in km2). Every number is 2020 exposure at loss fraction 1: what the same footprint
would hold today if all of it were lost. None of them is an observed historical loss.

Output: results/historical_events_computed.csv, one row per (event, crop), with the event's driver class,
years and region joined from ancillary/food_disruptions.csv.

Provenance: this is the computation half of scripts/fig1_agrichter_scale.py (Python port, Jan 2026; CSV
export added Jan-Feb 2026; footprint fixes in the Nov-Dec 2026 audit, PRs 10, 19, 21 and 22). That script
also drew the original "AgRichter Scale" Figure 1, which the event timeline replaced in December 2026; the
cleanup of 2026-12-15 kept only the computation. The CSV is identical to the one the old script wrote.

Run from anywhere: python3 scripts/manuscript/step0_event_points.py
(set AGRICHTER_SPAM_ROOT if the SPAM 2020 folders are not in the repository root)
"""
import logging
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # the metadata path below and the USDA loaders are relative to the repository root

from agrichter.core.config import Config  # noqa: E402
from agrichter.data.grid_manager import GridDataManager  # noqa: E402
from agrichter.workflow import load_real_events  # noqa: E402

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger('step0_event_points')

CROPS = ['allgrain', 'wheat', 'maize', 'rice']
# Columns written to the CSV, in this order (those that exist)
COLUMN_ORDER = [
    'event_name', 'display_name', 'crop_type', 'magnitude_MD',
    'harvest_area_km2', 'production_loss_kcal', 'event_type',
    'year_start', 'year_end', 'region'
]


def main():
    """Compute the event points for the four crops and write results/historical_events_computed.csv."""
    results_dir = ROOT / 'results'
    results_dir.mkdir(exist_ok=True)
    all_events_for_export = []

    for crop in CROPS:
        # Thresholds are not used here, but the Config matches the one the figure scripts use
        config = Config(crop_type=crop, root_dir=ROOT, use_dynamic_thresholds=True)
        grid_manager = GridDataManager(config)
        grid_manager.load_spam_data()
        events_data = load_real_events(crop, config, grid_manager)
        if events_data.empty:
            # load_real_events logs an error and returns an empty table when any step fails. Skipping the
            # crop here would write a CSV without its rows and every figure would silently lose those
            # points, so stop instead (bug review, 2026-12-17).
            logger.error(f'No events were computed for {crop}; see the error above')
            return 1
        export_df = events_data.copy()
        export_df['crop_type'] = crop
        # Short publication label ("Dust Bowl 1930s" etc.) from the canonical EVENT_LABELS table
        export_df['display_name'] = export_df['event_name'].apply(config.get_event_label)
        if 'harvest_area_km2' not in export_df.columns:
            export_df['harvest_area_km2'] = export_df['harvest_area_loss_ha'] * 0.01  # 1 ha = 0.01 km2
        export_df = export_df.rename(columns={'magnitude': 'magnitude_MD'})
        all_events_for_export.append(export_df)

    if not all_events_for_export:
        logger.error('No events were computed; is SPAM 2020 in place?')
        return 1
    final_export_df = pd.concat(all_events_for_export, ignore_index=True)

    # Driver class (event_type), years and region come from the event metadata table, not from the
    # workbook calculation, so the computed event_type column is dropped before the merge.
    metadata_path = Path('ancillary/food_disruptions.csv')
    if metadata_path.exists():
        metadata_df = pd.read_csv(metadata_path)
        meta_cols = ['event_name', 'year_start', 'year_end', 'region', 'event_type']
        final_export_df = final_export_df.drop(columns=['event_type'], errors='ignore')
        final_export_df = pd.merge(final_export_df, metadata_df[meta_cols], on='event_name', how='left')

    final_export_df = final_export_df[[c for c in COLUMN_ORDER if c in final_export_df.columns]]
    csv_path = results_dir / 'historical_events_computed.csv'
    final_export_df.to_csv(csv_path, index=False)
    logger.info(f"Exported computed events to {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
