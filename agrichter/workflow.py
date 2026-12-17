"""Shared steps used by more than one manuscript script.

Provenance
----------
These three functions were written during the Python port (Jan-Feb 2026) and lived inside figure scripts:
``load_real_events`` and ``calculate_envelope`` in ``scripts/fig2_hp_envelopes.py`` (an identical copy of
``load_real_events`` was in ``scripts/fig1_agrichter_scale.py``), and ``calculate_shocks`` in
``scripts/fig4_overhaul.py``. The December 2026 figure scripts imported them from those files, which tied the
final figures to scripts that otherwise drew superseded figures. The code cleanup of 2026-12-15 moved them
here, unchanged except for the logger name, so that ``scripts/manuscript/`` imports from the package only.

Data
----
* SPAM 2020 V2r0 gridded production and harvested area (via ``GridDataManager``).
* ``ancillary/DisruptionCountry.xls`` and ``ancillary/DisruptionStateProvince.xls``: the historical-event
  footprint workbooks (one sheet per event, listing affected countries and states). They come from the original
  MATLAB AgRichter work by Michael J. Puma; the Nov-Dec 2026 audit records their sources and corrections in
  ``docs/EVENT_FOOTPRINT_AUDIT.md``, ``docs/LAKI_FOOTPRINT_CHECK.md`` and ``docs/ENSO2015_FOOTPRINT_CHECK.md``.
* ``USDAdata/grains_world_usdapsd_*.csv``: USDA FAS PSD world grain production, consumption and ending
  stocks (see ``USDAdata/data_provenance.txt``).
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from agrichter.core.config import Config
from agrichter.data.grid_manager import GridDataManager
from agrichter.data.spatial_mapper import SpatialMapper
from agrichter.data.events import EventsProcessor
from agrichter.data.usda_wide import load_usda_wide
from agrichter.analysis.event_calculator import EventCalculator
from agrichter.analysis.envelope_v2 import HPEnvelopeCalculatorV2

logger = logging.getLogger(__name__)

# Repository root (the folder that holds agrichter/, ancillary/, USDAdata/ and the SPAM folders).
REPO_ROOT = Path(__file__).resolve().parent.parent


def load_real_events(crop: str, config: Config, grid_manager: GridDataManager):
    """Load and calculate real historical events.

    Reads the two event workbooks, parses every sheet into a country/state footprint
    (``EventsProcessor``), maps each footprint onto SPAM grid cells (``SpatialMapper``) and sums the
    harvested area and production inside it (``EventCalculator``). The result is one row per event with
    its disrupted harvested area, production in kcal and magnitude M_D. These are 2020 exposure at loss
    fraction 1 (the whole footprint counted as lost), not observed historical losses.

    ``grid_manager`` must already have SPAM loaded (``grid_manager.load_spam_data()``). Returns an empty
    DataFrame if the workbooks are missing or any step fails (the error is logged), which is the
    behaviour the figure scripts have always relied on.
    """
    logger.info(f"  Loading real historical events for {crop}...")
    try:
        country_file = REPO_ROOT / 'ancillary' / 'DisruptionCountry.xls'
        state_file = REPO_ROOT / 'ancillary' / 'DisruptionStateProvince.xls'
        if not country_file.exists() or not state_file.exists():
            return pd.DataFrame()
        # sheet_name=None reads every sheet: one sheet per historical event
        country_sheets = pd.read_excel(country_file, sheet_name=None, engine='xlrd')
        state_sheets = pd.read_excel(state_file, sheet_name=None, engine='xlrd')
        events_processor = EventsProcessor(config)
        raw_events_data = {'country': country_sheets, 'state': state_sheets}
        events_data = events_processor.process_event_sheets(raw_events_data)
        # The spatial mapper links workbook country/state codes to the SPAM FIPS and ADM1 codes
        spatial_mapper = SpatialMapper(config, grid_manager)
        spatial_mapper.load_country_codes_mapping()
        event_calculator = EventCalculator(config, grid_manager, spatial_mapper)
        events_df = event_calculator.calculate_all_events(events_data)
        return events_df
    except Exception as e:
        logger.error(f"  ❌ Failed to load real events: {e}")
        return pd.DataFrame()


def calculate_envelope(crop: str):
    """Calculate the global H-P envelope for one crop.

    Returns ``(envelope_data, config, grid_manager)``. ``envelope_data`` is the dictionary from
    ``HPEnvelopeCalculatorV2.calculate_hp_envelope`` (disrupted areas and the upper and lower production
    bounds); ``config`` carries the USDA-based thresholds (``use_dynamic_thresholds=True``); and
    ``grid_manager`` has SPAM loaded, ready for ``load_real_events``.
    """
    logger.info(f"  Calculating envelope for {crop}...")
    config = Config(crop_type=crop, root_dir=REPO_ROOT, use_dynamic_thresholds=True)
    grid_manager = GridDataManager(config)
    prod_df, harv_df = grid_manager.load_spam_data()
    calculator = HPEnvelopeCalculatorV2(config)
    envelope_data = calculator.calculate_hp_envelope(prod_df, harv_df)
    return envelope_data, config, grid_manager


def calculate_shocks():
    """Observed global grain shocks and the reference buffers, from USDA PSD.

    World Allgrain production (USDA PSD, 1960 onward) is detrended with a straight line; each year's shock is
    its fractional departure from that trend (negative = shortfall). The reference consumption and ending
    stocks are the 2019-2021 means, the same window as SPAM 2020.

    Returns a dict:
      sigma               standard deviation of the fractional shocks
      shocks              array of fractional shocks, one per year (sorted by year)
      current_trend_prod  trend production in the last year (USDA units: 1000 metric tons)
      avg_cons            mean 2019-2021 world Allgrain consumption (1000 MT)
      avg_stocks          mean 2019-2021 world Allgrain ending stocks (1000 MT)
    """
    # The USDA file of 14 July 2026 runs from 1960/61 to 2025/26 (the last year is a USDA estimate). sigma is the
    # population standard deviation (np.std, ddof=0) of the 66 fractional departures.
    prod_df = load_usda_wide("production")
    allgrain_prod = prod_df[(prod_df['Commodity'] == 'Allgrain') & (prod_df['Country'] == 'World')].sort_values('Year').copy()
    years, vals = allgrain_prod['Year'].values, allgrain_prod['Value'].values
    # Linear trend in production; shocks are relative to the trend value of the same year
    z = np.polyfit(years, vals, 1)
    p = np.poly1d(z)
    trend_vals = p(years)
    shocks_frac = (vals - trend_vals) / trend_vals

    cons_df, stock_df = load_usda_wide("consumption"), load_usda_wide("endingstocks")
    ref_years = [2019, 2020, 2021]

    def get_ref_val(df, commodity):
        """Mean World value of one USDA commodity over the 2019-2021 reference years (1000 MT)."""
        subset = df[(df['Commodity'] == commodity) & (df['Country'] == 'World') & (df['Year'].isin(ref_years))]
        return subset['Value'].mean()

    return {
        'sigma': np.std(shocks_frac),
        'shocks': shocks_frac,
        'current_trend_prod': trend_vals[-1],
        'avg_cons': get_ref_val(cons_df, 'Allgrain'),
        'avg_stocks': get_ref_val(stock_df, 'Allgrain')
    }
