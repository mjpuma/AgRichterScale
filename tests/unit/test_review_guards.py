"""Guards added in the 2026-12-17 bug review against failures that would otherwise be silent.

Each one turns a quiet wrong result into a stopped run: SPAM production and area rows that do not
describe the same cells, and a Config that would fall back to the legacy T1-T4 thresholds when the
USDA buffers cannot be read.
"""
import pandas as pd
import pytest

from agrichter.core.config import Config, ConfigError
from agrichter.data.spatial_mapper import ISO3_TO_FIPS_STATIC


def test_config_does_not_fall_back_to_static_thresholds(tmp_path, monkeypatch):
    # USDAdata/ is read relative to the working directory; from an empty folder it is missing
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('AGRICHTER_ALLOW_STATIC_THRESHOLDS', raising=False)
    with pytest.raises(ConfigError):
        Config(crop_type='allgrain', use_dynamic_thresholds=True)


def test_static_thresholds_still_available_on_request(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('AGRICHTER_ALLOW_STATIC_THRESHOLDS', '1')
    cfg = Config(crop_type='allgrain', use_dynamic_thresholds=True)
    assert set(cfg.thresholds) == {'T1', 'T2', 'T3', 'T4'}


def test_czechoslovakia_is_not_mapped_to_slovakia():
    assert 'CSK' not in ISO3_TO_FIPS_STATIC
    assert ISO3_TO_FIPS_STATIC['SVK'] == 'LO' and ISO3_TO_FIPS_STATIC['CZE'] == 'EZ'


def test_grid_tables_with_different_cell_order_are_refused(tmp_path, monkeypatch):
    from agrichter.data.grid_manager import GridDataManager

    cells = pd.DataFrame({'grid_code': [1, 2], 'x': [0.0, 1.0], 'y': [0.0, 1.0], 'FIPS0': ['US', 'US'],
                          'ADM0_NAME': ['A', 'A'], 'ADM1_NAME': ['a', 'a'], 'WHEA_A': [1.0, 2.0]})
    cells.to_csv(tmp_path / 'P.csv', index=False)
    cells.iloc[::-1].to_csv(tmp_path / 'H.csv', index=False)   # same cells, reversed rows
    cfg = Config(crop_type='wheat', root_dir='.', use_dynamic_thresholds=False)
    monkeypatch.setattr(cfg, 'get_file_paths',
                        lambda: {'production': tmp_path / 'P.csv', 'harvest_area': tmp_path / 'H.csv'})
    mgr = GridDataManager(cfg)
    monkeypatch.setattr(mgr, '_validate_data_structure', lambda: None)
    with pytest.raises(ValueError, match='grid_code order'):
        mgr.load_spam_data()
