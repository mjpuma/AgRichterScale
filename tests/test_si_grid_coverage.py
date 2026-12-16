from pathlib import Path

import pandas as pd
import pytest

RESULTS = Path(__file__).resolve().parents[1] / 'results'


def test_map_columns_and_totals():
    maps = pd.read_csv(RESULTS / 'figureS1_totals.csv').set_index('crop')
    checks = pd.read_csv(RESULTS / 'tableS2_verification.csv', skiprows=1, nrows=4).set_index('Crop')
    grains = pd.read_csv(RESULTS / 'kcal_factor_check.csv').column
    assert set(maps.loc['allgrain', 'columns'].split()) == set(grains[grains.str.endswith('_A')])
    for key, col in [('rice', 'RICE_A'), ('wheat', 'WHEA_A'), ('maize', 'MAIZ_A')]:
        assert maps.loc[key, 'columns'] == col
    for key, row in maps.iterrows():
        check = checks.loc['All grains' if key == 'allgrain' else key.title()]
        assert row.ha / 1e5 == pytest.approx(check.Harvest_1000km2, rel=2e-6)
        rice = maps.loc['rice', 'tonnes'] if key in ('rice', 'allgrain') else 0
        assert (row.tonnes - .33 * rice) / 1e6 == pytest.approx(check.SPAM_P_Mt, rel=2e-6)


def test_coverage_report():
    gaps = pd.read_csv(RESULTS / 'event_grid_coverage.csv')
    assert not gaps.duplicated(['event', 'crop', 'place']).any()
    assert not gaps.raw_tonnes.gt(0).any(), 'Investigate positive production omitted by the mapper'
    cases = pd.read_csv(RESULTS / 'event_coverage_sensitivity.csv').set_index('event')
    counts = gaps[gaps.crop == 'allgrain'].groupby('event').size()
    assert cases.gaps.to_dict() == counts.to_dict()
    assert cases.scenario_ratio_3m.isna().equals(cases.locations_tested == 0)


def test_extended_coverage_scenarios():
    stress = pd.read_csv(RESULTS / 'event_coverage_stress.csv').set_index('event')
    old = pd.read_csv(RESULTS / 'event_coverage_sensitivity.csv').set_index('event')
    assert stress.locations.to_dict() == old.gaps.to_dict()
    assert stress.loc['NoSummer', 'extra_reported_kcal'] == pytest.approx(3946626000)
    assert stress.loc['Laki1783', 'seven_only_pct'] == 0
    assert (stress.combined_pct - old.exposure_change_pct.fillna(0)).to_numpy() == pytest.approx(
        stress.seven_only_pct.to_numpy())
    assert stress.ratio_3m.round(2).equals(stress.combined_ratio_3m.round(2))
