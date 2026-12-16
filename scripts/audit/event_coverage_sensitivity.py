"""Partial add-back, keeping SPAM 2020 global thresholds fixed. Run from repo root."""
import math
import pandas as pd


def main():
    gaps = pd.read_csv('results/event_grid_coverage.csv')
    points = pd.read_csv('results/historical_events_computed.csv')
    ratios = pd.read_csv('results/figureS5_numbers.csv')
    ratios = ratios[(ratios.kind == 'event') & (ratios.severity == 1)].set_index('item')
    factors = pd.read_csv('results/kcal_factor_check.csv').set_index('column').kcal_per_g
    sources = pd.read_csv('ancillary/event_coverage_scenarios.csv')
    corn = sources.units == 'acre_bu'
    sources.loc[corn, 'area'] *= 0.40468564224
    sources.loc[corn, 'production'] *= 56 * 0.45359237 / 1000
    sources['kcal'] = sources.production * sources.crop.map(factors) * 1e6
    assert sources.kcal.notna().all()
    rows = []
    for event, group in gaps[gaps.crop == 'allgrain'].groupby('event'):
        additions = sources[sources.place.isin(group.place)]
        base = points[(points.event_name == event) & (points.crop_type == 'allgrain')].iloc[0]
        ratio = ratios.loc[event, 'ratio_3month']
        change = additions.kcal.sum() / base.production_loss_kcal
        delta = additions.area.sum() / 100
        rows.append(dict(event=event, gaps=len(group), locations_tested=additions.place.nunique(),
                         added_area_km2=delta, added_kcal=additions.kcal.sum(),
                         exposure_change_pct=100 * change if len(additions) else None,
                         delta_MD=math.log10(1 + delta / base.harvest_area_km2) if len(additions) else None,
                         ratio_3m=ratio, scenario_ratio_3m=ratio * (1 + change) if len(additions) else None,
                         tonnes_maize_equivalent_for_1pct=base.production_loss_kcal * .01 / (1e6 * factors.MAIZ_A)))
    pd.DataFrame(rows).to_csv('results/event_coverage_sensitivity.csv', index=False)


if __name__ == '__main__':
    main()
