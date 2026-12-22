"""Partial add-back, keeping SPAM 2020 global thresholds fixed. Run from repo root."""
import math
import pandas as pd


def main():
    """Add the official statistics for places SPAM does not cover back to the event points and report the change."""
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
    extra = pd.read_csv('ancillary/event_coverage_extra.csv').set_index('place', verify_integrity=True)
    # Only the four land scenarios use an assumed yield. Do not impute
    # harvested area or recompute magnitude from these mixed land categories.
    assert extra.hectares.notna().equals(extra.basis.str.startswith('stress_'))
    extra['reported_kcal'] = (extra.wheat_t.fillna(0) * factors.WHEA_A
                              + extra.barley_t.fillna(0) * factors.BARL_A) * 1e6
    extra['stress_kcal'] = extra.hectares.fillna(0) * 10 * factors.MAIZ_A * 1e6
    assert not set(extra.index).intersection(sources.place)
    # Supplements exist for every gap; places no longer in any footprint (Singapore, since the Great Drought
    # was traced to sources) are ignored
    gap_places = set(gaps[gaps.crop == 'allgrain'].place)
    assert gap_places <= set(extra.index).union(sources.place)
    extra = extra.loc[extra.index.isin(gap_places)]
    rows, extended = [], []
    for event, group in gaps[gaps.crop == 'allgrain'].groupby('event'):
        additions = sources[sources.place.isin(group.place)]
        base = points[(points.event_name == event) & (points.crop_type == 'allgrain')].iloc[0]
        ratio = ratios.loc[event, 'ratio_3month']
        change = additions.kcal.sum() / base.production_loss_kcal
        more = extra.loc[extra.index.intersection(group.place)]
        additional = more.reported_kcal.sum() + more.stress_kcal.sum()
        combined = change + additional / base.production_loss_kcal
        extended.append(dict(event=event, locations=len(group), earlier_proxy_kcal=additions.kcal.sum(),
                             extra_reported_kcal=more.reported_kcal.sum(), stress_only_kcal=more.stress_kcal.sum(),
                             seven_only_pct=100 * additional / base.production_loss_kcal,
                             combined_pct=100 * combined, ratio_3m=ratio, combined_ratio_3m=ratio * (1 + combined)))
        delta = additions.area.sum() / 100
        rows.append(dict(event=event, gaps=len(group), locations_tested=additions.place.nunique(),
                         added_area_km2=delta, added_kcal=additions.kcal.sum(),
                         exposure_change_pct=100 * change if len(additions) else None,
                         delta_MD=math.log10(1 + delta / base.harvest_area_km2) if len(additions) else None,
                         ratio_3m=ratio, scenario_ratio_3m=ratio * (1 + change) if len(additions) else None,
                         tonnes_maize_equivalent_for_1pct=base.production_loss_kcal * .01 / (1e6 * factors.MAIZ_A)))
    pd.DataFrame(extended).to_csv("results/event_coverage_stress.csv", index=False)
    pd.DataFrame(rows).to_csv('results/event_coverage_sensitivity.csv', index=False)


if __name__ == '__main__':
    main()
