"""Audit step0's mapping warnings against unfiltered SPAM 2020. Run from repo root.

python scripts/manuscript/step0_event_points.py > step0.log 2>&1
python scripts/audit/event_grid_coverage.py step0.log /path/to/spam-root
"""
import os
SPAM_RELEASE = os.environ.get('AGRICHTER_SPAM_RELEASE', 'V2r2')  # as agrichter.core.energy
import ast
from pathlib import Path
import re
import sys

import pandas as pd


def warnings(log):
    """Parse the step0 log into (crop, event, key, place) for every country or subdivision that matched no grid cell."""
    found = set()
    events = set()
    for line in log.splitlines():
        if 'Applying global filter for crop type' in line:
            crop = line.split("'")[1]
        elif 'Processing event ' in line and '/23:' in line:
            event = line.split(': ')[-1]
            events.add((crop, event))
        elif 'Could not map country code' in line:
            found.add((crop, event, 'ADM0_NAME', re.search(r'\((.*?)\)', line)[1]))
        elif 'No grid cells found for FIPS:' in line:
            found.add((crop, event, 'FIPS0', line.split()[-1]))
        elif 'No ADM1_NAME match for states:' in line:
            for name in ast.literal_eval(line.split('states: ')[1]):
                found.add((crop, event, 'ADM1_NAME', name))
    if len(events) != 4 * 23:
        raise ValueError('Expected four complete 23-event runs')
    return sorted(found)


def raw(root, kind, columns):
    """Raw SPAM table (P or H) summed by country, FIPS0 and subdivision, before any production filter."""
    path, = root.glob(f'**/spam2020{SPAM_RELEASE}_global_{kind}_TA.csv')
    keys = ['ADM0_NAME', 'FIPS0', 'ADM1_NAME']
    frame = pd.read_csv(path, usecols=keys + columns, low_memory=False)
    return frame.groupby(keys, dropna=False)[columns].sum().reset_index()


def main(log, root):
    """Look up each unmatched place in the raw SPAM tables and record how much grain it holds there."""
    factors = pd.read_csv('results/kcal_factor_check.csv').set_index('column').kcal_per_g
    columns = list(factors.index[factors.index.str.endswith('_A')])
    prod, area = (raw(root, kind, columns) for kind in ['P', 'H'])
    rows = []
    places = pd.read_csv('ancillary/event_footprints_v1.csv')
    overrides = pd.read_csv('ancillary/event_footprint_overrides_v1.csv')
    countries_by_code = places.set_index('gdam_code').gdam_name_in_convert_table.to_dict()
    for crop, event, key, value in warnings(log.read_text()):
        cols = columns if crop == 'allgrain' else [dict(wheat='WHEA_A', maize='MAIZ_A', rice='RICE_A')[crop]]
        def select(frame):
            """Rows of the raw table that belong to the unmatched place (by FIPS0, or by country and first-part ADM1 name)."""
            if key != 'ADM1_NAME':
                return frame[frame[key] == value]
            countries = places.loc[(places.workbook_name == value) & (places.event_id == event),
                                    'gdam_name_in_convert_table'].unique()
            if not len(countries):
                codes = overrides.loc[(overrides.event_id == event) & (overrides.name == value), 'gdam_code']
                countries = [countries_by_code[code] for code in codes]
            if len(countries) != 1:
                raise ValueError(f'Cannot resolve country for {event}: {value}')
            return frame[frame.ADM0_NAME.isin(countries) &
                         frame.ADM1_NAME.str.split(' / ').str[0].eq(value)]
        p, h = select(prod), select(area)
        name = value if key != 'FIPS0' else pd.concat([p,h]).ADM0_NAME.iloc[0]
        level = 'subdivision' if key == 'ADM1_NAME' else 'country'
        rows.append(dict(event=event, crop=crop, level=level, place=name,
                         production_rows_present=not p.empty, area_rows_present=not h.empty,
                         raw_tonnes=round(p[cols].sum().sum(), 3), raw_ha=round(h[cols].sum().sum(), 3)))
    out = pd.DataFrame(rows)
    out.to_csv('results/event_grid_coverage.csv', index=False)
    print(out.groupby('crop').place.nunique())
    print(out[out.raw_tonnes.gt(0) | out.raw_ha.gt(0)].to_string(index=False))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
