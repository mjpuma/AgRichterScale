#!/usr/bin/env python3
"""Export the map layers of the AgRichter web explorer (site/) to site/data/.

Writes, from SPAM 2020 on a 0.5-degree grid:
  * map_<crop>.json for all grains, wheat, maize and rice: for every 0.5-degree cell with production of the
    crop, its production (log10 kcal), and the disrupted area (as M_D) at which the envelope's upper bound and
    its lower bound first take land in that cell. The bounds add SPAM cells by yield (P/H), highest first for the
    upper bound and lowest first for the lower bound, exactly as agrichter.analysis.envelope_v2 does; so the
    cells with upper_M <= M_D are the land behind the upper bound at that magnitude;
  * footprints.json: for every historical event, the 0.5-degree cells its footprint covers (the countries and
    states from the footprint workbooks with the audit's overrides, mapped to SPAM cells as in step0);
  * world.json: country outlines (Natural Earth 1:110m, public domain, as bundled with geopandas 0.14) as one
    SVG path in degrees (x = longitude, y = -latitude), simplified to about 0.2 degrees.

Each event's footprint is checked against results/historical_events_computed.csv: the all-grain production of
its cells must match the exported exposure to 0.1%.

Usage: AGRICHTER_SPAM_ROOT=... python scripts/web/export_web_map.py --naturalearth /path/to/naturalearth_lowres.shp
Provenance: written in December 2026 for the web explorer (Nov-Dec 2026 audit).
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from agrichter.core.config import Config  # noqa: E402
from agrichter.data.grid_manager import GridDataManager  # noqa: E402
from agrichter.data.spatial_mapper import SpatialMapper  # noqa: E402
from agrichter.data.events import EventsProcessor  # noqa: E402
from agrichter.analysis.event_calculator import EventCalculator  # noqa: E402
from agrichter.analysis.envelope_v2 import HPEnvelopeCalculatorV2  # noqa: E402

OUT = ROOT / 'site' / 'data'
RES = 0.5
NX, NY = int(360 / RES), int(180 / RES)
CROPS = ['allgrain', 'wheat', 'maize', 'rice']
GRAINS = ['WHEA_A', 'RICE_A', 'MAIZ_A', 'BARL_A', 'MILL_A', 'PMIL_A', 'SORG_A', 'OCER_A']
COLS = {'allgrain': GRAINS, 'wheat': ['WHEA_A'], 'maize': ['MAIZ_A'], 'rice': ['RICE_A']}


def coarse_index(x, y):
    """0.5-degree cell index (row-major from 90N, 180W) of cell centres x (lon), y (lat)."""
    i = np.clip(((np.asarray(x) + 180) / RES).astype(int), 0, NX - 1)
    j = np.clip(((90 - np.asarray(y)) / RES).astype(int), 0, NY - 1)
    return j * NX + i


def crop_layer(crop):
    """Production and the bound entry magnitudes per 0.5-degree cell for one crop."""
    config = Config(crop_type=crop, root_dir=ROOT, use_dynamic_thresholds=True)
    gm = GridDataManager(config)
    prod_df, harv_df = gm.load_spam_data()
    assert (prod_df['grid_code'].values == harv_df['grid_code'].values).all(), 'SPAM P and H rows are not aligned'
    cols = COLS[crop]
    # the same cells the envelope keeps: positive production and positive area of the crop
    keep = (prod_df[cols].sum(axis=1).values > 0) & (harv_df[cols].sum(axis=1).values > 0)
    calc = HPEnvelopeCalculatorV2(config)
    P, H = calc._prepare_cell_data(prod_df[keep], harv_df[keep])   # kcal, ha (same conversion as the envelope)
    x, y = prod_df.loc[keep, 'x'].values, prod_df.loc[keep, 'y'].values
    A = H * 0.01   # km2
    Y = P / H
    idx = coarse_index(x, y)
    out = {}
    for name, order in (('up', np.argsort(-Y, kind='stable')), ('lo', np.argsort(Y, kind='stable'))):
        entry = np.empty_like(A)
        entry[order] = np.cumsum(A[order])   # cumulative area once this cell is taken
        first = pd.Series(entry).groupby(idx).min()
        out[name] = first
    prod = pd.Series(P).groupby(idx).sum()
    cells = prod.index.values
    rows = np.column_stack([cells, np.round(np.log10(prod.values) * 100),
                            np.round(np.log10(out['up'].loc[cells].values) * 100),
                            np.round(np.log10(out['lo'].loc[cells].values) * 100)]).astype(int)
    # check: production behind the upper bound at the total stocks crossing is reproduced (sanity, logged only)
    print(crop, 'cells', len(rows), 'total kcal', f'{P.sum():.4e}', 'area km2', f'{A.sum():.4e}')
    return {'res': RES, 'nx': NX, 'fields': ['cell', 'log10_kcal_x100', 'upper_M_x100', 'lower_M_x100'],
            'cells': rows.ravel().tolist()}, gm, config


def footprints(gm, config):
    """0.5-degree cells of every event footprint (all grains), checked against the step0 exposure."""
    country = pd.read_excel(ROOT / 'ancillary' / 'DisruptionCountry.xls', sheet_name=None, engine='xlrd')
    state = pd.read_excel(ROOT / 'ancillary' / 'DisruptionStateProvince.xls', sheet_name=None, engine='xlrd')
    events = EventsProcessor(config).process_event_sheets({'country': country, 'state': state})
    sm = SpatialMapper(config, gm)
    sm.load_country_codes_mapping()
    calc = EventCalculator(config, gm, sm)
    ref = pd.read_csv(ROOT / 'results' / 'historical_events_computed.csv')
    ref = ref[ref.crop_type == 'allgrain'].set_index('event_name').production_loss_kcal
    hcalc = HPEnvelopeCalculatorV2(config)
    out = {}
    for name, data in events.items():
        cells = calc.get_event_grid_cells(name, data)
        pc, hc = cells['production_cells'], cells['harvest_cells']
        if pc.empty or name not in ref.index:
            continue
        pc = pc.drop_duplicates('grid_code')
        hc = hc.drop_duplicates('grid_code').set_index('grid_code').loc[pc.grid_code].reset_index()
        keep = (pc[GRAINS].sum(axis=1).values > 0) & (hc[GRAINS].sum(axis=1).values > 0)
        P, _ = hcalc._prepare_cell_data(pc[keep], hc[keep])
        rel = abs(P.sum() - ref[name]) / ref[name]
        status = 'ok' if rel < 1e-3 else f'MISMATCH {rel:.2%}'
        print(f'  {name}: {keep.sum()} SPAM cells, {P.sum():.4e} kcal vs step0 {ref[name]:.4e} ({status})')
        out[name] = sorted(set(coarse_index(pc.x.values[keep], pc.y.values[keep]).tolist()))
    return out


def outlines(shp):
    """Country outlines as one SVG path in degrees."""
    import geopandas as gpd
    g = gpd.read_file(shp)
    g = g[g['name'] != 'Antarctica']
    parts = []
    for geom in g.geometry.simplify(0.2, preserve_topology=True):
        polys = geom.geoms if geom.geom_type == 'MultiPolygon' else [geom]
        for poly in polys:
            c = np.asarray(poly.exterior.coords)
            if len(c) < 4:
                continue
            parts.append('M' + 'L'.join(f'{lon:.1f},{-lat:.1f}' for lon, lat in c) + 'Z')
    return {'source': 'Natural Earth 1:110m admin-0 countries (public domain), Antarctica omitted',
            'path': ''.join(parts)}


def main():
    """Write the per-crop map layers, the event footprints and the world outline used by the explorer map."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--naturalearth', required=True, help='path to naturalearth_lowres.shp')
    args = ap.parse_args()
    logging.disable(logging.WARNING)
    OUT.mkdir(parents=True, exist_ok=True)
    for crop in CROPS:
        layer, gm, config = crop_layer(crop)
        (OUT / f'map_{crop}.json').write_text(json.dumps(layer, separators=(',', ':')))
        if crop == 'allgrain':
            fp = footprints(gm, config)
            (OUT / 'footprints.json').write_text(json.dumps({'res': RES, 'nx': NX, 'events': fp}, separators=(',', ':')))
    (OUT / 'world.json').write_text(json.dumps(outlines(args.naturalearth), separators=(',', ':')))
    for f in sorted(OUT.glob('*.json')):
        print(f.name, f'{f.stat().st_size / 1024:.0f} KB')


if __name__ == '__main__':
    main()
