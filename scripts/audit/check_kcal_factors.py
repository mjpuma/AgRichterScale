#!/usr/bin/env python3
"""Reconcile the pinned FoodNutritionDB model, MATLAB files and SPAM 2020.

With --fndb, also check both upstream JSON blobs and reconstruct all factors
from the Annex I transcription. Without it the packaged model is used offline.
"""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math
from pathlib import Path
import sys

import pandas as pd
import xlrd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from agrichter.core.config import Config
from agrichter.core.energy import (MODEL, MODEL_FILE, SOURCE_COMMIT, SPAM_MASS_MT,
                                   SPAM_KCAL_PER_G, allgrain_kcal_per_g, read_model)

ANNEX_BLOB = 'f1302bdb2835f778f10c248836d105d0ac10e3a7'


def verify_source(checkout):
    """Check that every factor in the pinned model reproduces from FAO Annex I (needs a FoodNutritionDB checkout)."""
    read_model(checkout / 'reference_metadata' / MODEL_FILE.name)
    raw = (checkout / MODEL['source_file']).read_bytes()
    if hashlib.sha1(b'blob %d\0' % len(raw) + raw).hexdigest() != ANNEX_BLOB:
        raise ValueError('Annex I transcription differs from pin')
    items = {r['faostat_item_code']: r['kcal_per_100g'] for r in json.loads(raw)['items']}
    for group in ('spam_crops', 'usda_psd_commodities'):
        for name, row in MODEL[group].items():
            values = [items[i] for i in row['faostat_item_codes']]
            mean = Decimal(sum(values)) / len(values)
            if mean.quantize(Decimal('1'), rounding=ROUND_HALF_UP) != row['kcal_per_100g']:
                raise ValueError(f'{name} does not reproduce from Annex I')
            if name == 'OCER':
                print(f'OCER: {sum(values)} / {len(values)} = {mean} -> {row["kcal_per_100g"]}')


def verify_legacy():
    """Check the model's SPAM crop codes and factors against the original MATLAB-era workbooks in ancillary/."""
    cross = xlrd.open_workbook(str(ROOT / 'ancillary/Foodcodes_SPAMtoFAOSTAT.xls')).sheet_by_index(0)
    table = xlrd.open_workbook(str(ROOT / 'ancillary/Nutrition_SPAMcrops.xls')).sheet_by_index(0)
    for key, row in MODEL['spam_crops'].items():
        col = cross.row_values(1).index(key.lower())
        codes = [int(x) for x in cross.col_values(col)[5:] if isinstance(x, float)]
        if codes != row['faostat_item_codes'] or table.cell_value(col, 1) != row['kcal_per_100g']:
            raise ValueError(f'MATLAB source mismatch for {key}')


def main():
    """Run the factor checks, confirm the SPAM 2020 masses, and write results/kcal_factor_check.csv."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fndb', type=Path, help=f'FoodNutritionDB checkout at {SOURCE_COMMIT}')
    args = parser.parse_args()
    if args.fndb:
        verify_source(args.fndb)
    verify_legacy()
    cfg = Config(crop_type='allgrain', root_dir=ROOT, use_dynamic_thresholds=False)
    mass = pd.read_csv(cfg.get_file_paths()['production'], usecols=list(SPAM_MASS_MT)).sum().to_dict()
    for col, expected in SPAM_MASS_MT.items():
        if not math.isclose(mass[col], expected, rel_tol=0, abs_tol=0.05):
            raise ValueError(f'SPAM 2020 production mismatch for {col}: {mass[col]} vs {expected}')
    with (ROOT / 'results/kcal_factor_check.csv').open('w', newline='') as handle:
        w = csv.writer(handle, lineterminator='\n')
        w.writerow(['column', 'FAOSTAT_codes', 'basis', 'kcal_per_g', 'SPAM_2020_tonnes', 'FoodNutritionDB'])
        for col in sorted(mass):
            row = MODEL['spam_crops']['SMIL' if col == 'MILL_A' else col[:-2]]
            w.writerow([col, ' '.join(map(str, row['faostat_item_codes'])), row.get('mass_basis', 'primary'),
                        SPAM_KCAL_PER_G[col], round(mass[col], 1), SOURCE_COMMIT])
        w.writerow(['Allgrain', '', 'PSD milled basis', allgrain_kcal_per_g(mass), '', SOURCE_COMMIT])
    print(f"Allgrain {allgrain_kcal_per_g(mass):.9f} kcal/g, FoodNutritionDB {SOURCE_COMMIT}")


if __name__ == '__main__':
    main()
