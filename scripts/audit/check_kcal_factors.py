#!/usr/bin/env python3
"""Check AgRichter's calorie factors against FoodNutritionDB, FAO Annex I and the MATLAB original,
and derive the all-grain factor.

1. Every factor in the vendored FoodNutritionDB model file (ancillary/foodnutritiondb/, pinned in pin.json)
   is traced to its FAO Food Balance Sheets Handbook (2001) Annex I row, or recomputed from its documented
   derivation (MapSPAM 'other cereals': unweighted mean of ten FAOSTAT items).
2. The MapSPAM factors are compared with the MATLAB original's table, ancillary/Nutrition_SPAMcrops.xls
   (needs xlrd; skipped with a note if it is missing).
3. The all-grain factor for USDA PSD Allgrain mass is derived as the SPAM 2020 mass-weighted mean of the
   USDA-basis factors, with SPAM paddy rice put on a milled basis (RICE_MILLING_RATE) and given the FAO
   milled factor. For comparison it also prints SPAM kcal (paddy factor) / SPAM milled-basis mass, which
   differs because FAO's paddy factor (280) implies a higher milled recovery (280/360 = 0.78) than 0.67.
   --write saves the derived factor to ancillary/derived/allgrain_kcal_factor.json, which constants.py reads.

Usage: python3 scripts/audit/check_kcal_factors.py [--write]
Needs the SPAM 2020 P_TA CSV (repository root or AGRICHTER_SPAM_ROOT). Writes results/kcal_factor_check.csv.

Provenance: Dec 2026 math recheck; FAO basis read from FoodNutritionDB since the second Dec 2026 batch.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

# Load kcal_factors by path: importing the agrichter package loads constants.py, which needs the derived
# file this script writes.
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location('kcal_factors', ROOT / 'agrichter' / 'core' / 'kcal_factors.py')
K = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(K)

SPAM_COLS = ['WHEA_A', 'RICE_A', 'MAIZ_A', 'BARL_A', 'MILL_A', 'PMIL_A', 'SORG_A', 'OCER_A']
USDA_KEY = {'WHEA_A': 'Wheat', 'RICE_A': 'Rice', 'MAIZ_A': 'Corn', 'BARL_A': 'Barley', 'MILL_A': 'Millet',
            'PMIL_A': 'Millet', 'SORG_A': 'Sorghum', 'OCER_A': None}   # OCER: SPAM factor (no USDA commodity)
XLS_ROW = {'WHEA': 'wheat', 'RICE': 'rice', 'MAIZ': 'maize', 'BARL': 'barley', 'PMIL': 'pearlmillet',
           'SMIL': 'smallmillet', 'SORG': 'sorghum', 'OCER': 'other cereals'}


def trace_to_annex(model, annex):
    kcal = {i['faostat_item_code']: i['kcal_per_100g'] for i in annex['items']}
    ok = True
    for section in ('spam_crops', 'usda_psd_commodities'):
        for name, f in model[section].items():
            vals = [kcal[c] for c in f['faostat_item_codes']]
            src = vals[0] if f['method'] == 'annex1_item' else sum(vals) / len(vals)
            good = abs(src - f['kcal_per_100g']) <= 0.5
            ok &= good
            print(f"  {section:22s} {name:10s} {f['kcal_per_100g']:6.1f}  Annex I {src:6.1f}  "
                  f"items {f['faostat_item_codes']}  {'ok' if good else 'MISMATCH'}")
    return ok


def matlab_table():
    try:
        import xlrd
    except ImportError:
        return None
    sh = xlrd.open_workbook(str(ROOT / 'ancillary' / 'Nutrition_SPAMcrops.xls')).sheet_by_index(0)
    return {sh.cell_value(r, 0): sh.cell_value(r, 1) for r in range(1, sh.nrows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--write', action='store_true', help='save the derived all-grain factor')
    args = ap.parse_args()
    pin = K.fndb_pin()
    model = K.model_factors()
    annex = K._load('fao_fbs_handbook_2001_annex1_cereals.json')
    print(f"FoodNutritionDB {pin['commit'][:7]} ({pin['retrieved']}); source: {annex['source']['title']} "
          f"({annex['source']['year']}), {annex['source']['url']}")
    ok = trace_to_annex(model, annex)

    xls = matlab_table()
    if xls is None:
        print('xlrd not installed: MATLAB table comparison skipped')
    else:
        for key, row in XLS_ROW.items():
            same = model['spam_crops'][key]['kcal_per_100g'] == xls[row]
            ok &= same
            print(f"  MATLAB {row:14s} {xls[row]:6.1f}  FoodNutritionDB {model['spam_crops'][key]['kcal_per_100g']:6.1f}"
                  f"  {'ok' if same else 'MISMATCH'}")

    spam_root = Path(os.environ.get('AGRICHTER_SPAM_ROOT', ROOT))
    p_ta = spam_root / 'spam2020V2r0_global_production' / 'spam2020V2r0_global_production' / 'spam2020V2r0_global_P_TA.csv'
    mt = pd.read_csv(p_ta, usecols=SPAM_COLS).sum()
    spam_k, usda_k, milling = K.spam_kcal_per_g(), K.usda_kcal_per_g(), K.rice_milling_rate()
    rows, kcal_spam, kcal_usda_basis, mass = [], 0.0, 0.0, 0.0
    for col in SPAM_COLS:
        m = mt[col] * (milling if col == 'RICE_A' else 1.0)       # USDA basis (rice milled)
        ku = usda_k[USDA_KEY[col]] if USDA_KEY[col] else spam_k[col]
        kcal_spam += mt[col] * spam_k[col]
        kcal_usda_basis += m * ku
        mass += m
        rows.append(dict(spam_column=col, spam_kcal_per_100g=spam_k[col] * 100, usda_basis_kcal_per_100g=ku * 100,
                         spam_2020_Mt=mt[col] / 1e6, usda_basis_Mt=m / 1e6))
    allgrain = kcal_usda_basis / mass
    alt = kcal_spam / mass
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print(f"\nSPAM all-grain {mass / 1e6:.1f} Mt (milled-rice basis, milling rate {milling})")
    print(f"All-grain kcal/g (USDA-basis factors, SPAM weights) = {allgrain:.4f}   <- used")
    print(f"SPAM kcal / milled-basis mass (comparison)          = {alt:.4f}")
    df.loc[len(df)] = dict(spam_column='ALLGRAIN', usda_basis_kcal_per_100g=round(allgrain * 100, 2),
                           usda_basis_Mt=mass / 1e6)
    Path('results').mkdir(exist_ok=True)
    df.to_csv('results/kcal_factor_check.csv', index=False)

    out = K.ALLGRAIN_FILE
    if args.write:
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps({
            'kcal_per_g': round(allgrain, 4),
            'definition': 'SPAM 2020 mass-weighted mean of the FoodNutritionDB USDA-basis factors over the '
                          'all-grain basket (rice: paddy mass x milling rate, FAO milled factor; other cereals: '
                          'MapSPAM factor). Converts USDA PSD Allgrain mass (milled-rice basis) to kcal.',
            'foodnutritiondb_commit': pin['commit'],
            'rice_milling_rate': milling,
            'spam_2020_usda_basis_Mt': {r['spam_column']: round(r['usda_basis_Mt'], 3) for r in rows},
            'written_by': 'scripts/audit/check_kcal_factors.py --write',
        }, indent=2) + '\n')
        print(f'Wrote {out}')
    elif out.exists():
        saved = json.loads(out.read_text())['kcal_per_g']
        same = abs(saved - allgrain) < 5e-5
        ok &= same
        print(f"Saved all-grain factor {saved}: {'ok' if same else 'STALE, rerun with --write'}")
    if not ok:
        sys.exit('A kcal factor does not match its source.')


if __name__ == '__main__':
    main()
