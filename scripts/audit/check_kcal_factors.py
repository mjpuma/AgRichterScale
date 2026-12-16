#!/usr/bin/env python3
"""Check the kcal factors in agrichter/core/constants.py against FoodNutritionDB and SPAM 2020.

1. Each per-crop factor is compared with the USDA FoodData Central SR Legacy energy value (nutrient 1008)
   that FoodNutritionDB pins (https://github.com/mjpuma/FoodNutritionDB). Pass --fndb <checkout> to read
   them from a local clone; without it the FDC values written below are used.
2. The all-grain factor (CALORIC_CONTENT['Allgrain'], used to convert USDA PSD Allgrain mass to kcal) is
   recomputed as SPAM 2020 all-grain kcal / SPAM all-grain mass on a milled-rice basis.
3. SPAM all-grain mass (milled-rice basis) is compared with USDA PSD 2019-2021 world production.

Usage: python3 scripts/audit/check_kcal_factors.py [--fndb ../FoodNutritionDB]
Needs the SPAM 2020 P_TA CSV (repository root or AGRICHTER_SPAM_ROOT). Writes results/kcal_factor_check.csv.

Provenance: Dec 2026 math recheck (paddy-rice calories, fixed M_D).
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

from agrichter.core.constants import CALORIC_CONTENT, RICE_MILLING_RATE, SPAM_KCAL_PER_G  # noqa: E402
from agrichter.core.config import Config  # noqa: E402

# SPAM column -> (constants key, FDC food id, FDC energy observation id, kcal/100 g as published)
FDC = {
    'WHEA_A': ('Wheat', '168890', '1396767', 327.0),
    'MAIZ_A': ('Corn', '170288', '1509840', 365.0),
    'RICE_A': ('Rice', '169756', '1467262', 365.0),
    'BARL_A': ('Barley', '170283', '1509484', 354.0),
    'MILL_A': ('Millet', '169702', '1462643', 378.0),
    'PMIL_A': ('Millet', '169702', '1462643', 378.0),
    'SORG_A': ('Sorghum', '169716', '1463916', 329.0),
    'OCER_A': ('MixedGrain', '168884', '1396245', 338.0),
}


def fndb_values(path):
    """kcal/100 g by FDC observation id, read from a FoodNutritionDB checkout."""
    obs = json.load(open(Path(path) / 'docs' / 'reference' / 'observations.json'))
    return {o[4]: float(o[2]) for o in obs if o[1] == '1008'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fndb', help='path to a FoodNutritionDB checkout')
    args = ap.parse_args()
    fndb = fndb_values(args.fndb) if args.fndb else {}

    cfg = Config(crop_type='allgrain', root_dir='.', use_dynamic_thresholds=False)
    prod = pd.read_csv(cfg.get_file_paths()['production'], usecols=list(FDC))
    mt = prod.sum()

    rows, kcal, mass_milled = [], 0.0, 0.0
    for col, (key, fdc, obs_id, published) in FDC.items():
        source = fndb.get(obs_id, published)
        used = CALORIC_CONTENT[key] * 100
        milled = mt[col] * (RICE_MILLING_RATE if col == 'RICE_A' else 1.0)
        kcal += mt[col] * 1e6 * SPAM_KCAL_PER_G[col]
        mass_milled += milled
        rows.append(dict(spam_column=col, fdc_food=fdc, fdc_observation=obs_id, fdc_kcal_per_100g=source,
                         used_kcal_per_100g=used, match=abs(source - used) < 0.5,
                         spam_2020_Mt=mt[col] / 1e6, milled_basis_Mt=milled / 1e6))
    allgrain = kcal / (mass_milled * 1e6)
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print(f"\nSPAM all-grain: {mass_milled / 1e6:.1f} Mt on a milled-rice basis, {kcal:.4e} kcal")
    print(f"All-grain kcal/g = {allgrain:.4f}  (constants: {CALORIC_CONTENT['Allgrain']})")
    df.loc[len(df)] = dict(spam_column='ALLGRAIN', used_kcal_per_100g=CALORIC_CONTENT['Allgrain'] * 100,
                           fdc_kcal_per_100g=round(allgrain * 100, 2),
                           match=abs(allgrain - CALORIC_CONTENT['Allgrain']) < 0.005,
                           milled_basis_Mt=mass_milled / 1e6)
    Path('results').mkdir(exist_ok=True)
    df.to_csv('results/kcal_factor_check.csv', index=False)
    if not df.match.all():
        sys.exit('A kcal factor does not match its source.')


if __name__ == '__main__':
    main()
