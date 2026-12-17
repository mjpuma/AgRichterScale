#!/usr/bin/env python3
"""Vendor the FoodNutritionDB files AgRichter reads its calorie factors from, pinned to one commit.

AgRichter keeps no hand-typed conversion table. Its kcal factors come from FoodNutritionDB
(https://github.com/mjpuma/FoodNutritionDB), which traces each one to its original source (FAO, Food Balance
Sheets: A Handbook, 2001, Annex I). This script downloads the listed files at the given commit into
ancillary/foodnutritiondb/ and writes pin.json with the commit and each file's SHA-256.
agrichter/core/kcal_factors.py refuses to load a file whose hash does not match pin.json.

Usage: python3 scripts/data/fetch_foodnutritiondb.py --commit <sha>
Then rerun scripts/audit/check_kcal_factors.py --write (all-grain factor) and the manuscript scripts.

Provenance: Dec 2026, after Michael asked that the factors be read from FoodNutritionDB (FAO basis).
"""
import argparse
import datetime
import hashlib
import json
import urllib.request
from pathlib import Path

REPO = 'mjpuma/FoodNutritionDB'
FILES = [
    'reference_metadata/model_energy_factors_fao_v1.json',        # the factors AgRichter uses
    'reference_metadata/fao_fbs_handbook_2001_annex1_cereals.json',  # the FAO rows they come from
    'docs/reference/grain_equivalents.json',                      # paddy-to-milled mass factor
]
DEST = Path(__file__).resolve().parents[2] / 'ancillary' / 'foodnutritiondb'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--commit', required=True, help='full FoodNutritionDB commit SHA to pin')
    args = ap.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    pin = {'repository': f'https://github.com/{REPO}', 'commit': args.commit,
           'retrieved': datetime.date.today().isoformat(), 'files': {}}
    for path in FILES:
        url = f'https://raw.githubusercontent.com/{REPO}/{args.commit}/{path}'
        data = urllib.request.urlopen(url).read()
        json.loads(data)  # must parse
        (DEST / Path(path).name).write_bytes(data)
        pin['files'][Path(path).name] = {'source_path': path, 'sha256': hashlib.sha256(data).hexdigest()}
        print(f'{path}: {len(data)} bytes')
    (DEST / 'pin.json').write_text(json.dumps(pin, indent=2) + '\n')
    print(f'Pinned {REPO}@{args.commit[:7]} in {DEST}')


if __name__ == '__main__':
    main()
