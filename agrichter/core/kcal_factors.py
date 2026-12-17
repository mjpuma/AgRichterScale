"""Calorie factors, read from FoodNutritionDB (pinned) instead of a hand-typed table.

Chain of provenance:
  FAO, Food Balance Sheets: A Handbook (2001), Annex I (kcal per 100 g as purchased)
    -> FoodNutritionDB reference_metadata/fao_fbs_handbook_2001_annex1_cereals.json (transcription, cited)
    -> FoodNutritionDB reference_metadata/model_energy_factors_fao_v1.json (factors for MapSPAM crops and
       USDA PSD commodities, each traced to an Annex I row or a documented derivation)
    -> ancillary/foodnutritiondb/ here, vendored at the commit in pin.json by
       scripts/data/fetch_foodnutritiondb.py; every file is checked against its SHA-256 on load.

The MapSPAM factors equal those of Michael J. Puma's MATLAB original (ancillary/Nutrition_SPAMcrops.xls).
MapSPAM rice is paddy mass and takes the FAO paddy factor (280 kcal/100 g) directly. USDA PSD rice is
milled and takes the FAO milled factor (360).

The all-grain factor that converts USDA PSD Allgrain mass to kcal is derived, not sourced: it is the
SPAM 2020 mass-weighted mean of the USDA-basis factors, written to ancillary/derived/allgrain_kcal_factor.json
by scripts/audit/check_kcal_factors.py --write.

Provenance: Dec 2026 (replaces the USDA FDC values typed into constants.py in PR 28).
"""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Dict

ANCILLARY = Path(__file__).resolve().parents[2] / 'ancillary'
FNDB_DIR = ANCILLARY / 'foodnutritiondb'
ALLGRAIN_FILE = ANCILLARY / 'derived' / 'allgrain_kcal_factor.json'

# SPAM 2020 column -> FoodNutritionDB MapSPAM crop key. SPAM 2020 calls small millet MILL (SPAM 2010 SMIL).
SPAM_COLUMNS = {'WHEA_A': 'WHEA', 'RICE_A': 'RICE', 'MAIZ_A': 'MAIZ', 'BARL_A': 'BARL',
                'PMIL_A': 'PMIL', 'MILL_A': 'SMIL', 'SMIL_A': 'SMIL', 'SORG_A': 'SORG', 'OCER_A': 'OCER'}


def _load(name: str) -> dict:
    """Load a vendored FoodNutritionDB file after checking it against pin.json."""
    pin = json.loads((FNDB_DIR / 'pin.json').read_text())
    data = (FNDB_DIR / name).read_bytes()
    want = pin['files'][name]['sha256']
    if hashlib.sha256(data).hexdigest() != want:
        raise ValueError(f'{name} does not match the FoodNutritionDB pin ({pin["commit"][:7]}); '
                         'rerun scripts/data/fetch_foodnutritiondb.py')
    return json.loads(data)


@lru_cache(maxsize=None)
def fndb_pin() -> dict:
    return json.loads((FNDB_DIR / 'pin.json').read_text())


@lru_cache(maxsize=None)
def model_factors() -> dict:
    return _load('model_energy_factors_fao_v1.json')


def spam_kcal_per_g() -> Dict[str, float]:
    """kcal per gram of SPAM harvested mass, by SPAM 2020 column (rice: paddy)."""
    crops = model_factors()['spam_crops']
    return {col: crops[key]['kcal_per_100g'] / 100.0 for col, key in SPAM_COLUMNS.items()}


def usda_kcal_per_g() -> Dict[str, float]:
    """kcal per gram of USDA PSD commodity mass (rice: milled)."""
    return {k: v['kcal_per_100g'] / 100.0 for k, v in model_factors()['usda_psd_commodities'].items()}


@lru_cache(maxsize=None)
def rice_milling_rate() -> float:
    """Milled rice per unit of paddy: FAO's world technical conversion factor, as FoodNutritionDB records it
    (docs/reference/grain_equivalents.json, candidate 'fao-paddy-milled-world'). Used only to put SPAM paddy
    mass on USDA's milled basis for mass comparisons and the all-grain weights, never on calories."""
    items = _load('grain_equivalents.json')['items']
    rice = next(i for i in items if i['crop'] == 'rice' and i['target_basis'] == 'milled_rice')
    cand = next(c for c in rice['candidates'] if c['id'] == 'fao-paddy-milled-world')
    return float(cand['factor'])


@lru_cache(maxsize=None)
def allgrain_kcal_per_g() -> float:
    """Derived all-grain factor for USDA PSD Allgrain mass (see module docstring)."""
    d = json.loads(ALLGRAIN_FILE.read_text())
    if d['foodnutritiondb_commit'] != fndb_pin()['commit']:
        raise ValueError('allgrain_kcal_factor.json was derived from another FoodNutritionDB pin; '
                         'rerun scripts/audit/check_kcal_factors.py --write')
    return float(d['kcal_per_g'])
