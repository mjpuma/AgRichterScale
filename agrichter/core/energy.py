"""Energy inputs from the pinned FoodNutritionDB model, available offline."""
import hashlib
import json
from pathlib import Path

SOURCE_COMMIT = 'c32d577cd856c8c4a9e51eeec8cfa80cd9aa4b16'
MODEL_BLOB = '7c364fff8aae901dc485e20f5163c118fa18d6a7'
DATA = Path(__file__).with_name('foodnutritiondb')
MODEL_FILE = DATA / 'model_energy_factors_fao_v1.json'


def read_model(path):
    raw = path.read_bytes()
    blob = hashlib.sha1(b'blob %d\0' % len(raw) + raw).hexdigest()
    if blob != MODEL_BLOB:
        raise ValueError(f'Unexpected FoodNutritionDB model. Check {SOURCE_COMMIT} and {path}')
    model = json.loads(raw)
    if model['unit'] != 'kcal_per_100g' or model['status'] != 'model_input_approved_by_maintainer':
        raise ValueError('Unapproved factor set or unexpected energy unit')
    return model


MODEL = read_model(MODEL_FILE)
SPAM_KCAL_PER_G = {key + '_A': row['kcal_per_100g'] / 100
                   for key, row in MODEL['spam_crops'].items()}
SPAM_KCAL_PER_G['MILL_A'] = SPAM_KCAL_PER_G['SMIL_A']  # SPAM 2020 small millet
CALORIC_CONTENT = {key: row['kcal_per_100g'] / 100
                   for key, row in MODEL['usda_psd_commodities'].items()}

# Mass comparison only (FAO Food Balance Sheets Handbook, ch. 3).
# This factor never multiplies the Annex I paddy energy value.
RICE_MILLING_RATE = 0.67
SPAM_MASS_MT = json.loads((DATA / 'spam2020_mass_mt.json').read_text())


def allgrain_kcal_per_g(mass):
    """SPAM energy per gram on the USDA PSD mass basis (milled rice)."""
    if set(mass) != set(SPAM_KCAL_PER_G) - {'SMIL_A'}:
        raise ValueError('Unexpected SPAM 2020 grain basket')
    energy = sum(mass[key] * SPAM_KCAL_PER_G[key] for key in mass)
    comparable_mass = sum(mass.values()) - (1 - RICE_MILLING_RATE) * mass['RICE_A']
    return energy / comparable_mass


CALORIC_CONTENT['Allgrain'] = allgrain_kcal_per_g(SPAM_MASS_MT)
