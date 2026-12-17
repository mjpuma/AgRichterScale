"""Energy inputs from the pinned FoodNutritionDB model, available offline."""
import hashlib
import json
import os
from pathlib import Path

SOURCE_COMMIT = 'c32d577cd856c8c4a9e51eeec8cfa80cd9aa4b16'
MODEL_BLOB = '7c364fff8aae901dc485e20f5163c118fa18d6a7'
DATA = Path(__file__).with_name('foodnutritiondb')
MODEL_FILE = DATA / 'model_energy_factors_fao_v1.json'


def read_model(path):
    """Read the pinned FoodNutritionDB energy model; refuse any file whose git blob hash, unit or approval status differs."""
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
# SPAM 2020 release. V2r2 (IFPRI, Harvard Dataverse doi:10.7910/DVN/SWPENT, dataset version 6.0) is the
# manuscript's release since the Dec 2026 PNAS review; V2r0 is kept so earlier outputs can be reproduced.
SPAM_RELEASES = ('V2r2', 'V2r0')
SPAM_RELEASE = os.environ.get('AGRICHTER_SPAM_RELEASE', 'V2r2')
if SPAM_RELEASE not in SPAM_RELEASES:
    raise ValueError(f'AGRICHTER_SPAM_RELEASE must be one of {SPAM_RELEASES}')


def spam_mass_mt(release=SPAM_RELEASE):
    """Global SPAM 2020 production (t) of the eight grains for one release."""
    return json.loads((DATA / f'spam2020{release}_mass_mt.json').read_text())


SPAM_MASS_MT = spam_mass_mt()


def allgrain_kcal_per_g(mass):
    """Energy per gram of the USDA PSD all-grain mass (milled-rice basis), weighted by SPAM 2020 masses.

    USDA PSD reports rice as milled, so SPAM paddy rice enters on the same basis: its mass is multiplied by
    the milling rate and valued at the FAO milled-rice factor (3.60 kcal/g). The other grains keep their
    SPAM factors. Michael chose this definition on 2026-12-17 (about 3.49 kcal/g on SPAM 2020 V2r2). The
    earlier definition, SPAM paddy-rice energy divided by the milled-basis mass (3.5948 kcal/g), mixed the
    two bases: FAO's paddy factor (2.80) implies a milled recovery of 2.80/3.60 = 0.78, not 0.67.
    """
    if set(mass) != set(SPAM_KCAL_PER_G) - {'SMIL_A'}:
        raise ValueError('Unexpected SPAM 2020 grain basket')
    milled_rice = RICE_MILLING_RATE * mass['RICE_A']
    energy = sum(mass[key] * SPAM_KCAL_PER_G[key] for key in mass if key != 'RICE_A') \
        + milled_rice * CALORIC_CONTENT['Rice']
    comparable_mass = sum(mass.values()) - mass['RICE_A'] + milled_rice
    return energy / comparable_mass


# Known residual (bug review, 2026-12-17): the SPAM side still values paddy rice at 2.80 kcal per g of paddy,
# while 0.67 t milled x 3.60 kcal/g = 2.41 kcal per g of paddy on the USDA milled basis. SPAM all-grain kcal (the
# envelopes, the event points and the Fig. 4 denominator) is therefore about 3% higher than on a strict milled
# basis, and rice-only envelopes about 16% higher relative to the rice buffers. Michael kept FAO's paddy factor.
CALORIC_CONTENT['Allgrain'] = allgrain_kcal_per_g(SPAM_MASS_MT)
