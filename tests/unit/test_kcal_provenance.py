"""The calorie factors come from the pinned FoodNutritionDB files, not from a table in the code."""
import hashlib
import json
from pathlib import Path

import pytest

from agrichter.core import kcal_factors as K
from agrichter.core.constants import CALORIC_CONTENT, SPAM_KCAL_PER_G, RICE_MILLING_RATE

# MATLAB original, ancillary/Nutrition_SPAMcrops.xls, "FAO Calorie Content (kcal/100 gram)".
MATLAB = {'WHEA_A': 334, 'RICE_A': 280, 'MAIZ_A': 356, 'BARL_A': 332, 'PMIL_A': 340, 'MILL_A': 340,
          'SORG_A': 343, 'OCER_A': 347}


def test_vendored_files_match_pin():
    pin = json.loads((K.FNDB_DIR / 'pin.json').read_text())
    assert len(pin['commit']) == 40
    for name, meta in pin['files'].items():
        assert hashlib.sha256((K.FNDB_DIR / name).read_bytes()).hexdigest() == meta['sha256']


def test_spam_factors_equal_matlab_table():
    for col, kcal in MATLAB.items():
        assert SPAM_KCAL_PER_G[col] * 100 == pytest.approx(kcal)


def test_usda_factors_and_rice_bases():
    assert CALORIC_CONTENT['Rice'] == pytest.approx(3.60)     # FAO milled rice (USDA PSD is milled)
    assert SPAM_KCAL_PER_G['RICE_A'] == pytest.approx(2.80)   # FAO paddy rice (SPAM is paddy), no milling step
    assert RICE_MILLING_RATE == pytest.approx(0.67)


def test_allgrain_factor_derived_from_this_pin():
    d = json.loads(K.ALLGRAIN_FILE.read_text())
    assert d['foodnutritiondb_commit'] == K.fndb_pin()['commit']
    assert CALORIC_CONTENT['Allgrain'] == d['kcal_per_g']


def test_tampered_file_is_refused(tmp_path, monkeypatch):
    for f in K.FNDB_DIR.iterdir():
        (tmp_path / f.name).write_bytes(f.read_bytes())
    p = tmp_path / 'model_energy_factors_fao_v1.json'
    p.write_text(p.read_text().replace('"kcal_per_100g": 334', '"kcal_per_100g": 335', 1))
    monkeypatch.setattr(K, 'FNDB_DIR', tmp_path)
    with pytest.raises(ValueError):
        K._load('model_energy_factors_fao_v1.json')
