"""Guard the source chain, mass basis and historical crosswalk."""
import pytest
from agrichter.core.energy import (CALORIC_CONTENT, SPAM_KCAL_PER_G, SPAM_MASS_MT,
                                   MODEL_FILE, read_model, allgrain_kcal_per_g)
from scripts.audit.check_kcal_factors import verify_legacy


def test_matlab_workbooks():
    verify_legacy()


def test_wrong_version_fails_closed(tmp_path):
    changed = tmp_path / MODEL_FILE.name
    changed.write_bytes(MODEL_FILE.read_bytes() + b' ')
    with pytest.raises(ValueError, match='FoodNutritionDB'):
        read_model(changed)


def test_distinct_commodity_forms():
    assert SPAM_KCAL_PER_G['RICE_A'] == 2.80
    assert CALORIC_CONTENT['Rice'] == 3.60
    assert SPAM_KCAL_PER_G['OCER_A'] == 3.47
    assert CALORIC_CONTENT['MixedGrain'] == 3.40
    assert SPAM_KCAL_PER_G['MILL_A'] == SPAM_KCAL_PER_G['SMIL_A']
    assert allgrain_kcal_per_g(SPAM_MASS_MT) == pytest.approx(3.594788864)
    with pytest.raises(ValueError):
        allgrain_kcal_per_g({'RICE_A': 1})
