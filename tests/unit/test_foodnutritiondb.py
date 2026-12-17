"""Guard the source chain, mass basis and historical crosswalk."""
import pytest
from agrichter.core.energy import (CALORIC_CONTENT, SPAM_KCAL_PER_G, MODEL_FILE, read_model,
                                   allgrain_kcal_per_g, spam_mass_mt)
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
    with pytest.raises(ValueError):
        allgrain_kcal_per_g({'RICE_A': 1})


# All-grain kcal/g for each SPAM 2020 release's own production masses (versioned fixture, PNAS review).
# Milled-rice basis (Michael, 2026-12-17): SPAM rice mass x 0.67 at the FAO milled factor 3.60; other grains
# at their SPAM factors. The earlier paddy-energy-over-milled-mass definition gave 3.5948 (V2r0 3.594788864).
@pytest.mark.parametrize('release, expected', [('V2r0', 3.4864498576), ('V2r2', 3.4864451951)])
def test_allgrain_factor_by_release(release, expected):
    assert allgrain_kcal_per_g(spam_mass_mt(release)) == pytest.approx(expected, rel=1e-9)
    with pytest.raises(ValueError):
        allgrain_kcal_per_g({'RICE_A': 1})
