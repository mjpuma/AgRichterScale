import numpy as np
import pytest

from agrichter.analysis.envelope_builder import _interpolate_envelopes


def curve(area, production):
    return dict(cum_H_km2=np.array([area, 11.]), cum_P_mt=np.array([production, 12.]))


@pytest.mark.parametrize("low,high", [(curve(10, 10), curve(1, 2)),
                                     (curve(1, 1), curve(10, 11))])
def test_first_partial_cell(low, high):
    result = _interpolate_envelopes(low, high)
    for bound, series in [('P_low_interp', low), ('P_up_interp', high)]:
        assert result[bound][0] == pytest.approx(series['cum_P_mt'][0] / series['cum_H_km2'][0])
        assert result[bound][-1] == pytest.approx(12.)
    assert result['n_clipped'] == 0


def test_reject_crossing_instead_of_clipping():
    with pytest.raises(ValueError, match='dominance failed'):
        _interpolate_envelopes(curve(1, 2), curve(10, 10))
