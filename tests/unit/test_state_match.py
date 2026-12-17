"""Geographic regression tests for state/province matching (Dec 2026 PNAS review).

A substring match put Arkansas into the Dust Bowl rice footprint ('kansas' in 'arkansas'). The point
still passed every envelope invariant, so the envelope tests cannot catch a wrong footprint: these
tests check the geography itself.
"""
import pandas as pd
import pytest

from agrichter.data.spatial_mapper import SpatialMapper


def _mapper():
    return SpatialMapper.__new__(SpatialMapper)


GRID = pd.DataFrame({'ADM1_NAME': ['Arkansas', 'Texas', 'Hebei Province', 'Beijing City',
                                   'New Brunswick / Nouveau-Brunswick', 'Jammu & Kashmir',
                                   'West Virginia', 'Virginia']})


def test_kansas_does_not_match_arkansas():
    assert _mapper()._filter_by_state(GRID, ['Kansas', 'Texas']).index.tolist() == [1]


def test_allowed_name_variants():
    got = _mapper()._filter_by_state(GRID, ['Hebei', 'Beijing', 'New Brunswick', 'Jammu and Kashmir'])
    assert sorted(got.index.tolist()) == [2, 3, 4, 5]


def test_exact_name_does_not_pull_in_longer_names():
    assert _mapper()._filter_by_state(GRID, ['Virginia']).index.tolist() == [7]


def test_unmatched_name_returns_nothing():
    assert _mapper()._filter_by_state(GRID, ['Kansas']).empty


def test_fukushima_matches_spam_kunrei_spelling():
    # SPAM 2020 writes Fukushima as 'Hukusima' (Kunrei-shiki); bug review 2026-12-17
    grid = pd.DataFrame({'ADM1_NAME': ['Hukusima', 'Miyagi']})
    assert _mapper()._filter_by_state(grid, ['Fukushima']).index.tolist() == [0]
