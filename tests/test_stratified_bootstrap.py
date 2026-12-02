import numpy as np
import pytest

from survival_common.stratified_bootstrap import stratified_draws, stratified_indices


def test_every_draw_keeps_each_stratum_size():
    event = np.array([1, 0, 0, 1, 0, 0, 0, 2, 0, 0])
    draws = stratified_draws(event, 300, np.random.default_rng(0))
    assert draws.shape == (300, len(event))
    for value in np.unique(event):
        assert (np.isin(draws, np.flatnonzero(event == value)).sum(axis=1) == (event == value).sum()).all()


def test_draws_are_reproducible_and_actually_resample():
    event = np.r_[np.ones(5, int), np.zeros(20, int)]
    a = stratified_draws(event, 50, np.random.default_rng(7))
    b = stratified_draws(event, 50, np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)
    assert any(len(set(row)) < len(event) for row in a)


def test_edge_cases():
    assert stratified_indices([], np.random.default_rng(0)).size == 0
    assert stratified_draws([0, 1], 0, np.random.default_rng(0)).shape == (0, 2)
    with pytest.raises(ValueError):
        stratified_indices([0.0, np.nan], np.random.default_rng(0))
