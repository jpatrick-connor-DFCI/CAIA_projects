"""Patient bootstrap stratified by event status.

Each draw resamples, with replacement, within every stratum separately (for
survival data, observed events versus censored), so every draw keeps the
observed number of patients in each stratum. With rare endpoints an ordinary
bootstrap gives draws with a few events or none, which widens and skews
intervals for discrimination metrics (AUC, C-index, sensitivity/specificity).
Those metrics condition on who is a case, so fixing the case count is the
standard choice.

Do not use this for absolute-risk estimands (KM risk, observed/expected,
incidence). Fixing the event count removes the uncertainty those intervals
are meant to describe.
"""

from __future__ import annotations

import numpy as np


def stratified_indices(strata, rng: np.random.Generator) -> np.ndarray:
    """One draw of row positions, resampled within each stratum.

    Strata are visited in sorted order, so a given seed and strata vector always
    give the same draw. Positions come back grouped by stratum, which no
    order-free metric depends on.
    """
    strata = np.asarray(strata)
    if strata.ndim != 1:
        raise ValueError("strata must be one-dimensional")
    if len(strata) == 0:
        return np.empty(0, dtype=int)
    if np.issubdtype(strata.dtype, np.floating) and np.isnan(strata).any():
        raise ValueError("strata contain NaN")
    parts = []
    for value in np.unique(strata):
        members = np.flatnonzero(strata == value)
        parts.append(members[rng.integers(0, len(members), len(members))])
    return np.concatenate(parts)


def stratified_draws(strata, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """``(n_boot, n)`` matrix of stratified draws from one generator."""
    n = len(np.asarray(strata))
    if n_boot <= 0:
        return np.empty((0, n), dtype=int)
    return np.vstack([stratified_indices(strata, rng) for _ in range(n_boot)])
