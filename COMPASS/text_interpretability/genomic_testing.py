"""Does the score track TP53, RB1 and PTEN alteration, or general genome instability?

Backs ``notebooks/testing/genomic_testing.ipynb``. Everything is on the sequencing-report clock. ``risk_z`` is per SD of all sequenced, scored patients at the landmark. Frames hold PHI.

The somatic matrix pools one- and two-copy deletions (``_DEL``) and low- and high-level amplifications (``_AMP``), and
stores 0 for "no call reported" whether or not the panel covered the gene. Calls are used as stored.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .ihc_testing_bias import score_or

GENOMIC_OUTCOMES = {"tp53_rb1": "TP53 + RB1", "two_of_three": "2+ of TP53/RB1/PTEN", "TP53_ANY": "TP53", "RB1_ANY": "RB1",
                    "PTEN_ANY": "PTEN"}


# ---------------------------------------------------------------- calls
def genomic_outcomes(calls):
    """Combined calls from per-gene 0/1/missing columns; missing wherever the missing genes could change the answer."""
    d = calls.copy()
    d["tp53_rb1"] = at_least(d, ["TP53_ANY", "RB1_ANY"], 2)
    d["two_of_three"] = at_least(d, ["TP53_ANY", "RB1_ANY", "PTEN_ANY"], 2)
    return d


def at_least(d, columns, k):
    """1 if ``k`` or more columns are 1, 0 if they cannot be, otherwise missing."""
    x = d[list(columns)]
    altered, possible = x.eq(1).sum(axis=1), (x.eq(1) | x.isna()).sum(axis=1)
    return pd.Series(np.select([altered.ge(k), possible.lt(k)], [1., 0.], np.nan), index=d.index)


# ---------------------------------------------------------------- models
def informative(d, outcomes, adjusters):
    """Leave out patients in any level of a 0/1 adjuster where an outcome never varies, e.g. no altered patient sampled
    before ADT. They carry no information about the score given that adjuster (its coefficient would be infinite).
    """
    n = len(d)
    binary = [a for a in adjusters if set(d[a].unique()) <= {0, 1}]
    changed = True
    while changed and len(d):
        changed = False
        for a in binary:
            keep = pd.concat([d.groupby(a)[y].transform("nunique").gt(1) for y in outcomes], axis=1).all(axis=1)
            if not keep.all():
                d, changed = d[keep], True
    return d, "" if len(d) == n else f"{n - len(d)} patients left out: outcome constant in their adjuster level"


def adjusted_or(d, outcome, adjusters=()):
    """``score_or`` in patients with the outcome known, after ``informative``."""
    d, left_out = informative(d[d[outcome].notna()], [outcome], adjusters)
    r = score_or(d, outcome, adjusters)
    return {**r, "note": "; ".join(filter(None, [r["note"], left_out]))}

