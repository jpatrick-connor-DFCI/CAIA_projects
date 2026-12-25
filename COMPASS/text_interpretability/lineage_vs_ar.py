"""Does the score's NE-stain association survive AR amplification, and is its AR association a matter of stage?

Backs ``notebooks/testing/lineage_vs_ar_testing.ipynb``. Same clock, specimens and ``risk_z`` as ``genomic_testing``.
Frames hold PHI.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq
from scipy.special import expit

from .genomic_testing import informative
from .ihc_testing_bias import _design, logistic

STAGES = ("not metastatic", "metastatic, not mCRPC", "mCRPC")


# ---------------------------------------------------------------- Firth logistic regression
def _firth(y, a, b, fixed=None):
    """Maximize the Jeffreys-penalized likelihood from ``b``, holding coefficient ``fixed`` at its value in ``b``."""
    free = np.array([j for j in range(a.shape[1]) if j != fixed], dtype=int)

    def state(v):
        prob = expit(a @ v)
        w = prob * (1 - prob)
        information = a.T @ (a * w[:, None])
        sign, logdet = np.linalg.slogdet(information)
        value = float(np.sum(y * (a @ v) - np.logaddexp(0, a @ v)) + .5 * logdet) if sign > 0 else -np.inf
        return prob, w, information, value

    b = b.copy()
    prob, w, information, value = state(b)
    for _ in range(300):
        if not np.isfinite(value):
            return None
        leverage = np.einsum("ij,jk,ik->i", a, np.linalg.inv(information), a) * w
        gradient = a.T @ (y - prob + leverage * (.5 - prob))
        if np.abs(gradient[free]).max(initial=0) < 1e-7:
            return b, value
        step = np.zeros(len(b))
        step[free] = np.linalg.solve(information[np.ix_(free, free)], gradient[free])
        step *= min(1., 3 / np.abs(step).max())
        for _ in range(30):
            new = state(b + step)
            if new[3] >= value - 1e-12:
                break
            step /= 2
        else:
            return b, value
        b, (prob, w, information, value) = b + step, new
    return None


def firth(y, x, *, level=.95):
    """Firth logistic regression: OR, profile penalized-likelihood interval and p for each column of ``x``.

    Finite even when events are few or an alteration perfectly separates them, where ordinary ML breaks down.
    """
    y = np.asarray(y, float)
    a = np.column_stack([np.ones(len(y)), np.asarray(x, float)])
    if np.linalg.matrix_rank(a) < a.shape[1]:
        return None
    full = _firth(y, a, np.zeros(a.shape[1]))
    if full is None:
        return None
    b, best = full
    crit = stats.chi2.ppf(level, 1)

    def drop(j, value):
        start = b.copy()
        start[j] = value
        fit = _firth(y, a, start, fixed=j)
        return np.nan if fit is None else 2 * (best - fit[1])

    rows = []
    for j in range(1, a.shape[1]):
        limits = []
        for direction in (-1, 1):
            step = .5
            while step < 20 and drop(j, b[j] + direction * step) < crit:
                step *= 1.6
            at_step = drop(j, b[j] + direction * step)
            limits.append(b[j] + direction * brentq(lambda s: drop(j, b[j] + direction * s) - crit, 0, step, xtol=1e-5)
                          if at_step >= crit else np.nan)
        rows.append(dict(odds_ratio=np.exp(b[j]), or_low=np.exp(limits[0]), or_high=np.exp(limits[1]),
                         p=stats.chi2.sf(max(0, drop(j, 0.)), 1)))
    return rows


def ne_models(d, outcome, models, *, min_events=10):
    """Firth fits of ``outcome`` on the score plus each model's terms, all in the same patients (every term known).

    ``models`` maps a name to its extra columns. Constant columns are dropped and named in the note. Below
    ``min_events`` events or non-events nothing is fitted; below 5 per term the row is marked ``few_events``.
    """
    used = list(dict.fromkeys(c for terms in models.values() for c in terms))
    d = d[d[used].notna().all(axis=1)] if used else d
    y = d[outcome].to_numpy(float)
    fewest = int(min(y.sum(), len(y) - y.sum()))
    empty = dict(odds_ratio=np.nan, or_low=np.nan, or_high=np.nan, p=np.nan)
    rows = []
    for name, terms in models.items():
        kept = [t for t in terms if d[t].nunique() > 1]
        note = "constant, dropped: " + ", ".join(t for t in terms if t not in kept) if len(kept) < len(terms) else ""
        columns = ["risk_z", *kept]
        base = dict(model=name, n=len(d), events=int(y.sum()), few_events=fewest < 5 * len(columns))
        fit = firth(y, d[columns].to_numpy(float)) if fewest >= min_events else None
        if fit is None:
            why = "too few events or non-events" if fewest < min_events else "collinear or did not converge"
            rows.append(dict(**base, term="score", **empty, note="; ".join(filter(None, [why, note]))))
            continue
        rows += [dict(**base, term="score" if t == "risk_z" else t, **r, note=note) for t, r in zip(columns, fit)]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- stage
def disease_stage(metastatic, mcrpc):
    """One of STAGES from the yes/no/date unknown/missing statuses, or missing if the stage cannot be settled."""
    m, c = metastatic.astype(object), mcrpc.astype(object)
    return pd.Series(np.select([c.eq("yes"), m.eq("yes") & c.eq("no"), m.eq("no") & c.eq("no")],
                               [STAGES[2], STAGES[1], STAGES[0]], default=None), index=metastatic.index, dtype=object)


def shrinkage(d, outcomes, models, *, n_boot=1000, seed=0, min_events=5):
    """How far each model's adjusters shrink the log-OR per SD of the score, against the first model.

    Every outcome and model uses the same patients (outcomes and adjusters known). ``shrink`` is the share of the first
    model's log-OR removed, blank if that log-OR is not clearly different from 0; ``change`` is log-OR(first) - log-OR(model), with a paired patient bootstrap interval.
    """
    used = list(dict.fromkeys(c for terms in models.values() for c in terms))
    d = d[d[[*outcomes, *used]].notna().all(axis=1)]
    d, left_out = informative(d, list(outcomes), used)
    d = d.reset_index(drop=True)
    names, first = list(models), next(iter(models))

    def fits(g, y):
        out = []
        for name in names:
            x = _design(g, models[name])
            fewest = min(g[y].sum(), len(g) - g[y].sum())
            f = logistic(g[y], np.column_stack([g.risk_z.to_numpy(float), x])) if fewest >= max(min_events, 5 * (1 + x.shape[1])) else None
            out.append((np.nan, np.nan) if f is None or abs(f[0][1]) > 15 else (f[0][1], np.sqrt(f[1][1, 1])))
        return np.array(out)

    rng, rows = np.random.default_rng(seed), []
    point = {y: fits(d, y) for y in outcomes} if len(d) else {y: np.full((len(names), 2), np.nan) for y in outcomes}
    ok = [y for y in outcomes if np.isfinite(point[y]).all()]
    draws = {y: [] for y in ok}
    for _ in range(n_boot if ok else 0):
        g = d.iloc[rng.integers(0, len(d), len(d))]
        for y in ok:
            draws[y].append(fits(informative(g, [y], used)[0], y)[:, 0])     # a resample can leave a sparse level without events
    z = stats.norm.ppf(.975)
    for y in outcomes:
        b, se = point[y].T
        change = b[0] - b
        for i, name in enumerate(names):
            row = dict(outcome=y, model=name, n=len(d), events=int(d[y].sum()), odds_ratio=np.exp(b[i]),
                       or_low=np.exp(b[i] - z * se[i]), or_high=np.exp(b[i] + z * se[i]), change=np.nan,
                       change_low=np.nan, change_high=np.nan, shrink=np.nan, draws=0,
                       note=left_out if y in ok else "; ".join(filter(None, ["too few events for these adjusters", left_out])))
            if y in ok and name != first:
                x = np.array(draws[y])
                x = x[:, 0] - x[:, i]
                x = x[np.isfinite(x)]
                row.update(change=change[i], shrink=change[i] / b[0] if abs(b[0]) > z * se[0] else np.nan, draws=len(x))
                if len(x) >= .9 * n_boot:
                    row.update(change_low=np.percentile(x, 2.5), change_high=np.percentile(x, 97.5))
                else:
                    row["note"] = "; ".join(filter(None, [row["note"], "bootstrap unstable"]))
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- fixed reading rules
def _sparse(text, r):
    return text + " (sparse: under 5 events per term)" if r["few_events"] else text


def reading_ne_given_ar(without_ar, with_ar):
    """Score rows of the same model before and after adding AR amplification."""
    if not np.isfinite(with_ar["odds_ratio"]):
        return "not estimable"
    if with_ar["or_low"] > 1:
        return _sparse("holds: AR amplification does not explain the NE association", with_ar)
    if without_ar["or_low"] > 1:
        return _sparse("no longer clear once AR amplification is included", with_ar)
    return _sparse("inconclusive: not clear even before AR amplification is included", with_ar)


def reading_ne_no_ar(r):
    if not np.isfinite(r["odds_ratio"]):
        return "not estimable"
    return _sparse("NE association present without AR amplification" if r["or_low"] > 1 else
                   "inconclusive without AR amplification", r)


def reading_ar_stage(first, last):
    """AR amplification rows of ``shrinkage``: before and after adding sample timing and stage."""
    if not (np.isfinite(first["odds_ratio"]) and np.isfinite(last["change_low"])):
        return "not estimable"
    if first["or_low"] <= 1:
        return "no clear AR association to explain"
    if last["change_low"] <= 0:
        return "AR association not shown to shrink with timing and stage"
    return ("shrinks but remains: timing and stage explain part of it" if last["or_low"] > 1 else
            "shrinks and is no longer clear: timing and stage may explain it")
