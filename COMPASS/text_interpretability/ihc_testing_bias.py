"""Does the score track who gets stained, or what the stain shows?

Backs ``notebooks/testing/ihc_testing_rate_testing.ipynb``. Inputs are the Figure 6 tables (``figure6.prepare_scores``,
``classify_reports``, ``build_patient_frame``); its parser, window, score scale and outcome definitions are unchanged.
``risk_z`` is always per SD of all scored patients at the landmark. Frames hold PHI.

Each outcome has its own denominator, the patients in whom it could have been called:

* ``ne_ihc_positive`` / ``ne_tested``: a qualifying NE stain result.
* ``pr_loss`` / ``pr_assessable`` and ``ar_loss`` / ``ar_assessable``: a prostate-marker (AR) result in a part that also
  passes Figure 6's origin and stain-reliability safeguards, without which loss is never called.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit

from . import figure6 as f6
from . import figure6_survival as f6s

OUTCOMES = {"ne_ihc_positive": "ne_tested", "pr_loss": "pr_assessable", "ar_loss": "ar_assessable"}
LABELS = {"ne_ihc_positive": "NE-positive IHC", "pr_loss": "Prostate-lineage loss", "ar_loss": "AR loss"}
Z95 = stats.norm.ppf(.975)


# ---------------------------------------------------------------- patient columns
def part_flags(parts):
    """Per tumor part: assessable and positive for each outcome, plus any non-lineage stain result."""
    q = parts[["DFCI_MRN", "report_key", "days_from_adt"]].copy()
    panel = parts.panel.fillna("")
    loss_ok = (parts.full_panel.astype(bool) | parts.prostate_dx.astype(bool)) & ~parts.unreliable_stains.astype(bool)
    q["ne_tested"], q["ne_ihc_positive"] = panel.str.contains("N"), parts.ne_stain_pos | parts.ne_stain_focal
    q["pr_assessable"], q["pr_loss"] = panel.str.contains("P") & loss_ok, parts.pr_neg | parts.pr_weak
    q["ar_assessable"], q["ar_loss"] = panel.str.contains("A") & loss_ok, parts.ar_neg | parts.ar_weak
    q["other_ihc"] = [any(m["group"] == "other" for m in json.loads(e)) for e in parts.marker_evidence]
    q["origin_workup"] = parts.origin_workup.astype(bool)
    for outcome, test in OUTCOMES.items():
        if (q[outcome] & ~q[test]).any():
            raise ValueError(f"{outcome} called in a part where it was not assessable")
    return q.astype({c: bool for c in q.columns[3:]})


def add_testing_columns(patients, reports, parts, *, max_days=3650):
    """Testing steps, number of tests and the first post-landmark test for each outcome.

    ``first_<outcome>_*`` describe the earliest report date in the window on which the outcome was assessable. Using one
    test per patient removes the extra chances to be positive that repeat testing gives.
    """
    q = part_flags(parts)
    asked = reports.set_index("report_key").RPT_TEXT.map(lambda t: bool(f6.L.LINEAGE_QUESTION.search(t)))
    q["lineage_question"] = q.report_key.map(asked).astype(bool)
    frames = []
    for lm, p in patients.groupby("landmark_days", sort=True):
        p = p.copy()
        window = q[q.days_from_adt.gt(lm) & q.days_from_adt.le(max_days)]
        prior = q[q.days_from_adt.le(lm)]
        p["tumor_report"] = p.DFCI_MRN.isin(window.DFCI_MRN)
        p["other_ihc"] = p.DFCI_MRN.isin(window[window.other_ihc].DFCI_MRN)
        p["log_prior_tumor_reports"] = np.log1p(p.DFCI_MRN.map(prior.groupby("DFCI_MRN").report_key.nunique()).fillna(0))
        for outcome, test in OUTCOMES.items():
            t = window[window[test]]
            if test != "ne_tested":
                p[test] = p.DFCI_MRN.isin(t.DFCI_MRN)
            elif not p.ne_tested.equals(p.DFCI_MRN.isin(t.DFCI_MRN)):
                raise ValueError("NE testing disagrees with Figure 6")
            p["n_" + test] = p.DFCI_MRN.map(t.groupby("DFCI_MRN").report_key.nunique()).fillna(0).astype(int)
            first = t[t.days_from_adt.eq(t.groupby("DFCI_MRN").days_from_adt.transform("min"))].groupby("DFCI_MRN")
            p[f"first_{outcome}_day"] = p.DFCI_MRN.map(first.days_from_adt.min())
            for new, old in (("positive", outcome), ("origin_workup", "origin_workup"), ("question", "lineage_question")):
                p[f"first_{outcome}_{new}"] = p.DFCI_MRN.map(first[old].any()).eq(True)
            if (p[outcome] & ~p[test]).any():
                raise ValueError(f"{outcome} without {test}")
        frames.append(p)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- logistic regression
def logistic(y, x, weights=None):
    """Unpenalized (weighted) logistic MLE by Newton steps: coefficients (intercept first), covariance, log-likelihood.

    ``y`` may be fractional. Returns None if the fit is separated, singular or does not converge.
    """
    y = np.asarray(y, float)
    a = np.column_stack([np.ones(len(y)), np.asarray(x, float)])
    w = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    b = np.zeros(a.shape[1])
    loglik = lambda v: float(np.sum(w * (y * (a @ v) - np.logaddexp(0, a @ v))))  # noqa: E731
    current = loglik(b)
    for _ in range(100):
        prob = expit(a @ b)
        information = a.T @ (a * (w * prob * (1 - prob))[:, None])
        try:
            step = np.linalg.solve(information, a.T @ (w * (y - prob)))
        except np.linalg.LinAlgError:
            return None
        scale = 1.
        while loglik(b + scale * step) < current - 1e-10 and scale > 1e-6:
            scale /= 2
        b = b + scale * step
        current = loglik(b)
        if not np.isfinite(b).all() or np.abs(b).max() > 50:
            return None
        if np.abs(scale * step).max() < 1e-8:
            prob = expit(a @ b)
            cov = np.linalg.pinv(a.T @ (a * (w * prob * (1 - prob))[:, None]))
            return b, cov, current
    return None


def _design(d, columns):
    """Standardized columns; constant ones are dropped."""
    x = d[list(columns)].to_numpy(float)
    if not np.isfinite(x).all():
        raise ValueError("Missing covariate values")
    x = x[:, x.std(axis=0) > 1e-12]
    return (x - x.mean(axis=0)) / x.std(axis=0) if x.shape[1] else x


def score_or(d, outcome, adjusters=(), *, min_events=5):
    """OR of ``outcome`` per SD of the score, adjusted for ``adjusters``; Wald CI, likelihood-ratio p."""
    y = d[outcome].to_numpy(float)
    out = dict(n=len(d), events=int(y.sum()), odds_ratio=np.nan, or_low=np.nan, or_high=np.nan, p=np.nan, note="")
    x = _design(d, adjusters) if len(d) else np.empty((0, 0))
    if min(y.sum(), len(y) - y.sum()) < max(min_events, 5 * (1 + x.shape[1]) if x.shape[1] else 0):
        return {**out, "note": "too few events or non-events"}
    full, reduced = logistic(y, np.column_stack([d.risk_z.to_numpy(float), x])), logistic(y, x)
    if full is None or reduced is None or abs(full[0][1]) > 15 or not 0 < full[1][1, 1] < 100:
        return {**out, "note": "separated or did not converge"}
    b, se = full[0][1], np.sqrt(full[1][1, 1])
    return {**out, "odds_ratio": np.exp(b), "or_low": np.exp(b - Z95 * se), "or_high": np.exp(b + Z95 * se),
            "p": stats.chi2.sf(max(0, 2 * (full[2] - reduced[2])), 1)}


def given_number_of_tests(p, outcome):
    """OR per SD among the assessable, conditioned on the number of reports in the window with an assessable result.

    Adjusted for the count as categories (1, 2, 3 or more) and as log(count), then fitted within 1 and within 2 or more.
    Patients with no test cannot be positive, so a zero-test category would leave the estimate unchanged. For the same
    reason a count category whose patients are all positive or all negative is dropped from the categorical fit: its
    intercept diverges and it carries no information on the slope. The note says so and n is the number fitted.
    """
    test = OUTCOMES[outcome]
    d = p[p[test]].copy()
    count = d["n_" + test]
    d["two_tests"], d["three_tests"], d["log_tests"] = count.eq(2), count.ge(3), np.log(count)
    level = count.clip(upper=3)
    varies = d.groupby(level)[outcome].transform("nunique").gt(1)
    categorical = "Adjusted for number of tests (1, 2, 3+)"
    fits = [("Not conditioned", d, ()), (categorical, d[varies], ("two_tests", "three_tests")),
            ("Adjusted for log number of tests", d, ("log_tests",)),
            ("Exactly 1 test", d[count.eq(1)], ()), ("2 or more tests", d[count.ge(2)], ())]
    out = pd.DataFrame([dict(estimate=name, **score_or(g, outcome, adjusters)) for name, g, adjusters in fits])
    dropped = [f"{'3+' if k == 3 else k} tests: {int(g[outcome].sum())}/{len(g)} positive, no information"
               for k, g in d[~varies].groupby(level[~varies])]
    row = out.estimate.eq(categorical)
    out.loc[row, "note"] = "; ".join(filter(None, [*out.loc[row, "note"], *dropped]))
    return out


def detectable_or(d, outcome, *, power=.8):
    """Smallest OR per SD of the score found with ``power`` at two-sided 0.05, given this n, event rate and score spread."""
    rate, spread = d[outcome].mean(), d.risk_z.std(ddof=0)
    if not 0 < rate < 1 or not spread > 0:
        return np.nan
    return float(np.exp((Z95 + stats.norm.ppf(power)) / (spread * np.sqrt(len(d) * rate * (1 - rate)))))


# ---------------------------------------------------------------- 1. where the association enters
def quintile_decomposition(p, outcome, *, n_boot=1000, seed=0):
    """Top/bottom-quintile risk ratio split into testing x positivity among the assessable (the product is exact).

    The bootstrap resamples patients within quintile. A draw with no bottom-quintile event gives an infinite ratio, which
    the percentile interval keeps.
    """
    test = OUTCOMES[outcome]
    groups = [p.loc[p.risk_group.eq(g), [test, outcome]].to_numpy(float) for g in ("top", "bottom")]
    def ratios(top, bottom):
        with np.errstate(divide="ignore", invalid="ignore"):
            tested = top[0] / len(groups[0]) / (bottom[0] / len(groups[1]))
            positive = (top[1] / top[0]) / (bottom[1] / bottom[0])
            return np.array([tested, positive, tested * positive])
    counts = [g.sum(axis=0) for g in groups]
    point = ratios(*counts)
    rng = np.random.default_rng(seed)
    draws = np.array([ratios(*(g[rng.integers(0, len(g), len(g))].sum(axis=0) for g in groups)) for _ in range(n_boot)])
    out = dict(top_positive=f"{int(counts[0][1])}/{int(counts[0][0])}/{len(groups[0])}",
               bottom_positive=f"{int(counts[1][1])}/{int(counts[1][0])}/{len(groups[1])}")
    for i, name in enumerate(("rr_testing", "rr_positive_if_tested", "rr_total")):
        v = draws[:, i][~np.isnan(draws[:, i])]
        low, high = np.quantile(v, [.025, .975], method="nearest") if len(v) else (np.nan, np.nan)
        out.update({name: point[i], name + "_low": low, name + "_high": high})
    return out


# ---------------------------------------------------------------- 2. testing-only null
def testing_only_null(p, outcome, *, strata=None, n_perm=10000, n_boot=1000, seed=0):
    """All-scored AUC against the AUC expected if positives were a random draw from the assessable patients.

    Who was tested is kept as observed. ``auc_testing_only`` is the exact permutation mean, so the difference is the part
    of the all-scored AUC that testing cannot produce. ``strata`` (a column) permutes within levels, for example the
    number of tests. Two-sided permutation p; the CI resamples patients within untested/negative/positive.
    """
    test = OUTCOMES[outcome]
    tested, y = p[test].to_numpy(bool), p[outcome].to_numpy(bool)
    level = np.zeros(len(p), int) if strata is None else pd.factorize(p[strata])[0]
    score, k, n = p.risk_score.to_numpy(float), int(y.sum()), len(p)
    out = dict(n=n, tested=int(tested.sum()), events=k)
    if k < 5 or tested.sum() - k < 5:
        return {**out, "note": "too few events or non-events"}

    def aucs(idx):
        r, t, e, g = stats.rankdata(score[idx]), tested[idx], y[idx], level[idx]
        null = sum(r[t & (g == s)].mean() * (e & (g == s)).sum() for s in np.unique(g[e]))
        return (np.array([r[e].sum(), null]) - k * (k + 1) / 2) / (k * (n - k))

    rng = np.random.default_rng(seed)
    observed, expected = aucs(np.arange(n))
    ranks, total = stats.rankdata(score), np.zeros(n_perm)
    for s in np.unique(level[y]):
        pool, m = ranks[tested & (level == s)], int((y & (level == s)).sum())
        total += rng.permuted(np.tile(pool, (n_perm, 1)), axis=1)[:, :m].sum(axis=1)
    null = (total - k * (k + 1) / 2) / (k * (n - k))
    extreme = np.abs(null - expected) >= abs(observed - expected) - 1e-12
    cells = [np.flatnonzero(c) for c in (~tested, tested & ~y, y)]
    draws = np.array([aucs(np.concatenate([rng.choice(c, len(c)) for c in cells if len(c)])) for _ in range(n_boot)])
    low, high = np.percentile(draws[:, 0] - draws[:, 1], [2.5, 97.5]) if n_boot else (np.nan, np.nan)
    return {**out, "auc_all_scored": observed, "auc_testing_only": expected,
            "null_low": np.percentile(null, 2.5), "null_high": np.percentile(null, 97.5),
            "difference": observed - expected, "difference_low": low, "difference_high": high,
            "p_permutation": (1 + extreme.sum()) / (1 + n_perm), "note": ""}


# ---------------------------------------------------------------- 3. selection into testing
def ipw_or(p, outcome, covariates, *, truncate=.01, n_boot=500, seed=0, min_events=5):
    """Positivity OR among the assessable, reweighted to resemble all scored patients.

    Weights are P(tested | score) / P(tested | score, covariates), truncated at both tails. Bootstrap CI refits both
    testing models. Valid only if the covariates capture why patients were tested.
    """
    test = OUTCOMES[outcome]
    z, t, y = p.risk_z.to_numpy(float), p[test].to_numpy(bool), p[outcome].to_numpy(float)
    x = np.column_stack([z, _design(p, covariates)])
    out = dict(n=int(t.sum()), events=int(y.sum()), odds_ratio=np.nan, or_low=np.nan, or_high=np.nan,
               effective_n=np.nan, max_weight=np.nan, note="")
    if min(y.sum(), t.sum() - y.sum()) < min_events:
        return {**out, "note": "too few events or non-events"}

    def fit(idx):
        numerator, denominator = logistic(t[idx], z[idx]), logistic(t[idx], x[idx])
        if numerator is None or denominator is None:
            return None
        s = idx[t[idx]]
        w = (expit(numerator[0][0] + numerator[0][1] * z[s]) /
             expit(denominator[0][0] + x[s] @ denominator[0][1:]))
        w = np.clip(w, *np.quantile(w, [truncate, 1 - truncate]))
        model = logistic(y[s], z[s], w)
        return None if model is None else (model[0][1], w)

    point = fit(np.arange(len(p)))
    if point is None:
        return {**out, "note": "separated or did not converge"}
    rng = np.random.default_rng(seed)
    cells = [np.flatnonzero(c) for c in (~t, t & (y == 0), y == 1)]
    draws = [fit(np.concatenate([rng.choice(c, len(c)) for c in cells if len(c)])) for _ in range(n_boot)]
    draws = [d[0] for d in draws if d is not None]
    low, high = np.exp(np.percentile(draws, [2.5, 97.5])) if len(draws) >= .9 * n_boot > 0 else (np.nan, np.nan)
    w = point[1]
    return {**out, "odds_ratio": np.exp(point[0]), "or_low": low, "or_high": high,
            "effective_n": w.sum() ** 2 / (w ** 2).sum(), "max_weight": w.max()}


def untested_sensitivity(p, outcome, *, relative_odds=(0, .1, .25, .5, 1), untested_or=(.67, 1, 1.5)):
    """All-patient OR per SD if untested patients had been stained, under assumed positivity.

    ``relative_odds``: odds of positivity in an untested relative to a tested patient at the mean tested score (0 is
    Figure 6, where every untested patient counts as negative). ``untested_or``: assumed OR per SD among the untested.
    These are assumptions, not estimates.
    """
    t = p[OUTCOMES[outcome]].to_numpy(bool)
    z, y = p.risk_z.to_numpy(float), p[outcome].to_numpy(float)
    model = logistic(y[t], z[t])
    if model is None:
        return pd.DataFrame()
    center = z[t].mean()
    base = model[0][0] + model[0][1] * center
    rows = []
    for odds in relative_odds:
        for slope in (untested_or if odds else (np.nan,)):
            filled = y.copy()
            filled[~t] = expit(base + np.log(odds) + np.log(slope) * (z[~t] - center)) if odds else 0.
            fit = logistic(filled, z)
            rows.append(dict(relative_odds=odds, untested_or=slope, implied_positive=filled.sum(),
                             overall_or=np.nan if fit is None else np.exp(fit[0][1])))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 4. time to a positive vs a negative first test
def cause_specific(p, followup, outcome, *, max_days=3650, min_events=5):
    """Cause-specific hazard ratios per SD for a positive and a negative first test, and their ratio.

    A first test of one kind censors the other. Testing alone raises both hazards equally, so a ratio above 1 is
    association with the result. Follow-up ends at last contact, death or the window end. The two partial likelihoods
    share no parameters, so the log-ratio variance is the sum of the two.
    """
    d = p.merge(followup, on="DFCI_MRN", how="left", validate="one_to_one")
    end = d[["last_contact_date", "death_date"]].min(axis=1).where(d.last_contact_date.notna())
    end = (end - d.anchor_date).dt.days.clip(upper=max_days)
    day = d[f"first_{outcome}_day"]
    tested = day.le(end)
    d["duration_days"] = day.where(tested, end) - d.landmark_days
    keep = end.gt(d.landmark_days)
    out = dict(n=int(keep.sum()), excluded_no_followup=int((~keep).sum()), tests_after_followup=int((keep & day.gt(end)).sum()))
    log_hr, variance = {}, {}
    for kind, positive in (("positive", True), ("negative", False)):
        d["event"] = (tested & d[f"first_{outcome}_positive"].eq(positive)).astype(int)
        r = f6s._cox(d.loc[keep, ["duration_days", "event", "risk_z"]], min_events)
        out.update({f"events_{kind}": int(d.event[keep].sum()), f"hr_{kind}": r["hr_per_sd"],
                    f"hr_{kind}_low": r["hr_low"], f"hr_{kind}_high": r["hr_high"]})
        log_hr[kind] = np.log(r["hr_per_sd"])
        variance[kind] = (np.log(r["hr_high"] / r["hr_low"]) / (2 * Z95)) ** 2
    b, se = log_hr["positive"] - log_hr["negative"], np.sqrt(sum(variance.values()))
    return {**out, "hr_ratio": np.exp(b), "hr_ratio_low": np.exp(b - Z95 * se), "hr_ratio_high": np.exp(b + Z95 * se),
            "p_ratio": 2 * stats.norm.sf(abs(b / se))}


# ---------------------------------------------------------------- 5. emergence after the landmark
NE_FINDINGS = ["ne_morph", "ne_stain_pos", "ne_stain_focal"]


def emergence_populations(p, reports, parts, *, clinical_ne=None, lags=(0, 180, 365), max_days=3650):
    """One landmark: NE-stained patients with no NE finding up to landmark + lag, and whether a later stain is positive.

    An NE finding is a positive or focal stain or an NE carcinoma diagnosis in any pathology report. ``clinical_ne``
    (date indexed by DFCI_MRN, one row per patient labeled NEPC, NaT if undated) removes disease known only from other
    records. Undated findings cannot be placed after the landmark, so those patients are removed at every lag. The score
    is unchanged: a longer lag asks whether it still tracks results that far ahead.

    Returns {lag: frame} with ``emergent`` (a positive stain after the lag) and ``prior_adenocarcinoma`` (a dated report
    up to the landmark with a prostate carcinoma part and no NE finding), and a table of exclusions.
    """
    lm = p.landmark_days.iloc[0]
    if p.landmark_days.nunique() != 1 or not p.DFCI_MRN.is_unique:
        raise ValueError("Expected one landmark and one row per patient")
    q = part_flags(parts)
    q = q[q.ne_tested]
    found = reports[reports[NE_FINDINGS].any(axis=1)]
    first = found.groupby("DFCI_MRN").days_from_adt.min()
    undated = p.DFCI_MRN.isin(found[found.days_from_adt.isna()].DFCI_MRN)
    clinical = pd.Series(np.nan, index=p.index)
    if clinical_ne is not None:
        labeled = p.DFCI_MRN.isin(clinical_ne.index)
        date = pd.to_datetime(p.DFCI_MRN.map(clinical_ne))
        clinical = (date - p.anchor_date).dt.days
        undated |= labeled & clinical.isna()
    ne_day = pd.concat([p.DFCI_MRN.map(first), clinical], axis=1).min(axis=1)
    adeno = parts[parts.prostate_dx.astype(bool) & parts.days_from_adt.le(lm) & ~parts.report_key.isin(found.report_key)]
    frames, counts = {}, []
    for lag in lags:
        cut = lm + lag
        t = q[q.days_from_adt.gt(cut) & q.days_from_adt.le(max_days)]
        stained, earlier = p.DFCI_MRN.isin(t.DFCI_MRN), ne_day.le(cut)
        d = p[stained & ~earlier & ~undated].copy()
        d["emergent"] = d.DFCI_MRN.isin(t[t.ne_ihc_positive].DFCI_MRN)
        d["prior_adenocarcinoma"] = d.DFCI_MRN.isin(adeno.DFCI_MRN)
        frames[lag] = d.reset_index(drop=True)
        counts.append(dict(landmark_days=lm, lag_days=lag, ne_stained_after=int(stained.sum()),
                           excluded_earlier_ne=int((stained & earlier).sum()),
                           excluded_undated_ne=int((stained & ~earlier & undated).sum()), kept=len(d),
                           positive=int(d.emergent.sum()), with_prior_adenocarcinoma=int(d.prior_adenocarcinoma.sum())))
    return frames, pd.DataFrame(counts)


# ---------------------------------------------------------------- 6. genomics as the outcome
GENOMIC_OUTCOMES = {"tp53_rb1": "TP53 + RB1", "two_of_three": "2+ of TP53/RB1/PTEN", "TP53_ANY": "TP53", "RB1_ANY": "RB1",
                    "PTEN_ANY": "PTEN", "AR_AMP": "AR amplification (control)", "SPOP_SNV": "SPOP mutation (control)"}


def genomic_outcomes(calls):
    """Combined calls from per-gene 0/1/missing columns; missing wherever the unread genes could change the answer."""
    d = calls.copy()
    def at_least(columns, k):
        x = d[list(columns)]
        altered, possible = x.eq(1).sum(axis=1), (x.eq(1) | x.isna()).sum(axis=1)
        return pd.Series(np.select([altered.ge(k), possible.lt(k)], [1., 0.], np.nan), index=d.index)
    d["tp53_rb1"] = at_least(["TP53_ANY", "RB1_ANY"], 2)
    d["two_of_three"] = at_least(["TP53_ANY", "RB1_ANY", "PTEN_ANY"], 2)
    return d


def compare_slopes(d, first, second, adjusters=(), *, min_events=5):
    """Ratio of the ORs per SD for two outcomes in the same patients (those with both read).

    The two fits share patients, so the variance of the log-ratio is the robust one from their joint influence functions.
    """
    d = d[d[first].notna() & d[second].notna()]
    out = dict(n=len(d), or_ratio=np.nan, ratio_low=np.nan, ratio_high=np.nan, p=np.nan, note="")
    fits = [score_or(d, y, adjusters, min_events=min_events) for y in (first, second)]
    if not all(np.isfinite(f["odds_ratio"]) for f in fits):
        return {**out, "note": "; ".join(f"{y}: {f['note']}" for y, f in zip((first, second), fits) if f["note"])}
    x = np.column_stack([d.risk_z.to_numpy(float), _design(d, adjusters)])
    a = np.column_stack([np.ones(len(d)), x])
    influence = []
    for y in (first, second):
        b, cov, _ = logistic(d[y], x)
        influence.append((a * (d[y].to_numpy(float) - expit(a @ b))[:, None] @ cov)[:, 1])
    log_ratio = np.log(fits[0]["odds_ratio"] / fits[1]["odds_ratio"])
    se = np.sqrt(((influence[0] - influence[1]) ** 2).sum())
    return {**out, "or_ratio": np.exp(log_ratio), "ratio_low": np.exp(log_ratio - Z95 * se),
            "ratio_high": np.exp(log_ratio + Z95 * se), "p": 2 * stats.norm.sf(abs(log_ratio / se))}


# ---------------------------------------------------------------- fixed reading rules
def reading(all_scored, conditional):
    """Fixed reading rule, from the all-scored OR and the OR among assessable patients."""
    if not np.isfinite(conditional["odds_ratio"]):
        return "not estimable"
    if conditional["or_low"] > 1:
        return "associated beyond testing"
    if conditional["or_high"] < all_scored["odds_ratio"]:
        return "weaker than Figure 6: testing explains part or all"
    return "inconclusive: cannot separate from testing"


def reading_emergence(all_stained, lagged):
    """Same rule as ``reading``: all NE-stained patients against those NE-free through the lag."""
    if not np.isfinite(lagged["odds_ratio"]):
        return "not estimable"
    if lagged["or_low"] > 1:
        return "tracks NE findings that appear later"
    if lagged["or_high"] < all_stained["odds_ratio"]:
        return "weaker once early NE disease is removed"
    return "inconclusive: too few later positives to tell"


def reading_genomics(target, ratio):
    """``target``: OR for TP53 + RB1. ``ratio``: that OR over the one for AR amplification."""
    if not np.isfinite(target["odds_ratio"]):
        return "not estimable"
    if target["or_low"] <= 1:
        return "no clear association with TP53 + RB1"
    if ratio["ratio_low"] > 1:
        return "associated with TP53 + RB1, more than with AR amplification"
    return "associated with TP53 + RB1, but not shown to be specific"
