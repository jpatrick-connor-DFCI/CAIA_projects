"""Does the score track TP53 + RB1 alteration specifically, or advanced disease in general?

Backs ``notebooks/testing/genomic_testing.ipynb``. Everything is on the sequencing-report clock. ``risk_z`` is per SD of
all sequenced, scored patients at the landmark. Frames hold PHI.

The somatic matrix pools one- and two-copy deletions (``_DEL``) and low- and high-level amplifications (``_AMP``), and
stores 0 for "no call reported" whether or not the panel covered the gene. The strict calls here go back to the original
codes in ``CNV.parquet``.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit

from .ihc_testing_bias import Z95, _design, logistic, score_or

GENOMIC_OUTCOMES = {"tp53_rb1": "TP53 + RB1", "two_of_three": "2+ of TP53/RB1/PTEN", "TP53_ANY": "TP53", "RB1_ANY": "RB1",
                    "PTEN_ANY": "PTEN", "AR_AMP": "AR amplification (control)", "SPOP_SNV": "SPOP mutation (control)"}
KEY = ["person_id", "SAMPLE_ACCESSION_NBR", "TEST_TYPE"]
# Codes as mapped in PROFILE_data_processing/build_somatic_wide_by_sample.ipynb. The unspecified ones do not say how many
# copies, so they cannot settle a strict call.
CNV_CODES = {"DEL1": {"1DEL"}, "DEL2": {"2DEL", "HOMDEL", "HOMOZYGOUS DELETION"},
             "DEL_UNSPECIFIED": {"DEL", "DELETION", "DELETED", "LOSS", "COPY NUMBER LOSS"},
             "LOW_AMP": {"LA"}, "HIGH_AMP": {"HA", "HIGH-LEVEL AMPLIFICATION"},
             "AMP_UNSPECIFIED": {"AMP", "AMPLIFICATION", "AMPLIFIED", "GAIN", "COPY NUMBER GAIN"}}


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


def _normalized(s):
    return s.astype("string").str.strip().str.upper()


def specimen_rows(matrix, sequencing_date):
    """Matrix rows behind each patient's selected report: same patient, reported on the selected date.

    ``sequencing_date`` is indexed by patient. Several rows can share the date; the calls take their maximum.
    """
    rows = matrix.assign(person_id=pd.to_numeric(matrix.DFCI_MRN, errors="coerce"))
    rows = rows[rows.person_id.notna()].astype({"person_id": "int64"})
    report = pd.to_datetime(rows.REPORT_DT, errors="coerce")
    report = report.dt.tz_localize(None) if report.dt.tz is not None else report
    rows = rows[report.notna() & report.eq(rows.person_id.map(sequencing_date))]
    if set(rows.person_id) != set(sequencing_date.index):
        raise ValueError("Some selected reports were not found in the somatic matrix")
    return rows.reset_index(drop=True)


def copy_number_calls(cnv, rows, genes):
    """Per patient, ``<GENE>_<class>`` (0/1) for each class in CNV_CODES, from the selected report's original codes.

    Raises if the codes disagree with the matrix's pooled ``_DEL`` / ``_AMP``, which would mean different data versions.
    """
    c = cnv.assign(person_id=pd.to_numeric(cnv.DFCI_MRN, errors="coerce"), GENE=_normalized(cnv.GENE),
                   code=_normalized(cnv.CNV_TYPE_CD))
    c = c[c.GENE.isin(genes) & c.person_id.notna() & c.code.notna() & c.code.ne("")].astype({"person_id": "int64"})
    c = c.merge(rows[KEY].drop_duplicates(), on=KEY)
    unknown = sorted(set(c.code) - set().union(*CNV_CODES.values()))
    if unknown:
        raise ValueError(f"Unmapped CNV_TYPE_CD values: {unknown}")
    out = pd.DataFrame(index=pd.Index(sorted(rows.person_id.unique()), name="person_id"))
    for g in genes:
        for name, codes in CNV_CODES.items():
            out[f"{g}_{name}"] = out.index.isin(c[c.GENE.eq(g) & c.code.isin(codes)].person_id).astype(float)
        for pooled, classes in (("DEL", ("DEL1", "DEL2", "DEL_UNSPECIFIED")), ("AMP", ("LOW_AMP", "HIGH_AMP", "AMP_UNSPECIFIED"))):
            matrix = rows.groupby("person_id")[f"{g}_{pooled}"].max().fillna(0) if f"{g}_{pooled}" in rows else 0
            differ = int(out[[f"{g}_{k}" for k in classes]].max(axis=1).ne(matrix).sum())
            if differ:
                raise ValueError(f"{g}_{pooled}: CNV file and somatic matrix disagree in {differ} patients")
    return out


def strict_calls(d):
    """Add calls that need evidence of losing both copies, or of high-level amplification.

    ``<GENE>_two_hit``: two-copy deletion, or a mutation or structural variant plus a one-copy deletion. ``TP53_strict``
    also counts a mutation alone. ``tp53_rb1_strict``: TP53_strict and RB1_two_hit. ``AR_high``: high-level amplification.
    A deletion or amplification with no copy level makes an otherwise unmet call missing, unless another row of the
    same report gives the level. Phase and variant
    pathogenicity are unknown, so a "hit" may be a variant of uncertain significance.
    """
    d = d.copy()
    col = lambda name: d[name] if name in d else pd.Series(0., index=d.index)  # noqa: E731
    for g in ("TP53", "RB1", "PTEN"):
        event = pd.concat([col(f"{g}_SNV"), col(f"{g}_SV")], axis=1)
        hit = event.max(axis=1).eq(1)
        met = d[f"{g}_DEL2"].eq(1) | (hit & d[f"{g}_DEL1"].eq(1))
        unclear = (d[f"{g}_DEL_UNSPECIFIED"].eq(1) & d[f"{g}_DEL1"].ne(1)) | event.isna().any(axis=1)
        d[f"{g}_two_hit"] = np.select([met, unclear], [1., np.nan], 0.)
    mutated = col("TP53_SNV")
    d["TP53_strict"] = d.TP53_two_hit.mask(mutated.eq(1), 1.)
    d["tp53_rb1_strict"] = at_least(d, ["TP53_strict", "RB1_two_hit"], 2)
    d["AR_high"] = np.select([d.AR_HIGH_AMP.eq(1), d.AR_AMP_UNSPECIFIED.eq(1) & d.AR_LOW_AMP.ne(1)], [1., np.nan], 0.)
    return d


def copy_state(d, gene):
    """0 no deletion, 1 one-copy, 2 two-copy; missing if the call gives no copy level."""
    return pd.Series(np.select([d[f"{gene}_DEL2"].eq(1), d[f"{gene}_DEL1"].eq(1), d[f"{gene}_DEL_UNSPECIFIED"].eq(1)],
                               [2., 1., np.nan], 0.), index=d.index)


def panel_dummies(version, *, min_patients=50):
    """0/1 columns for panel versions with enough patients; the most common, pooled with rare ones, is the reference."""
    v = version.astype("string").str.strip().fillna("unknown")
    counts = v.value_counts()
    return pd.DataFrame({f"panel_{k}": v.eq(k).astype(float) for k in counts.index[1:] if counts[k] >= min_patients},
                        index=version.index)


# ---------------------------------------------------------------- models
def informative(d, outcomes, adjusters):
    """Leave out patients in any level of a 0/1 adjuster where an outcome never varies, e.g. a panel version that never
    called the gene. They carry no information about the score given that adjuster (its coefficient would be infinite).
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


def compare_slopes(d, first, second, adjusters=(), *, min_events=5):
    """Ratio of the ORs per SD for two outcomes in the same patients (those with both known).

    The two fits share patients, so the variance of the log-ratio is the robust one from their joint influence functions.
    """
    d = d[d[first].notna() & d[second].notna()]
    d, left_out = informative(d, [first, second], adjusters)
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
            "ratio_high": np.exp(log_ratio + Z95 * se), "p": 2 * stats.norm.sf(abs(log_ratio / se)), "note": left_out}


def compare_groups(first, second):
    """Ratio of two ORs estimated in separate patients (two ``score_or`` results)."""
    if not (np.isfinite(first["odds_ratio"]) and np.isfinite(second["odds_ratio"])):
        return dict(or_ratio=np.nan, ratio_low=np.nan, ratio_high=np.nan, p=np.nan)
    b = np.log(first["odds_ratio"] / second["odds_ratio"])
    se = np.sqrt(sum((np.log(r["or_high"] / r["or_low"]) / (2 * Z95)) ** 2 for r in (first, second)))
    return dict(or_ratio=np.exp(b), ratio_low=np.exp(b - Z95 * se), ratio_high=np.exp(b + Z95 * se),
                p=2 * stats.norm.sf(abs(b / se)))


def head_to_head(d, first, second):
    """Patients with exactly one of the two alterations; ``first_only`` is 1 for the first. Also counts dropped overlap."""
    known = d[d[first].notna() & d[second].notna()]
    only = known[known[first].ne(known[second])].copy()
    only["first_only"] = only[first].astype(float)
    return only, int((known[first].eq(1) & known[second].eq(1)).sum())


def score_beyond_genotype(d, outcome, genotype, *, min_events=5):
    """``outcome`` on the score alone, the genotype alone and both: OR for each term, with Wald CIs.

    The likelihood-ratio p is for adding the score to the genotype, or the genotype to the score.
    """
    d = d[d[list(genotype)].notna().all(axis=1)]
    y, z = d[outcome].to_numpy(float), d[["risk_z"]].to_numpy(float)
    genotype = [g for g in genotype if d[g].nunique() > 1]
    x = d[genotype].to_numpy(float)
    base = dict(n=len(d), events=int(y.sum()))
    empty = dict(odds_ratio=np.nan, or_low=np.nan, or_high=np.nan, p=np.nan)
    if not genotype or min(y.sum(), len(y) - y.sum()) < max(min_events, 5 * (1 + len(genotype))):
        return pd.DataFrame([dict(model="both", term="score", **base, **empty, note="too few events or genotype constant")])
    designs = {"score alone": (z, ["score"]), "genotype alone": (x, genotype), "both": (np.column_stack([z, x]), ["score", *genotype])}
    fits = {k: logistic(y, v[0]) for k, v in designs.items()}
    rows = []
    for name, (_, terms) in designs.items():
        for i, term in enumerate(terms, start=1):
            f = fits[name]
            if f is None or abs(f[0][i]) > 15 or not 0 < f[1][i, i] < 100:
                rows.append(dict(model=name, term=term, **base, **empty, note="separated or did not converge"))
                continue
            b, se = f[0][i], np.sqrt(f[1][i, i])
            p = 2 * stats.norm.sf(abs(b / se))
            if name == "both" and term == "score" and fits["genotype alone"] is not None:
                p = stats.chi2.sf(max(0, 2 * (f[2] - fits["genotype alone"][2])), 1)
            rows.append(dict(model=name, term=term, **base, odds_ratio=np.exp(b), or_low=np.exp(b - Z95 * se),
                             or_high=np.exp(b + Z95 * se), p=p, note=""))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- scans
def benjamini_hochberg(p):
    """FDR q values; missing p stay missing and do not count as tests."""
    p = pd.Series(p, dtype=float)
    ok = p.dropna().sort_values(ascending=False)
    q = (ok * len(ok) / np.arange(len(ok), 0, -1)).cummin().clip(upper=1)
    return q.reindex(p.index)


def gene_scan(d, features, adjusters, *, min_altered=20):
    """Score OR for each gene altered (and unaltered) in at least ``min_altered`` patients, ranked, with FDR."""
    kept = [f for f in features if min(d[f].eq(1).sum(), d[f].eq(0).sum()) >= min_altered]
    out = pd.DataFrame([dict(feature=f, **adjusted_or(d, f, adjusters)) for f in kept])
    if out.empty:
        return out
    out["q"] = benjamini_hochberg(out.p)
    out["rank"] = out.odds_ratio.rank(ascending=False, method="min")
    return out.sort_values("rank").reset_index(drop=True)


def similar_pairs(d, features, target, adjusters, *, total=None, tolerance=.25, max_pairs=2000, seed=0):
    """Score OR for gene pairs co-altered about as often as ``target`` (a tuple of two features).

    Pairs containing either target gene are left out, since they would partly repeat the target. With ``total`` (a
    column counting altered genes) each fit, the target's included, also adjusts for log(1 + altered genes other than
    the pair). Returns the target's row and the comparison pairs; a random ``max_pairs`` are fitted if there are more.
    """
    x = d[list(features)].eq(1).to_numpy(float)
    index = {f: i for i, f in enumerate(features)}
    joint = x.T @ x
    wanted = joint[index[target[0]], index[target[1]]]
    pairs = [(a, b) for a, b in combinations(features, 2) if not {a, b} & set(target)
             and abs(joint[index[a], index[b]] - wanted) <= tolerance * wanted]
    available = len(pairs)
    if available > max_pairs:
        pairs = [pairs[i] for i in np.random.default_rng(seed).choice(available, max_pairs, replace=False)]

    def fit(a, b):
        g = d.assign(pair=x[:, index[a]] * x[:, index[b]])
        extra = []
        if total is not None:
            g["pair_other"] = np.log1p(g[total] - x[:, index[a]] - x[:, index[b]])
            extra = ["pair_other"]
        return dict(first=a, second=b, **adjusted_or(g, "pair", [*adjusters, *extra]))
    return fit(*target), pd.DataFrame([fit(a, b) for a, b in pairs]), available


# ---------------------------------------------------------------- fixed reading rules
def reading_genomics(target, ratio):
    """``target``: OR for TP53 + RB1. ``ratio``: that OR over the one for AR amplification."""
    if not np.isfinite(target["odds_ratio"]):
        return "not estimable"
    if target["or_low"] <= 1:
        return "no clear association with TP53 + RB1"
    if ratio["ratio_low"] > 1:
        return "associated with TP53 + RB1, more than with AR amplification"
    return "associated with TP53 + RB1, but not shown to be specific"


def reading_head_to_head(r):
    if not np.isfinite(r["odds_ratio"]):
        return "not estimable"
    if r["or_low"] > 1:
        return "score higher with TP53 + RB1 than with AR amplification"
    if r["or_high"] < 1:
        return "score higher with AR amplification than with TP53 + RB1"
    return "inconclusive: groups not separated"


def reading_beyond_genotype(r):
    if not np.isfinite(r["odds_ratio"]):
        return "not estimable"
    return "score adds to TP53/RB1 status" if r["or_low"] > 1 else "not shown to add to TP53/RB1 status"


def reading_dosage(one_vs_intact, two_vs_one):
    if not np.isfinite(two_vs_one["odds_ratio"]):
        return "not estimable"
    if two_vs_one["or_low"] > 1:
        return "score higher with two-copy than one-copy loss: fits RB1 loss itself"
    if one_vs_intact["or_low"] > 1:
        return "score already higher with one-copy loss, no clear further rise: fits general instability or purity"
    return "inconclusive"
