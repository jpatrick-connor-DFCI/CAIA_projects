"""Odds ratios behind panels a and b of the alternative Figure 6 (notebook manuscript/05_NE_specificity).

IHC rows come from ``figure6.association_table``: four outcomes in all scored patients (as in Figure 6), then
NE-positive IHC in patients with any lineage-panel IHC and in patients with an NE stain. Genomic rows are TP53, RB1,
PTEN and two or more of the three, on the sequencing-report clock, adjusted for log(1 + number of other altered genes)
as a proxy for genome instability. IHC rows are unadjusted. All are per SD of the score in all scored patients of that
clock and landmark. Frames passed in hold PHI; the exported table is aggregate.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import figure6 as f6
from .genomic_testing import genomic_outcomes
from .ihc_testing_bias import score_or

FIGURE = "06_ne_specificity"
TABLE_FILE = "odds_ratios.csv"
GENES = ("TP53_ANY", "RB1_ANY", "PTEN_ANY")
GENOMIC_ROWS = {"TP53_ANY": "TP53", "RB1_ANY": "RB1", "PTEN_ANY": "PTEN", "two_of_three": "2+ of TP53, RB1 and PTEN"}
ADJUSTER = "log_other_genes"                # log(1 + genes altered other than TP53, RB1 and PTEN)
ADJUSTED_FOR = "other_altered_genes"        # value of the table's `adjusted_for`; the figure refuses rows without it
IHC_ROWS = [("all_scored", outcome) for outcome in f6.PREDICTION_OUTCOMES] + [
    ("ihc_tested", "ne_ihc_positive"), ("ne_tested", "ne_ihc_positive")]
COLUMNS = ["clock", "population", "outcome", "label", "landmark_days", "n", "events", "odds_ratio", "or_low", "or_high",
           "p_lrt", "adjusted_for", "fit_note", "high_n", "high_N", "high_pct", "low_n", "low_N", "low_pct"]


def genomic_patients(km, calls, *, landmarks=(0, 180), endpoint="platinum", family="xgboost_cox", tail_fraction=.20):
    """Sequencing-clock scores (notebook 04's ``transfer_km_patients.csv``) joined to each patient's gene calls.

    ``calls`` is indexed by patient, with 0/1/missing for every gene in the matrix: those other than ``GENES`` are
    counted for the adjustment. Notebook 04 saved the same calls for ``GENES`` with missing as 0; a difference means the two notebooks read different data and is an error.
    """
    d = km[km.clock.eq("sequencing")]
    scores, _ = f6.prepare_scores(d.assign(config="both"), landmarks=landmarks, endpoint=endpoint, family=family,
                                  tail_fraction=tail_fraction)
    saved = d[d.endpoint.eq(endpoint) & d.model_family.eq(family)][["person_id", "landmark_days", *GENES]].rename(
        columns={"person_id": "DFCI_MRN", **{g: g + "_saved" for g in GENES}})
    saved = saved.astype({"DFCI_MRN": "int64", "landmark_days": scores.landmark_days.dtype})
    out = scores.merge(saved, on=["DFCI_MRN", "landmark_days"], how="left", validate="one_to_one")
    unread = ~out.DFCI_MRN.isin(calls.index)
    if unread.any():
        raise ValueError(f"{int(unread.sum())} scored rows have no sequencing report. Rerun notebook 04 on this data.")
    others = [c for c in calls.columns if c not in GENES]
    if not others:
        raise ValueError("No genes other than TP53, RB1 and PTEN to adjust for: pass every gene in the somatic matrix.")
    genes = genomic_outcomes(calls[list(GENES)])
    genes[ADJUSTER] = np.log1p(calls[others].eq(1).sum(axis=1))
    out = out.merge(genes, left_on="DFCI_MRN", right_index=True, how="left",
                    validate="many_to_one")
    for g in GENES:
        differ = out[g].fillna(0).ne(out[g + "_saved"].fillna(0))
        if differ.any():
            raise ValueError(f"{g}: {int(differ.sum())} rows disagree with notebook 04. Rerun it on this data.")
    return out.drop(columns=[g + "_saved" for g in GENES])


def genomic_associations(patients, *, min_events=5):
    """One adjusted OR per landmark and alteration; patients whose missing genes could change the call are left out.

    Counts and the percentages in the top and bottom score groups are as observed, not adjusted.
    """
    rows = []
    for lm, p in patients.groupby("landmark_days", sort=True):
        for outcome, label in GENOMIC_ROWS.items():
            g = p[p[outcome].notna()]
            fit = score_or(g, outcome, [ADJUSTER], min_events=min_events)
            row = dict(landmark_days=lm, population="sequenced", outcome=outcome, label=label, adjusted_for=ADJUSTED_FOR,
                       p_lrt=fit.pop("p"), fit_note=fit.pop("note"), **fit)
            for group, prefix in (("top", "high"), ("bottom", "low")):
                q = g[g.risk_group.eq(group)]
                row.update({f"{prefix}_{k}": v for k, v in f6.percentage(int(q[outcome].sum()), len(q)).items()})
            rows.append(row)
    return pd.DataFrame(rows)


def odds_ratio_table(associations, genomic, *, landmarks=(0, 180)):
    """The figure's rows in display order: IHC on the ADT clock, then alterations on the sequencing clock."""
    keys = [(p, o, lm) for p, o in IHC_ROWS for lm in landmarks]
    ihc = associations.set_index(["population", "outcome", "landmark_days"]).loc[keys].reset_index()
    genes = genomic.set_index(["outcome", "landmark_days"]).loc[
        [(o, lm) for o in GENOMIC_ROWS for lm in landmarks]].reset_index()
    return pd.concat([ihc.assign(clock="adt", adjusted_for="none")[COLUMNS], genes.assign(clock="sequencing")[COLUMNS]], ignore_index=True)


def export(directory, table, **metadata):
    """The aggregate table, then a checksummed ``figure_manifest.json`` (written last)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "figure_manifest.json").unlink(missing_ok=True)
    table.to_csv(directory / TABLE_FILE, index=False)
    manifest = {"schema_version": 1, "status": "complete", "figure": FIGURE, **metadata, "files": [
        {"name": TABLE_FILE, "md5": hashlib.md5((directory / TABLE_FILE).read_bytes()).hexdigest()}]}
    temporary = directory / "figure_manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2, default=str))
    temporary.replace(directory / "figure_manifest.json")
    return manifest
