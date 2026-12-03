"""Table 1: DFCI analysis cohort plus every federated site, from aggregates.

The DFCI column is computed here from the Stage-2 longitudinal CSV: every
patient in it, i.e. the 2,287-patient analysis cohort the federated transfer
evaluates (Figure 5). The federated columns are read from the
``followup_summary`` Rhino app's ``site_characteristics.csv`` and
``followup_summary.csv`` (caia-project-compass/rhino_scripts/followup_summary),
which report each site's landmark-0 cohort.

Definitions match the federated app wherever both have the data:

- Age at ADT: type-7 quartiles (``AGE_AT_TREATMENTSTART``).
- Follow-up: days from ADT to last contact (OncDRS last-alive date, so death
  and loss to follow-up both end follow-up), or to the platinum date when that
  is later or last contact is missing. Type-7 quartiles of observed follow-up.
- Race and ethnicity: as recorded in the demographics file; missing is Unknown.
- Deaths: ``DEATH``.
- Events: dated after ADT day 0, not capped at the modeling horizon.

DFCI-only rows: Gleason score before ADT (closest score available before ADT
day 0), NEPC (pathology tiers 1-3) and AVPC events. They are not in the
federated schema.

Two steps, because the PROFILE and federated outputs live in different places:

1. On the cluster, notebook 04 runs :func:`export_dfci`, which writes the
   aggregate DFCI rows (``table1_dfci_long.csv``; no patient-level data).
2. Locally, once the federated and PROFILE outputs are synced, merge::

       python -m COMPASS.federated_models.table1_per_site \\
           --dfci-long <synced OUTPUT_DIR>/table1/table1_dfci_long.csv \\
           --federated-dir <followup_summary output>/adt \\
           --output-dir <ADT_figure_data>/table1

   ``--data`` (the Stage-2 CSV) can replace ``--dfci-long`` where both are
   available.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ID = "DFCI_MRN"
UNKNOWN = "Unknown"
QUARTILES = (("q1", .25), ("median", .5), ("q3", .75))
DAYS_PER_YEAR = 365.25
DFCI_SITE = "DFCI (PROFILE analysis cohort)"
PATIENT_COLUMNS = [ID, "TREATMENT_ANCHOR_DATE", "AGE_AT_TREATMENTSTART", "LAST_CONTACT_DATE",
                   "DEATH", "PLATINUM", "PLATINUM_DATE"]
DFCI_EVENTS = {"platinum_events": ("PLATINUM", "PLATINUM_DATE"),
               "nepc_t1_t3_events": ("NEPC_T1_T2_T3", "NEPC_T1_T2_T3_DATE"),
               "avpc_events": ("AVPC", "AVPC_DATE")}
GLEASON_LEVELS = ("Gleason <=6", "Gleason 7", "Gleason 8-10")
LONG_COLUMNS = ["scope", "site_name", "characteristic", "level", "n", "denominator", "percent",
                "q1", "median", "q3", "status"]
# Display order of the wide table; anything else follows alphabetically.
CHARACTERISTIC_ORDER = ["patients", "age_at_adt_years", "followup_years", "race", "ethnicity",
                        "gleason_before_adt", "deceased", "platinum_events", "nepc_t1_t3_events",
                        "avpc_events"]


def _quartiles(values) -> dict:
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {name: np.nan for name, _ in QUARTILES}
    return dict(zip([n for n, _ in QUARTILES],
                    np.quantile(values, [q for _, q in QUARTILES], method="linear")))


def _dates(values) -> pd.Series:
    return pd.to_datetime(values, errors="coerce", format="mixed")


def _flag(values) -> pd.Series:
    return pd.to_numeric(values, errors="coerce").eq(1)


def read_patients(path) -> pd.DataFrame:
    """One row per patient from the Stage-2 CSV; conflicting patient rows are an error."""
    wanted = set(PATIENT_COLUMNS) | {c for pair in DFCI_EVENTS.values() for c in pair}
    if str(path).endswith((".parquet", ".pq")):
        frame = pd.read_parquet(path)
        frame = frame[[c for c in frame if c in wanted]]
    else:
        frame = pd.read_csv(path, usecols=lambda c: c in wanted, low_memory=False)
    missing = sorted(set(PATIENT_COLUMNS) - set(frame))
    if missing:
        raise ValueError(f"{path} is missing {missing}")
    frame[ID] = pd.to_numeric(frame[ID], errors="raise").astype(int)
    if frame.groupby(ID).nunique(dropna=False).gt(1).any().any():
        raise ValueError("Conflicting patient-level values in the Stage-2 data")
    return frame.drop_duplicates(ID).reset_index(drop=True)


def read_demographics(path) -> pd.DataFrame:
    """``DFCI_MRN`` plus race and/or ethnicity columns (names matched case-insensitively)."""
    frame = pd.read_parquet(path) if str(path).endswith((".parquet", ".pq")) else pd.read_csv(path)
    lower = {c.lower(): c for c in frame}
    columns = {name: lower[name] for name in ("race", "ethnicity") if name in lower}
    if ID.lower() not in lower or not columns:
        raise ValueError("Demographics file needs DFCI_MRN and a race and/or ethnicity column")
    out = frame[[lower[ID.lower()], *columns.values()]].rename(
        columns={lower[ID.lower()]: ID, **{v: k for k, v in columns.items()}})
    out[ID] = pd.to_numeric(out[ID], errors="raise").astype(int)
    if out.groupby(ID).nunique(dropna=True).gt(1).any().any():
        raise ValueError("Conflicting race/ethnicity values for a patient")
    return out.groupby(ID, as_index=False).first()


def gleason_before_adt(patients: pd.DataFrame, gleason: pd.DataFrame) -> pd.Series:
    """Closest Gleason score available before ADT day 0 (as in the landmark-0 inputs)."""
    from COMPASS.federated_models import federated_clinical_comparison as fcc
    cut = patients[[ID, "TREATMENT_ANCHOR_DATE"]].copy()
    cut["_landmark_date"] = _dates(cut.pop("TREATMENT_ANCHOR_DATE")) - pd.to_timedelta(1, unit="D")
    selected = fcc.sg.closest_available_by_landmark(
        gleason, cut, date_col="gleason_date", available_date_col=fcc.sg.GLEASON_AVAILABLE_DATE,
        value_cols=[fcc.sg.GLEASON_FEATURE])
    return pd.to_numeric(selected[fcc.sg.GLEASON_FEATURE], errors="coerce").reindex(patients[ID])


def _gleason_level(score) -> str:
    if not np.isfinite(score) or score != np.floor(score) or not 2 <= score <= 10:
        return UNKNOWN
    return GLEASON_LEVELS[0] if score <= 6 else GLEASON_LEVELS[1] if score == 7 else GLEASON_LEVELS[2]


def dfci_rows(patients: pd.DataFrame, demographics: pd.DataFrame | None = None,
              gleason: pd.Series | None = None) -> pd.DataFrame:
    """Long Table 1 rows for the DFCI analysis cohort."""
    p = patients.copy()
    n = len(p)
    anchor = _dates(p.TREATMENT_ANCHOR_DATE)
    days = lambda col: (_dates(p[col]) - anchor).dt.days.astype(float)
    rows = [dict(characteristic="patients", level="", n=n, status="ok")]
    age = pd.to_numeric(p.AGE_AT_TREATMENTSTART, errors="coerce")
    rows.append(dict(characteristic="age_at_adt_years", level="", n=int(age.notna().sum()),
                     status="ok", **_quartiles(age)))
    platinum_days = days("PLATINUM_DATE").where(_flag(p.PLATINUM))
    end = days("LAST_CONTACT_DATE")
    later = platinum_days.notna() & (end.isna() | platinum_days.gt(end))
    followup = end.mask(later, platinum_days) / DAYS_PER_YEAR
    rows.append(dict(characteristic="followup_years", level="", n=int(followup.notna().sum()),
                     status="ok", **_quartiles(followup)))

    def categorical(name, values):
        text = values.astype("string").str.strip().fillna("")
        text = text.mask(text.eq(""), UNKNOWN)
        for level, count in text.value_counts().sort_index().items():
            rows.append(dict(characteristic=name, level=str(level), n=int(count), status="ok"))

    for name in ("race", "ethnicity"):
        if demographics is not None and name in demographics:
            categorical(name, p[[ID]].merge(demographics, on=ID, how="left", validate="one_to_one")[name])
        else:
            rows.append(dict(characteristic=name, level="", status="not_in_site_data"))
    if gleason is not None:
        levels = pd.Series([_gleason_level(v) for v in gleason.to_numpy(float)], dtype="string")
        categorical("gleason_before_adt", levels)
    else:
        rows.append(dict(characteristic="gleason_before_adt", level="", status="not_in_site_data"))
    rows.append(dict(characteristic="deceased", level="yes", n=int(_flag(p.DEATH).sum()), status="ok"))
    for name, (flag, date) in DFCI_EVENTS.items():
        if flag not in p or date not in p:
            rows.append(dict(characteristic=name, level="yes", status="not_in_site_data"))
            continue
        after = _flag(p[flag]) & days(date).gt(0)
        rows.append(dict(characteristic=name, level="yes", n=int(after.sum()), status="ok"))
    out = pd.DataFrame(rows).assign(scope="dfci_profile", site_name=DFCI_SITE, denominator=n)
    return _finish(out)


def federated_rows(directory) -> pd.DataFrame:
    """Per-site and pooled rows from the followup_summary app (manifest-checked)."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    files = manifest.get("output_files", {})
    if "site_characteristics.csv" not in files:
        raise ValueError(f"{directory} predates the Table 1 characteristics; rerun followup_summary")
    import hashlib
    for name, entry in files.items():
        if hashlib.sha256((directory / entry["path"]).read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"{name} does not match its manifest checksum")
    chars = pd.read_csv(directory / "site_characteristics.csv", keep_default_na=False,
                        na_values=[""])
    chars["level"] = chars["level"].fillna("")
    chars["site_name"] = chars["site_name"].fillna("")
    follow = pd.read_csv(directory / "followup_summary.csv")
    follow["site_name"] = follow["site_name"].fillna("")
    follow = follow.rename(columns={"q1_years": "q1", "median_years": "median", "q3_years": "q3",
                                    "n_patients": "n"})
    follow = follow.assign(characteristic="followup_years", level="")
    if "status" not in follow:
        follow["status"] = np.where(follow.n.gt(0), "ok", "no_patients")
    denominators = chars[chars.characteristic.eq("patients")].set_index(["scope", "site_name"]).n
    follow["denominator"] = [denominators.get((s, n), np.nan) for s, n in zip(follow.scope, follow.site_name)]
    rows = pd.concat([chars, follow[[c for c in LONG_COLUMNS if c in follow]]], ignore_index=True)
    rows["scope"] = rows.scope.map({"pooled": "federated_pooled"}).fillna(rows.scope)
    rows.loc[rows.scope.eq("federated_pooled"), "site_name"] = "Federated pooled"
    gleason_note = dict(characteristic="gleason_before_adt", level="", status="not_in_federated_schema")
    extra = [dict(gleason_note, scope=s, site_name=n) for s, n in
             rows[["scope", "site_name"]].drop_duplicates().itertuples(index=False)]
    return _finish(pd.concat([rows, pd.DataFrame(extra)], ignore_index=True))


def _finish(frame: pd.DataFrame) -> pd.DataFrame:
    for column in LONG_COLUMNS:
        if column not in frame:
            frame[column] = np.nan
    frame["n"] = pd.to_numeric(frame["n"], errors="coerce").astype("Int64")
    count_rows = ~frame.characteristic.isin(["patients", "age_at_adt_years", "followup_years"])
    frame["percent"] = np.where(count_rows & frame.n.notna(),
                                100 * frame.n.astype(float) / frame.denominator, np.nan)
    return frame[LONG_COLUMNS]


def wide_table(long: pd.DataFrame) -> pd.DataFrame:
    """Display table: one column per site, ``n (%)`` or ``median (q1-q3)``."""
    def cell(r):
        if r.status not in ("ok",) and not str(r.status).startswith("partial"):
            return "NA"
        if r.characteristic in ("age_at_adt_years", "followup_years"):
            return "NA" if pd.isna(r.median) else f"{r.median:.1f} ({r.q1:.1f}–{r.q3:.1f})"
        if r.characteristic == "patients":
            return f"{int(r.n):,}"
        return f"{int(r.n):,} ({r.percent:.1f}%)" + ("†" if str(r.status).startswith("partial") else "")
    d = long.assign(value=[cell(r) for r in long.itertuples()])
    # A site lacking a characteristic sends one blank-level placeholder; when
    # other sites report levels, the pivot's NA fill already covers it.
    has_levels = set(d.loc[d.level.ne(""), "characteristic"])
    d = d[~(d.level.eq("") & d.characteristic.isin(has_levels))]
    rank = {c: i for i, c in enumerate(CHARACTERISTIC_ORDER)}
    d["_order"] = d.characteristic.map(rank).fillna(len(rank))
    sites = list(dict.fromkeys(d.site_name))
    wide = d.pivot_table(index=["_order", "characteristic", "level"], columns="site_name",
                         values="value", aggfunc="first").reset_index()
    wide = wide.sort_values(["_order", "characteristic", "level"]).drop(columns="_order")
    wide.columns.name = None
    # Characteristics with no level rows at a site (e.g. not in data) read NA.
    return wide[["characteristic", "level", *sites]].fillna("NA")


def to_markdown(frame: pd.DataFrame) -> str:
    header = "| " + " | ".join(frame.columns) + " |"
    rule = "| " + " | ".join("---" for _ in frame.columns) + " |"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *body]) + "\n"


def dfci_table(data, *, demographics=None, gleason_path=None) -> pd.DataFrame:
    """Long aggregate rows for the DFCI column, from the Stage-2 data."""
    patients = read_patients(data)
    demo = read_demographics(demographics) if demographics else None
    gleason = None
    if gleason_path:
        from COMPASS.federated_models import federated_clinical_comparison as fcc
        gleason = gleason_before_adt(patients, fcc.sg.load_gleason(Path(gleason_path)))
    return dfci_rows(patients, demo, gleason)


def export_dfci(rows: pd.DataFrame, output_dir, sources) -> Path:
    """Cluster step: aggregate DFCI rows plus provenance, for the local merge."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out / "table1_dfci_long.csv", index=False)
    (out / "table1_dfci_sources.json").write_text(json.dumps(
        {k: (str(v) if v else None) for k, v in sources.items()}, indent=2) + "\n")
    return out / "table1_dfci_long.csv"


def read_dfci_long(path) -> pd.DataFrame:
    rows = pd.read_csv(path, keep_default_na=False, na_values=[""])
    rows["level"] = rows["level"].fillna("")
    if set(LONG_COLUMNS) - set(rows) or not rows.scope.eq("dfci_profile").all():
        raise ValueError(f"{path} is not a table1_dfci_long.csv export")
    return _finish(rows)


def build(data=None, *, dfci_long=None, demographics=None, gleason_path=None, federated_dir=None):
    if (data is None) == (dfci_long is None):
        raise ValueError("Give exactly one of data (Stage-2 CSV) or dfci_long (notebook 04 export)")
    dfci = (read_dfci_long(dfci_long) if dfci_long is not None else
            dfci_table(data, demographics=demographics, gleason_path=gleason_path))
    parts = [federated_rows(federated_dir)] if federated_dir else []
    long = pd.concat(parts + [dfci], ignore_index=True)
    return long, wide_table(long)


def export(long, wide, output_dir, sources):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    long.to_csv(out / "table1_per_site_long.csv", index=False)
    wide.to_csv(out / "table1_per_site.csv", index=False)
    note = ("\nDFCI: every patient in the Stage-2 analysis dataset. Federated sites: each site's "
            "landmark-0 cohort (followup_summary app). Follow-up ends at death or last contact, "
            "whichever came first; events are after ADT day 0, not capped. † pooled count "
            "missing at least one site (see table1_per_site_long.csv status). Gleason, NEPC and "
            "AVPC are DFCI only.\n")
    (out / "table1_per_site.md").write_text(to_markdown(wide) + note)
    (out / "table1_sources.json").write_text(json.dumps(
        {k: (str(v) if v else None) for k, v in sources.items()}, indent=2) + "\n")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", help="Stage-2 longitudinal_prediction_data_adt.csv")
    source.add_argument("--dfci-long", help="table1_dfci_long.csv written by notebook 04")
    ap.add_argument("--demographics", default=os.environ.get("COMPASS_DEMOGRAPHICS"),
                    help="DFCI_MRN + race/ethnicity file (default: $COMPASS_DEMOGRAPHICS)")
    ap.add_argument("--gleason", default=None,
                    help="Gleason timeline parquet (default: the somatic/Gleason inputs' default)")
    ap.add_argument("--no-gleason", action="store_true")
    ap.add_argument("--federated-dir", default=None,
                    help="followup_summary output directory for one analysis label")
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args(argv)
    gleason = None
    if args.data and not args.no_gleason:
        if args.gleason:
            gleason = args.gleason
        else:
            from COMPASS.federated_models import federated_clinical_comparison as fcc
            gleason = fcc.sg.DEFAULT_GLEASON_PATH
    long, wide = build(args.data, dfci_long=args.dfci_long, demographics=args.demographics,
                       gleason_path=gleason, federated_dir=args.federated_dir)
    out = export(long, wide, args.output_dir, dict(data=args.data, dfci_long=args.dfci_long,
                 demographics=args.demographics, gleason=gleason, federated_dir=args.federated_dir))
    print(wide.to_string(index=False))
    print(f"\nWrote Table 1 to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
