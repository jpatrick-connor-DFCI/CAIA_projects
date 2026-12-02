# IHC calls for prostate OncoPanel specimens (NEPC project)

**Question:** among OncoPanel specimens with CANCER_TYPE "Prostate Cancer", how many have a pathology report for that exact specimen, how many are neuroendocrine (NE) positive by IHC, and how many look like NEPC?

Built 2026-11-17. Synthetic data with synthetic identifiers.

## Results

These counts come from the original extraction, which is the logic in this folder.

| Step | Specimens | Patients |
|---|---|---|
| OncoPanel, `CDM_SPEC_CON` CANCER_TYPE = Prostate Cancer | 1,095 | 1,063 |
| Pathology report found for the sequenced block (**retained**) | **1,004** | **979** |
| Any NE stain done (synaptophysin, chromogranin, INSM1 or CD56) | 116 | 115 |
| **NE positive** (one or more of those four positive) | **55** | **54** |
| **NEPC-like** (NE positive, AR axis negative, no AR-axis marker positive) | **17** | **17** |
| NE positive, AR axis positive (amphicrine) | 27 | 27 |
| NE positive, AR axis not stained | 11 | 11 |

"AR axis" means AR, PSA, NKX3.1, PSAP, PSMA or prostein (P501S).

**Agreement with the OncoPanel diagnosis label:** 25 matched specimens are labelled small-cell or NE in `ORIGINAL_PATH_DIAGNOSIS`. 21 of them are NE positive by IHC and 12 are NEPC-like. The rest usually lack an AR-axis stain or have no stain recorded. Separately, 5 specimens labelled adenocarcinoma come out NEPC-like by IHC.

**The NEPC count depends on the definition:**
- Strict IHC definition: 17.
- Adding the genomics small-cell / NE label: about 22.
- NE positive by IHC or small-cell / NE histology on the report: 61 patients.

The specimen table carries every flag needed to apply any of these.

## Files
| File | One row per | Contents |
|---|---|---|
| `oncopanel_prostate_specimen_ihc.csv` | sequenced specimen (1,095) | SAMPLE_ID, block and matched pathology accession, `path_matched`, OncoPanel diagnosis and `NE_label_oncopanel`, pathology organ / histology, `ihc_phenotype`, flags (`NEPC_ihc`, `amphicrine_ihc`, `NE_stained`, `NE_any_pos`, `ARaxis_any_pos`, `ARaxis_any_neg`, `NE_histology`), Ki-67 %, and one call per marker (see below) |
| `oncopanel_prostate_ihc_long.csv` | stain mention on a matched report (1,013) | marker, result, qualifier, %, lesional / background target, and `RAW_TEXT`, the source sentence, for checking each call |
| `extract_prostate_ihc.py` | | Step 1: extracts prostate and NE IHC for patients with registry C61 or malignant prostate pathology, and writes `intermediate/` |
| `oncopanel_ihc.py` | | Step 2: matches OncoPanel specimens to their pathology report and builds the two CSVs in `results/` |
| `paths.py` | | Default input / output locations (cluster layout) and their environment overrides |
| `intermediate/` | | Step 1 output for all prostate cancer patients and all stained specimens, kept for re-use |

**Locations (cluster).** Outputs: `/data/gusev/USERS/jpconnor/data/CAIA/COMPASS/ihc_extraction/`, with
`intermediate/` (`prostate_cohort.parquet`, `prostate_ihc_long.parquet`, `prostate_ihc_specimen_all.parquet`) and
`results/` (the two CSVs). Inputs: `/data/gusev/USERS/jpconnor/data/PROFILE_DATA/pathology_extracts/` (`ihc`, `samples`)
and `PROFILE_DATA/parquet/` (`CDM_SPEC_CON_ids`, `IDM_CARG_DIAGNOSIS`). Override with `COMPASS_IHC_EXTRACTION_ROOT`,
`PROFILE_PATHOLOGY_EXTRACTS` and `PROFILE_PARQUET_DIR`.

**Pipeline use.** The COMPASS notebooks do not run this code or read any raw data. Testing notebook
`COMPASS/notebooks/testing/11_prostate_ihc_extraction.ipynb` and `ihc_lr.py` (notebook
`manuscript/05_LR_for_IHC.ipynb`) read only the two pre-existing step-2 CSVs in
`ihc_extraction/results/`. The LR outcomes come from matched specimens only, dated by the earliest lesional
`specimen_date`:
- `ihc_any`: >=1 lesional row in the long CSV, so Ki-67-only workups count;
- `ne_marker_pos`: `NE_any_pos`;
- `ne_pos_ar_neg`: strict `NEPC_ihc` only. It is a subset of `NE_any_pos`, so it shares `ne_marker_pos`'s population with fewer events;
- `ne_marker_pos_wo_ne_pos_ar_neg`: `NE_any_pos` with the NE+/AR- group removed, the NE analogue of the `ar_marker_neg` rule: patients whose
  earliest future NE marker-positive specimen is NE+/AR- (same-date ties count as NE+/AR- first), or who have an undated
  NE+/AR- specimen, are excluded (audit reason `ne_pos_ar_neg_before_ne_marker_pos`);
- `ar_marker_neg`: `ARaxis_any_neg & ~ARaxis_any_pos`, i.e. >=1 AR-axis marker negative and none positive, whatever the NE
  stains show. A prior AR marker-negative specimen excludes the patient from this fit, as a prior NE marker-positive one does from the
  two NE fits. So does NE+/AR- (`NEPC_ihc`) IHC before AR marker-negative: the patient's earliest AR marker-negative specimen in the
  window is NE+/AR- (same-date ties count as NE+/AR- first), or an NE+/AR- specimen is undated. A pure AR marker-negative
  specimen before a later NE+/AR- one is still an event. The survival analysis applies the same exclusion
  (audit reason `ne_pos_ar_neg_before_ar_marker_neg`).

By default (`ONCOPANEL_ONLY = True`) the LR analyses only scored patients among the `MRN_INT`s of
`oncopanel_prostate_specimen_ihc.csv`, matched to a report or not. Setting it to `False` uses all scored patients.

The two modules are the original scripts, logic unchanged, wrapped in `run()` functions with configurable paths.
The only additions are guards against an empty supplement re-parse and missing marker columns. So the pre-existing
CSVs and the counts above are what this code produces. Known limits of the original logic, kept on purpose:
- the supplement parser reads "staining" / "expression" right after a marker as positive. For example, "PSMA
  staining is negative" is read as positive, and so is "Loss of PTEN expression";
- a discordant marker counts as neither positive nor negative in the NE / AR-axis flags;
- the NE histology flag is a plain text match, so "non-small cell" and negated phrases also match.

To rerun from the repository root (needs polars >= 1.24; this overwrites `intermediate/` and `results/`):
```bash
python -m COMPASS.prostate_ihc.extract_prostate_ihc && python -m COMPASS.prostate_ihc.oncopanel_ihc
```

**Marker calls:** positive, negative, discordant (both on the same report) or equivocal; RB1 and PTEN use retained / lost. Only tumour (lesional) IHC stains count, and all parts of the matched report are combined. The markers are:
- **AR axis:** AR, PSA, NKX3.1, PSAP, PSMA, prostein, ERG
- **NE:** synaptophysin, chromogranin, INSM1, CD56, ASCL1, NEUROD1, DLL3, SSTR2, TTF-1, YAP1, SOX2
- **Tumour suppressors:** RB1, p53, PTEN
- **Basal:** p63, 34βE12, CK5/6, PIN4
- **Other:** AMACR, GATA3, CK7, CK20, Ki-67

## Methods
- **Specimen matching.** `BLOCK_ACCESSION_NBR` is normalised (dashes removed, leading zeros stripped) and joined on accession and patient. The pathology `ACCESSION` or `OUTSIDE_SPECIMEN_ID` can match. The letter after the year is ignored, because newer pathology reports omit it (BS-23-**W**46905 is written BS-23-46905); without this, 311 more specimens would go unmatched. Of the 91 still unmatched, most are blocks with no report in the pathology extract, such as 2014–2016 cases and outside slides.
- **IHC source.** Calls come from the rule-based pathology extraction (`PROFILE_DATA/pathology_extracts/ihc.parquet`). It was about 93% precise with about 80% line recall on development review, not against a hand-labelled gold standard. Flow cytometry rows are excluded. AMACR, PSMA, PTEN and spelled-out PSA are not named by the extractor; they are recovered by re-parsing the same source sentences (`source == 'supplement'`).

## Caveats
- **Calls are per report, not per tissue core.** A specimen counts as NE positive if any part of the matched report has an NE-positive stain. That part may not be the exact block that was sequenced.
- **Weak staining.** Focal or weak staining counts as positive; see `qualifier` and `RAW_TEXT`.
- **No NE stain means not tested.** Most specimens (888) had no NE stain at all, so "not NE positive" usually means not tested, not negative.

## v2 extraction (notebook `manuscript/05a_LR_for_IHC_v2.ipynb`)
v2 sits beside v1 and changes nothing in it: v1 code, CSVs, notebook 05 and Fig 6 are unchanged. **v2 reads no raw
data.** Step 1 reads v1's `intermediate/prostate_cohort.parquet` and `intermediate/prostate_ihc_long.parquet` (the
cohort, every stained report line, and each stained part's histology and diagnosis text). Step 2 takes the OncoPanel
specimens and report matching (base columns only) from v1's `results/oncopanel_prostate_specimen_ihc.csv`, so the
population is v1's; 05a checks it. Only the IHC calls are extracted more broadly:

- **Markers.** NE adds ASCL1, NEUROD1 and DLL3, synonyms (SYP, CgA, NCAM / CD56, MASH1, …) and group statements
  ("neuroendocrine markers are positive"). The AR axis adds HOXB13, synonyms (androgen receptor, KLK3, PrAP, FOLH1,
  P501S, …) and "prostatic markers".
- **Parser.** A fixed polarity parser (`polarity_v2`) reads forward ("X is negative"), governing ("negative for X, Y"),
  symbol ("X(+)") and noun ("X staining is negative", "loss of X expression") forms. Pending or "performed" gives no
  call. Background or benign cells give no lesional call. Sentences from prior reports ("previous", "history of",
  "see report") are skipped. Serum PSA is skipped in diagnosis text.
- **Text.** v2 re-parses v1's stain lines (`source == 'v2_line'`; v1's `supplement` rows are dropped and re-derived)
  and the part's diagnosis text (`v2_diagnosis`, skipping sentences already in a stain line). Extractor rows win on
  the same line and marker.
- **NE histology.** Small-cell / NE carcinoma or neuroendocrine differentiation on a part (negated and "non-small
  cell" phrases excluded) counts as NE positive (`NE_histology_v2`, `target == 'histology'`).
- **Weak or focal AR-axis staining** is neutral. It neither blocks nor makes an AR-negative call.
- **Unit.** Each report part is called separately (`oncopanel_prostate_part_ihc.csv`). A specimen is flagged if any
  part is. NE+/AR- (`NE_pos_AR_neg_v2`) needs both calls **in the same part**. Within a part, an AR-axis marker that
  is both strongly positive and negative is discordant and counts as neither.

Specimen flags: `NE_marker_pos_v2`, `NE_histology_v2`, `NE_pos_v2` (marker or histology), `NE_stained_v2`,
`ARaxis_any_pos_v2`, `ARaxis_any_neg_v2`, `AR_marker_neg_v2`, `NE_pos_AR_neg_v2`, `amphicrine_v2`, plus `n_parts_v2`,
`ihc_phenotype_v2` and per-marker calls pooled across parts. In 05a the outcome keys keep their names:
`ne_marker_pos` = `NE_pos_v2`, `ne_pos_ar_neg` = `NE_pos_AR_neg_v2`, `ar_marker_neg` = `AR_marker_neg_v2`. Specimens
with NE histology and no stain are dated by the histology part.

**Coverage limit** (approved 2026-12-01). The intermediate files hold diagnosis text and histology only for parts with
at least one v1 panel stain row, and only lines on which v1 kept a stain row. A part with NE histology but no stain is
not seen, and a line where the extractor found only non-panel markers is not re-parsed.

Outputs go to `ihc_extraction/v2/{intermediate,results,lr}` (override `COMPASS_IHC_EXTRACTION_V2_ROOT`). 05a builds
steps 1–2 when they are missing (`REBUILD_V2`), or run them from the repository root:
```bash
python -m COMPASS.prostate_ihc.extract_prostate_ihc_v2 && python -m COMPASS.prostate_ihc.oncopanel_ihc_v2
```
