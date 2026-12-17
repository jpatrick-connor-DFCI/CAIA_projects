# COMPASS figures

Manuscript figures for the ADT cohort, platinum endpoint. The R stages prepare and render the manuscript figures as PDF only under
`<COMPASS_FIG_ROOT>/ADT_figures/main/` and `supplement/`.
Each render also publishes aggregate plot data and supporting statistics into
`<COMPASS_FIG_ROOT>/ADT_figures/manuscript_data/`, inside the figures repository.

## Running

1. For the standard figure groups, run `COMPASS/notebooks/manuscript/06_prep_figure_data.ipynb`.
   It calls `prepare_figure_data.py` to scan the cohort data and federated
   deliveries into Polars tables plus a manifest under `COMPASS_FIGURE_DATA_ROOT`.
2. Run the two R entry scripts (both in `COMPASS/notebooks/figures/`; the code they source
   stays in this folder):

   ```sh
   Rscript COMPASS/notebooks/figures/final_figure_data_prep.R   # R-side data prep / cache
   Rscript COMPASS/notebooks/figures/run_figure_render.R        # draw PDF figures, write figure data
   ```

   Flip the `FIGURES` toggles at the top of `figure_run.R` to run a subset, or
   override them without editing the file:

   ```sh
   COMPASS_FIGURE_GROUPS=transfer_survival,transfer_checklists Rscript COMPASS/notebooks/figures/run_figure_render.R
   ```

   **Original label set only.** Both entry scripts force `default` (`primary_label`)
   for every enabled group. `w_avpc_adj` preparation, rendering and manuscript-data
   publication are disabled, including when the shell sets
   `COMPASS_SUBTYPE_LABEL_VARIANT=both` or `w_avpc_adj`, or an existing R session
   has selected that variant. Outputs go to `ADT_figures`, with working sidecars
   in `ADT_figure_data`. Existing alternate exports are not regenerated.

   Preparation computes the source panels and tables needed by composites, but
   saves and renders only manuscript scenes. After changing the figure code, rerun
   the preparation stage before rendering so the scene cache is current.

   Mean AUC(t) panels share `MEAN_AUC_DISPLAY` in `figure_run.R`: `"ci"`
   (default) shows the supplied 95% CIs; `"values"` prints three-decimal
   estimates above bars or points instead. Figures 4 and S5 use unlabelled bars
   by default. The shared switch covers other model-performance bars, transfer
   and clinical comparisons, NEPC-tier
   validation, and the standalone ESMO figures. Missing CIs are marked
   unavailable in CI mode. Figure 06 always keeps both AUC error bars;
   other metrics' CIs retain their existing display.
   Set `MEAN_AUC_DISPLAY <- "ci"` or `MEAN_AUC_DISPLAY <- "values"` in
   `figure_run.R`, then run both stages:

   ```sh
   Rscript COMPASS/notebooks/figures/final_figure_data_prep.R
   Rscript COMPASS/notebooks/figures/run_figure_render.R
   ```

   The R switch overrides inherited `COMPASS_MEAN_AUC_DISPLAY` values, and both
   stages print the selected mode at startup. The setting is included in scene
   cache signatures; switching requires preparation before rendering. The
   standalone `ESMO_AI_Figures.R` script reads `COMPASS_MEAN_AUC_DISPLAY` directly.

The R code never calls Python. Missing or changed prepared inputs stop with a
message to rerun notebook 06.

### Manuscript data export

Run both R stages after updating the figure code. Preparation snapshots the
aggregate data with the scenes; rendering publishes the bundle even when PDFs
are already current. It works without the original patient inputs at render time.

`manuscript_data/index.csv` maps files to the final figure filenames. Each figure
has a matching directory, for example `main/02_llm_phenotyping/`, containing:

- `plot_data/`: full-precision source values for the plotted components, plus
  their axis labels and titles. Histogram exports contain bin boundaries,
  counts/densities and descriptive summaries, not individual observations.
- `statistics/`: existing supporting aggregate results, including estimates,
  supplied confidence intervals, P/q values, cohort/event denominators, cutoffs,
  exclusions and fit/bootstrap diagnostics where available. These retain
  nonsignificant and unavailable results. Figure-family source tables can include
  models or outcomes omitted from the display; IHC and NEPC-tier tables distinguish
  `shown_` from `source_` results.
- Available captions/legends, `columns.csv` (column names and types),
  `manifest.csv` (row counts and MD5 checksums), and `provenance.json`
  (preparation signature, label variant, PDF checksum and available analysis settings).

Components follow plot construction order; several components can form a lettered
panel. Supporting tables for composite checklist cards also contain the card inputs.
No new model fits, tests or confidence intervals are introduced by the export.
Patient identifiers, individual scores, raw patient tables and clinical text are
excluded. Existing working sidecars remain in `ADT_figure_data/`.

The disabled alternate label set's existing `manuscript_data/w_avpc_adj/` is not updated.
`COMPASS_MANUSCRIPT_FIG_ROOT`, if set, is the repository root for this bundle.
Subset runs update only the selected, successfully rendered groups and preserve
other figure packages; their provenance identifies the last exported preparation.
Deleted or modified exports are restored on the next render, without forcing PDF
redraws. Files previously owned by a figure's manifest are removed when no longer
produced; untracked user files are preserved.

The Figure 05 Cox-HR alternative uses three analysis sets at the 0- and
180-day landmarks: the full scored ADT cohort for the continuous XGBoost score
(per SD), the full cohort with valid pre-landmark Gleason for Gleason (per point)
on the ADT clock, and the sequenced cohort with known TP53/RB1/PTEN status for
a single TSG-count HR per additional altered gene (0–3) on the sequencing-report
clock. Each gene counts once if it has any alteration. Each
score uses the corresponding ADT-landmark model and pre-landmark laboratory
values. Score and Gleason do not require sequencing; missing Gleason does not
restrict the score or gene sets. The continuous score includes all quintiles.
Rows run in letter order: a, b, c/d/e, f/g/h. KM panels c/d/e compare score quintiles
Q1 vs Q5. Panels f/g/h show 5-year event
probabilities (`FEDERATED_TRANSFER_KM_HORIZON = 1825`) by score quintiles Q1 vs Q5 (`score_extreme`,
as in c/d/e; `probability_half=FALSE`; the `score_half` median split remains available), Gleason
≤7/≥8 and no/any TSG alteration; a group whose follow-up
never reaches sequencing +5 years is labeled "Not estimable". Cox HR cells
(panel b) are fitted whenever at least one event is observed
(`FEDERATED_TRANSFER_COX_HR_MIN_EVENTS = 1`); KM curves still need 5 events. Rerun
R preparation before rendering to rebuild the HR table and scene cache.

### Manuscript numbering

| Export | Source |
| --- | --- |
| `main/02_llm_phenotyping.pdf` – `main/05_federated_transfer_to_DFCI.pdf` | `manuscript_renders_plan()` |
| `main/06_ihc_validation.pdf` | `ihc_validation.R` (deprecated notebook `deprecated_05_LR_for_IHC`): four outcome-specific maps of binary AUC versus survival mean AUC(t), with marginal CIs; four IHC outcomes (any IHC, NE marker-positive, AR marker-negative, strict NE+/AR-) |
| `main/06_ihc_validation_v2.pdf` | `reviewer_supplements.R` (notebook `manuscript/05_IHC_v2`): candidate Figure 6 v2; (a) continuous-score ORs for subsequent lineage-panel IHC testing, NE-positive IHC, prostate-lineage loss and AR loss, with an OR (95% CI) / P (LRT) table and top/bottom-quintile n/N (%) as the rightmost columns, (b–c) ROC curves of out-of-fold LR predictions (stratified 5-fold by event status) for IHC testing and NE-positive IHC; days 0/180 |
| `supplement/S6_nepc_tier_specificity.pdf` | `nepc_tier_specificity.R` (notebook 04) |
| `supplement/S6a_nepc_tier_specificity_excluding_tier3.pdf` | `nepc_tier_specificity.R` (notebook 04) |
| `supplement/S7_metastatic_transfer.pdf` | `reviewer_supplements.R` (testing/reviewer_v3_testing.ipynb section 04): elastic-net Cox, XGBoost and dynamic DeepHit mean AUC(t) for platinum, NEPC (t1–t3) and strict AVPC in all patients and three metastatic cohorts |
| `supplement/S8_avpc_criteria.pdf` | `reviewer_supplements.R` (testing/reviewer_v3_testing.ipynb section 07): AVPC criterion counts and exact combinations, and XGBoost mean AUC(t) for strict AVPC and C1, C3, C4, C7 |
| `supplement/S9_transfer_model_comparison.pdf` | `manuscript_renders_plan()` (`federated_05_transfer_no_dfci__model_comparison`): Figure 5a's mean AUC(t) bars for all three transferred models (XGBoost, dynamic DeepHit, elastic-net Cox); Figure 5a itself shows XGBoost only |
| `supplement/S10_models_with_adjustment_terms.pdf` | `reviewer_supplements.R` (notebook `manuscript/04_federated_transfer` last section): elastic-net Cox and XGBoost with adjustment terms at inference vs the primary models without them; (a) federated held-out test mean AUC(t), platinum, trained with and without Dana-Farber, (b) DFCI transfer of the no-Dana-Farber models for platinum, NEPC (t1–t3) and strict AVPC |
| `supplement/federated_checklist_transfer/*.pdf` | Landmark × horizon checklists; AUC for platinum, NEPC tiers 1 / 1–2 / 1–3 and AVPC, KM for platinum, NEPC tiers 1–3 and AVPC (as Figure 5) |

The numbered checklist-transfer S7 and Cox-cohort S9 have been removed (S9 is now the transfer model comparison); the former
NEPC-tier S8/S7 is now S6, and the former S6 full-transfer comparison is removed. Removed numbered PDFs are archived after a successful render
of their group. The unnumbered checklist alternatives remain available. Figure 3 gives
the day-0 and day-180 univariable panels identical panel widths and heights.

## Figure groups

For the four Results blocks in `COMPASS_ESMO_AI_proposed` (9 November 2026),
use the separate poster entry point:

```sh
Rscript COMPASS/notebooks/figures/ESMO_AI_Figures.R
```

In an R session, `source("COMPASS/notebooks/figures/ESMO_AI_Figures.R")` or RStudio's
Source button also runs generation. The script prints the output directory,
preparation progress, and each saved figure set. For tests or function-only
loading, set `options(compass.esmo.autorun = FALSE)` before sourcing, then call
`esmo_main(character())` explicitly when ready to generate.

It reads the existing analysis outputs directly; run notebooks 01–04 and have
the federated Cox/KM/model deliveries available first. It does not require an
R scene cache or modify the manuscript exports. The default destination is
`<COMPASS_FIG_ROOT>/ESMO_AI/results_{1,2,3,4}/`, with a composite and individual
panels as PDF only, aggregate CSVs in `data/`, and `caption.txt`.
No patient IDs or patient-level tables are exported. Results are calculated
from the inputs, so updated analyses can differ from the proposal's old figures.

| Results block | Panels |
| --- | --- |
| 1 | Manual-review confusion matrix, subtype fractions by platinum status, AVPC/NEPC platinum enrichment with Wilson CIs and one-sided Fisher test |
| 2 | Pooled day-0/day-180 mean-lab volcanoes on common axes, day-180 PSA/testosterone extreme-group KM curves with confidence bands and patients/events |
| 3 | Age-only Cox / elastic-net / XGBoost held-out mean AUC(t) at both landmarks; day-180 top-15 eligible XGBoost lab features |
| 4 | Three-site XGBoost transfer mean AUC(t) with bootstrap CIs at both ADT landmarks; platinum/AVPC/NEPC five-year event probabilities at sequencing report +180 days |

The lower row of Results 4 uses, within each endpoint, the same sequenced
patients with available Gleason and known TP53/RB1/PTEN indicators for all three
stratifiers. Q1/Q5 cutpoints are computed in that paired subset, retaining ties;
Gleason groups are ≤7/≥8 and TSG groups are WT/any alteration. These are
`1 − KM survival`, with reversed confidence bounds, and death is censored.
Unavailable horizon risks are labeled. The row uses a common 0–0.6 scale,
expanding it if an observed interval requires more room.
Results 2 reads the extreme-group percentage and cutpoints from the pooled KM
exports, preserving the delivered 10% or 20% analysis and labeling it accordingly.

The script honors `COMPASS_DATA_ROOT`, `COMPASS_FIG_ROOT`, `COMPASS_RHINO_ROOT`,
`COMPASS_FEDERATED_RESULTS`, `COMPASS_FEDERATED_FIGURE_DATA` and
`COMPASS_FEDERATED_TRANSFER_NO_DFCI` as above. Poster-specific overrides:

```sh
COMPASS_ESMO_SECTIONS=2,3,4 \
COMPASS_ESMO_OUTPUT_ROOT=/path/to/poster-figures \
Rscript COMPASS/notebooks/figures/ESMO_AI_Figures.R
```

To update the layout of an existing figure delivery locally, use its aggregate
CSV tables instead of rereading the cluster's analysis files:

```sh
COMPASS_ESMO_AGGREGATE_ROOT="$HOME/Desktop/ESMO_AI" \
COMPASS_ESMO_OUTPUT_ROOT="$HOME/Desktop/ESMO_AI_updated" \
Rscript COMPASS/notebooks/figures/ESMO_AI_Figures.R
```

This mode needs the `results_*/data/*.csv` files from a previous run and uses the
same plot builders and checks. It preserves the saved estimates, cohort counts,
confidence intervals and KM cutoffs; it does not refit models. Use a separate
output directory to retain the original delivery. Only PDFs are generated;
PNG/SVG files from older runs are not updated.

Results 1 reads `survival_analysis/prediction_inputs_adt/aggregated_landmark0.csv`,
`manual_review_files/final_manual_labels_12_01_2026.csv` (`final_manual_label`: prad/avpc/nepc_t1/nepc_t2/nepc_t3). The tiered `primary_label` is compared tier by tier in the confusion matrix and collapsed to conventional/AVPC/NEPC for the metrics and Panels B–C, and
`primary_subtype_labels.parquet` from `COMPASS_LLM_ANNOTATIONS_PATH` (default:
the existing classifier path in `COMPASS_generate_figures_pipeline.R`). The
remaining sections can run without local phenotyping inputs. Missing required
panels, duplicate metrics or incomplete transfer CIs stop the run before
publishing the requested sections. Run with `--help` to list all settings.

| Toggle | Export folder (under `<COMPASS_FIG_ROOT>/ADT_figures/`; tables, legends and captions go to the same path under `ADT_figure_data/`) | Contents |
| --- | --- | --- |
| `cohort` | `01_cohort/` | Fig 1: consort, event-free survival, time to event, dx-to-treatment, record spans, site counts, `manuscript/01_cohort_overview` |
| `llm` | `02_llm/` | Fig 2: LLM NEPC/AVPC validation on the day-0 cohort (confusion matrix, enrichment, metric bars, subtype landscape) |
| `cohort_sensitivity` | `03_univariate/cohort_sensitivity/` | Fig 3 supplement: cohort forest and event incidence at day 180, ADT-vs-LLM and LLM-vs-regex metastatic labels |
| `federated_univariable` | `03_univariate/federated/` | Federated Fig 3: volcanoes (day 0/180), PSA/testosterone quintile KMs and trajectories, pooled and by site |
| `federated_multivariable` | `04_multivariate/federated/` | Federated Fig 4: elastic-net and XGBoost performance/importance, checklist cards |
| `transfer_survival` | `05_transfer_survival/` | Federated Fig 5: no-DFCI transfer KMs, discrimination, clinical comparison |
| `transfer_checklists` | `06_transfer_checklists/` | Unnumbered transfer checklist alternatives, plus one panel per landmark x horizon |
| `ihc_validation` (enabled by default) | `main/06_ihc_validation.pdf` (data in `ADT_figure_data/main/ihc_validation/`) | Original Fig 6, deprecated notebook `deprecated_05_LR_for_IHC`: raw risk-score binary AUC, full-population Cox HR with p-values, mean AUC(t); days 0/180 |
| `nepc_tier_specificity` (enabled by default) | `supplement/S6_nepc_tier_specificity.pdf` (data in `ADT_figure_data/supplement/nepc_tier_specificity/`) | Supplementary Fig 6, notebook 04: tiers 1–3, tiers 2–3 excluding tier 1, tier 3 excluding tiers 1–2; mean AUC(t) and Cox HR at days 0/180. Also renders the mirror S6a, `supplement/S6a_nepc_tier_specificity_excluding_tier3.pdf` (data in `ADT_figure_data/supplement/nepc_tier_specificity_excluding_tier3/`): tiers 1–3, tiers 1–2 excluding tier 3, tier 1 excluding tiers 2–3 |
| `ihc_validation_v2` (enabled by default) | `main/06_ihc_validation_v2.pdf` (data in `ADT_figure_data/main/ihc_validation_v2/`) | Main Fig 6 v2, notebook 05_IHC_v2: the notebook's compiled A–C panels restyled for the manuscript; the original Fig 6 is still rendered |
| `metastatic_transfer` (enabled by default) | `supplement/S7_metastatic_transfer.pdf` (data in `ADT_figure_data/supplement/metastatic_transfer/`) | Supplementary Fig 7, testing section 04: one row per model (a elastic-net, b XGBoost, c dynamic DeepHit), Figure 5a-style bars by landmark and endpoint, dodged by cohort |
| `avpc_criteria` (enabled by default) | `supplement/S8_avpc_criteria.pdf` (data in `ADT_figure_data/supplement/avpc_criteria/`) | Supplementary Fig 8, testing section 07: (a) cases per criterion, (b) UpSet combinations, (c) S6-style mean AUC(t) forest for strict AVPC, C1, C3, C4, C7 |
| `adjustment_terms` (enabled by default) | `supplement/S10_models_with_adjustment_terms.pdf` (data in `ADT_figure_data/supplement/adjustment_terms/`) | Supplementary Fig 10, notebook 04's last section: rows elastic-net Cox / XGBoost, bars without (primary, blue) vs with (grey) adjustment terms by landmark; (a) federated held-out test by training pool, (b) DFCI transfer by endpoint |

The NEPC tier supplement is prepared in notebook 04 immediately after its protected
score export. It reuses frozen no-DFCI XGBoost scores for the union-NEPC endpoint.
Notebook 04 exports five contrasts versus non-NEPC: all tiers 1–3, tiers 2+3 excluding
tier 1, tier 1 only, tier 2 only, and tier 3 only. Each individual-tier analysis excludes
patients ever positive for either other tier, including mixed-tier histories. All five
are validated, but S7 draws three: tiers 1–3, tiers 2–3 excluding tier 1, and tier 3
excluding tiers 1–2. It has no caption footer.

The original `nepc_t1/nepc_t2/nepc_t3` flags are required because cumulative unions
cannot recover overlaps. Notebook 04 reads `primary_subtype_labels.parquet` from
`/data/gusev/USERS/jpconnor/data/LLM_annotations/LLM_primary_subtype/` by default;
`COMPASS_PRIMARY_SUBTYPE_LABELS` overrides the file. Flags are checked against the
Stage-2 unions; mismatches require matching label exports or a Stage-1/2 rebuild.
Missing individual flags/rows and untiered broad NEPC are excluded from controls.
Non-NEPC controls require broad NEPC=0 and tier-1/2/3 union=0. Exclusions use the
entire recorded history: these are overlapping retrospective sensitivity cohorts.

Panel a retains full-population score-only Cox HRs per SD, 95% Wald CIs and nominal
p-values. Panel b shows one **mean AUC(t)** per contrast and ADT landmark (0/180),
with patient-bootstrap 95% CIs. It uses the existing federated survival-weighted
IPCW estimator on a week grid between event-time quartiles (at most 25 points),
requiring at least two supported horizons and 50% grid coverage. It is not an
arithmetic average of four fixed-horizon AUCs. Integration windows can differ
across cohorts; `auc.csv` records start/end days, valid horizons and bootstrap
counts. Bootstrap samples re-estimate censoring/support on a fixed cohort grid;
at least ten valid draws are required for a CI. No C-index is plotted.
Follow-up ends at last contact, death or ADT +3650 days. Patient audits remain
in the protected data directory. Rerun notebook 04's tier section and R preparation
after this schema change (manifest version 2).

`COMPASS_NEPC_TIER_ROOT` overrides the input directory (default:
`<COMPASS_FEDERATED_TRANSFER_NO_DFCI>/nepc_tier_specificity`). The R group has its own
checksum-validated snapshot and does not require notebook 06 when run alone:

```bash
COMPASS_FIGURE_GROUPS=nepc_tier_specificity Rscript COMPASS/notebooks/figures/final_figure_data_prep.R
COMPASS_FIGURE_GROUPS=nepc_tier_specificity Rscript COMPASS/notebooks/figures/run_figure_render.R
```

Output: `supplement/S6_nepc_tier_specificity.pdf` (excluding the more specific tiers) and its mirror
`supplement/S6a_nepc_tier_specificity_excluding_tier3.pdf` (tiers 1–2 excluding tier 3; tier 1 excluding tiers 2–3),
both from one prepared snapshot, with aggregate CSVs, provenance and caption in `supplement/nepc_tier_specificity/`
and `supplement/nepc_tier_specificity_excluding_tier3/` under the figure data root (see below). A previous
`nepc_tiers_excluding_higher.pdf` is moved into the cache. Validate with
`pytest tests/test_nepc_tier_specificity.py` and `Rscript tests/test_nepc_tier_figures.R`.

### Figure 6 v2 (manuscript/05_IHC_v2.ipynb)

Use [`05_IHC_v2.ipynb`](../notebooks/manuscript/05_IHC_v2.ipynb) for the current IHC analysis.
It supersedes the deprecated `deprecated_05_LR_for_IHC.ipynb`.

`ihc_validation_v2` reads `figure6_compiled_data.csv`, `roc_points.csv` and the `figure_manifest.json`
(md5 per file, plus the notebook's caption) that notebook 05_IHC_v2's export cell writes last to
`<COMPASS_DATA_ROOT>/text_interpretation/post_landmark/figure_6_testing/`
(`COMPASS_FIGURE6_TESTING_ROOT` overrides). ROC thresholds (out-of-fold probabilities) are dropped before the snapshot.
All four outcomes are required at both landmarks (eight OR rows); AUCs are allowed only for IHC testing and
NE-positive IHC, the two ROC panels (b–c), side by side. Prostate-lineage loss and AR loss appear in panel a only
and retain the existing negative-or-weak/focal definitions and extraction safeguards. The time-to-event
panel is no longer part of the figure; rerun notebook 05_IHC_v2 to regenerate older exports.
It shares the S7/S8 runner and does not need notebook 06:

```bash
COMPASS_FIGURE_GROUPS=ihc_validation_v2 Rscript COMPASS/notebooks/figures/final_figure_data_prep.R
COMPASS_FIGURE_GROUPS=ihc_validation_v2 Rscript COMPASS/notebooks/figures/run_figure_render.R
```

Validate with `pytest tests/test_figure6_testing.py` and `Rscript tests/test_figure6_v2.R`.

### S7 and S8 (testing notebooks 04 and 07)

Both groups read the aggregate tables and `figure_manifest.json` (md5 per file) that the last
cell of each testing notebook writes to `<COMPASS_FIG_ROOT>/reviewer_v3_data/<notebook>/`
(`COMPASS_REVIEWER_V3_DATA_ROOT` overrides the root). Like S6 they have their own
checksum-validated snapshot and do not need notebook 06:

```bash
COMPASS_FIGURE_GROUPS=metastatic_transfer,avpc_criteria Rscript COMPASS/notebooks/figures/final_figure_data_prep.R
COMPASS_FIGURE_GROUPS=metastatic_transfer,avpc_criteria Rscript COMPASS/notebooks/figures/run_figure_render.R
```

S7 needs every model x endpoint x cohort x landmark cell; testing section 04 (reviewer_v3_testing.ipynb) re-scores the
dynamic DeepHit arm (not in `transfer_scores.csv`) with notebook 04's frame build, so it needs
`torch`, and checks the full-cohort DeepHit estimates against `transfer_metrics.csv`. Cells below
the notebook's 10-event floor are drawn as n/e. Validate with `pytest tests/test_reviewer_v3.py`
and `Rscript tests/test_reviewer_supplements.R`.

### Primary models without adjustment terms, and S10 (notebook 04, models with adjustment terms)

rhino_data_v3 ships each multivariable family refit with `adjust_only_mode="drop"` in
`<pool>/<family>_wo_adjustment_terms/` (elastic-net Cox and XGBoost for both pools). **Since 2026-12-16 these refits
are the primary elastic-net Cox / XGBoost models in every figure**: `federated_v2_export_files()` (R and Python) reads
them for Figure 4 and skips the regular `<pool>/elastic_net/` / `<pool>/xgboost/` copies (same file names), and
notebook 04's `find_bundles` scores them, so Figure 5, S6/S6a, S7–S9 and Figure 6 follow through `transfer_scores.csv`.
A regular file without its refit stops the render (`FEDERATED_PRIMARY_ADJUSTMENT`, `adjustment_terms.PRIMARY`);
DeepHit and the checklists have no refit and are read as delivered. The last section of `04_federated_transfer.ipynb`
(`COMPASS/federated_models/adjustment_terms.py`) compiles both versions' federated held-out metrics, scores the regular
no-DFCI models (adjustment terms kept at inference) on DFCI with the Figure 5 frames, seed and bootstrap, computes the
paired mean AUC(t) difference (without − with), and writes `federated_heldout_metrics.csv`,
`transfer_metrics.csv`, `transfer_paired_delta.csv` and `figure_manifest.json` to
`<transfer_no_dfci>/adjustment_terms/` (`COMPASS_ADJUSTMENT_TERMS_ROOT` overrides). It shares the S7/S8 runner:

```bash
COMPASS_FIGURE_GROUPS=adjustment_terms Rscript COMPASS/notebooks/figures/final_figure_data_prep.R
COMPASS_FIGURE_GROUPS=adjustment_terms Rscript COMPASS/notebooks/figures/run_figure_render.R
```

The renderer requires the models with adjustment terms of both pools and both no-DFCI refits, and checks that both
versions were tested on the same federated test patients and DFCI risk sets. A missing refit keeps an empty S10
placeholder slot labelled "Not yet available" (Figure 4 refuses to render without it). The previous
`S10_models_without_adjustment_terms.pdf` and its manuscript_data bundle are archived into the cache on the first render. Validate with `pytest tests/test_adjustment_terms.py` and
`Rscript tests/test_adjustment_terms_figure.R`.

The legacy `ihc_validation` group consumes the aggregate exports and final `figure_manifest.json` from
the deprecated [`deprecated_05_LR_for_IHC.ipynb`](../notebooks/manuscript/deprecated_05_LR_for_IHC.ipynb).
Use `05_IHC_v2.ipynb` and `ihc_validation_v2` for the current analysis; the legacy group remains available
for reproducing the original figure.
Run all notebook cells first, then:

```bash
# Optional: run only this group (it is also included in the default full run).
# export COMPASS_FIGURE_GROUPS=ihc_validation
# Optional input override; otherwise uses COMPASS_IHC_EXTRACTION_ROOT/lr
# (default: COMPASS_DATA_ROOT/ihc_extraction/lr).
# export COMPASS_IHC_LR_ROOT=/path/to/ihc_extraction/lr
Rscript COMPASS/notebooks/figures/final_figure_data_prep.R
Rscript COMPASS/notebooks/figures/run_figure_render.R
```

This group independently prepares a snapshot without notebook 06. Rendering uses
only that snapshot; rerun preparation after changing notebook exports. Input checksums,
analysis keys, settings and survival denominators are validated during preparation.
`COMPASS_IHC_FIGURE_COHORT` selects a cohort (default `all`). The figure requires days
0/180 and manifest schema version 2 (which adds `tte_mean_auc.csv`); rerun the deprecated notebook `deprecated_05_LR_for_IHC`
through its export cell if preparation reports a stale manifest. Main Figure 6 is
`main/06_ihc_validation.pdf` (11 × 12 in) under `COMPASS_MANUSCRIPT_FIG_ROOT` (default
`COMPASS_FIG_ROOT/ADT_figures`), with aggregate CSVs, caption and provenance in
`main/ihc_validation/` under the figure data root (see below). A previous `ihc_lm0_180.pdf` is moved into the cache.
No patient predictions or audits are read or copied.

Figure 6 uses a 2×2 layout in panel order: (a) any IHC, (b) NE marker-positive,
(c) AR marker-negative, and (d) strict NE-positive, AR-negative, each at both landmarks.
Each outcome has a square discrimination map: binary AUC of the untransformed frozen
risk score on x, and survival-weighted IPCW mean AUC(t) on y. All four maps use the
same axis transform as the manuscript AUC plots on both x and y: zero is retained,
0-0.25 is compressed with a double-slash break, and 0.25-1 is linear. CI endpoints
below 0.25 remain visible. Reference lines mark 0.5. Gold circles mark day 0; blue triangles
mark day 180. A thin line joins complete landmark estimates; it is not an individual
patient trajectory or a significance test. Horizontal crossbars show binary AUC
marginal patient-bootstrap 95% CIs. Vertical crossbars show mean AUC(t) marginal
95% CIs. Figure 06 always retains both error bars regardless of the shared toggle.
The two marginal CIs are not a joint confidence region.
The accompanying aggregate tables retain separate binary and survival events/patients,
full-population Cox HR per SD, 95% Wald CI and nominal two-sided Wald P, plus missing
estimate/CI diagnostics. A point requires both coordinates, and missing estimates are never zero.
A shared Day 0/Day 180 legend sits below the four panels, with no panel summaries or
explanatory footer; the accompanying caption explains the map. No models or statistical estimators change.
Validate the integration using `Rscript tests/test_ihc_figures.R` (synthetic inputs).

`FIGURE_GROUPS` in `figure_workflow.R` maps each toggle to its prepared jobs
(`adt__platinum`, `cohort_overview`, `federated`) and export prefix; only the jobs
an enabled group needs are prepared. When every enabled group is federated-only,
the run needs no patient-level data. The group paths describe source selection; rendered figures go to `main/` or `supplement/`.

Predictive checklist alternatives retain their family subfolders under `supplement/`:
`federated_checklist_transfer/`. Landmark/horizon variants retain their distinct filenames
inside that folder. Notebook 07's alternatives use the landmark folders below.

## Stages

`COMPASS_FIGURE_STAGE`:

- `all` (default) checks the notebook manifest, prepares changed figure sets, then
  renders missing or stale PDF figures.
- `prepare` builds the R graphics caches only.
- `render` re-exports figures from the last prepared snapshot without checking
  sources.

Figure tables (CSV/Markdown) go into each export folder's `data/`; graphics caches
stay under `COMPASS_FIGURE_DATA_ROOT`. Figures are written as PDF only; PNG/SVG copies left by older runs are archived on the next render.

## Settings

| Variable | Default |
| --- | --- |
| `COMPASS_DATA_ROOT` | `/data/gusev/USERS/jpconnor/data/CAIA/COMPASS` |
| `COMPASS_FIG_ROOT` | `/data/gusev/USERS/jpconnor/figures/CAIA/COMPASS` |
| `COMPASS_FIGURE_DATA_ROOT` | `<COMPASS_DATA_ROOT>/figure_data` |
| `COMPASS_RHINO_ROOT` | `<COMPASS_DATA_ROOT>/rhino_data_v3` |
| `COMPASS_FEDERATED_RESULTS`, `COMPASS_FEDERATED_TRANSFER_NO_DFCI`, `COMPASS_FEDERATED_FIGURE_DATA` | paths under `COMPASS_RHINO_ROOT`; set the same values for notebook 06 |
| `MEAN_AUC_DISPLAY` in `figure_run.R` | `"ci"`; edit to `"values"` for printed estimates; overrides the environment for both R stages |
| `COMPASS_RENDER_PROFILE` | `fast` (200 dpi rasters); `publication` uses 600 dpi |
| `COMPASS_RENDER_OVERWRITE`, `COMPASS_PREPARE_OVERWRITE` | `false` |
| `COMPASS_RENDER_WORKERS`, `COMPASS_PREPARE_WORKERS` | `2`, `1` |
| `CAIA_PROJECT_ROOT` | used to locate the code when the script path cannot be inferred |

Preparation defaults to one worker because each job can hold large patient tables
and nested plot objects. Increase `COMPASS_PREPARE_WORKERS` only when the memory
allocation supports concurrent preparation. A worker exiting without a result
means no R error was returned; inspect scheduler/stderr logs for memory limits or
process crashes. Retry with `COMPASS_PREPARE_WORKERS=1` (or
`COMPASS_RENDER_WORKERS=1` for rendering). Ordinary plot errors retain their R
messages, and scene-conversion errors identify the panel.

## Federated inputs

Under `COMPASS_RHINO_ROOT`:

```text
cox_federated_univariate_adt.csv     pooled univariate Cox (volcanoes)
within_site_cox_univariate/          per-site cohort counts (Fig 1 site counts)
federated_elastic_net_cox_{w,no}_DFCI/
federated_*/lm_<days>/{w,no}_DFCI/   per-landmark XGBoost, DeepHit and checklist exports
feature_set_models/                  adjust-only refits (Fig 6 checklists)
federated_transfer_adt_no_DFCI/      notebook 04 output (no-DFCI bundles scored on DFCI)
figure_data/                         aggregate KM curves and trajectories, pooled and within site
```

The older `rhino_results/` layout and the legacy `nvflare_within_site_*` folder names
still resolve.

## Standalone manuscript groups: export roots

Set `COMPASS_MANUSCRIPT_FIG_ROOT` to the figures repository containing `main/`
and `supplement/` to publish there directly. It defaults to
`<COMPASS_FIG_ROOT>/ADT_figures`. The figure folder holds PDFs only. The data
(tables, captions, methods and provenance) for `ihc_validation` and `nepc_tier_specificity`
goes to `COMPASS_MANUSCRIPT_DATA_ROOT`, using the same
`main/` and `supplement/` subpaths. That root defaults to:

- `<COMPASS_FIG_ROOT>/ADT_figure_data`, or
- a sibling `<COMPASS_MANUSCRIPT_FIG_ROOT>_data` when the figure root is overridden.

A `data/` folder left inside the figure exports by an earlier run is moved into
that group's cache under `previous_exports/`.

## Files

| File | Role |
| --- | --- |
| `figure_run.R` | Shared run logic for both entry scripts: toggles, paths, settings |
| `figure_workflow.R` | Cached prepare/render workflow, federated and manuscript figures, `FIGURE_GROUPS` |
| `COMPASS_generate_figures_pipeline.R` | Per-cohort DFCI figures (Figs 1-2) |
| `figure_supplements.R` | Cohort forest, cohort overview, metastatic-label prep and diagnostics |
| `checklist_supplement.R` | Predictive-checklist cards |
| `figure_typography.R` | Shared fonts and sizes (also read by the Python plots) |
| `prepare_figure_data.py` | Python preparation called from notebook 06 |
| `retained_exports.txt` | Legacy curated export list |

Figure layout: Figure 2 is 8.4 inches tall (+5%) without a cohort header; Figure 3
is 10.4785 inches tall (−5%). Figures 4 and S5 default to unlabelled AUC bars,
with measured legend heights and compact panel margins. Their optional
`mean_auc_display` argument accepts `ci`, `values`, or `unlabelled`; other figures
retain the shared CI setting. Figure 5 uses a shorter HR panel and omits cohort
counts from visible labels (counts remain in source tables and sidecar legends).
S2 fits its page to the square matrix and measured axes/legend. S4 omits the
figure-wide heading. S6 is 10% taller than the prior layout, with tighter panel
margins. Figure 6 and the renumbered S7 omit their figure-wide headings.
All figures use the shared Arial typography roles (10 pt body/legend, 11 pt
axes/strips, 13 pt titles, 14 pt panel letters). Re-run R preparation before
rendering to rebuild cached scenes.
