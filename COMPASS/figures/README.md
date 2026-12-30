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
Rows run in letter order: a (mean AUC(t)), b/c/d (KM), e (Cox HR forest), f/g/h (probabilities); the KM row
sits above the HR forest since 2026-12-16. KM panels b/c/d compare score quintiles
Q1 vs Q5. Panels f/g/h show 5-year event
probabilities (`FEDERATED_TRANSFER_KM_HORIZON = 1825`) by score quintiles Q1 vs Q5 (`score_extreme`,
as in b/c/d; `probability_half=FALSE`; the `score_half` median split remains available), Gleason
≤7/≥8 and no/any TSG alteration; a group whose follow-up
never reaches sequencing +5 years is labeled "Not estimable". Cox HR cells
(panel e) are fitted whenever at least one event is observed
(`FEDERATED_TRANSFER_COX_HR_MIN_EVENTS = 1`); KM curves still need 5 events. Rerun
R preparation before rendering to rebuild the HR table and scene cache.

### Manuscript numbering

| Export | Source |
| --- | --- |
| `main/02_llm_phenotyping.pdf` – `main/05_federated_transfer_to_DFCI.pdf` | `manuscript_renders_plan()` |
| `main/06_ihc_validation.pdf` | `reviewer_supplements.R` (group `ihc_validation_v2`, notebook `manuscript/05_NE_specificity`; formerly "Figure 6 v2", relabelled 2026-12-16 when the original IHC Figure 6 was retired): (a) continuous-score ORs for subsequent lineage-panel IHC testing, NE-positive IHC, prostate-lineage loss and AR loss, one y label per outcome, a Day 0 / Day 180 key in the header row, and an Events/N, OR (95% CI), P (LRT), top/bottom-quintile n/N (%) table; (b–c) ROC curves of out-of-fold LR predictions (stratified 5-fold by event status) for IHC testing and NE-positive IHC; no footer text |
| `supplement/S5_models_with_adjustment_terms.pdf` | `manuscript_renders_plan()` (`federated_04_multivariable__full_features`): the four-site elastic-net Cox and XGBoost models WITH adjustment terms at inference (regular `w_DFCI/elastic_net/`, `w_DFCI/xgboost/`); (a) held-out platinum mean AUC(t) with age baselines and dynamic DeepHit, (b) up to 20 elastic-net coefficients, (c) up to 20 XGBoost gains, both excluding age and including n_observations / missing-indicator terms. Replaced `S5_multivariable_full_features.pdf` and S10 on 2026-12-16 |
| `supplement/S6_transfer_model_comparison.pdf` | `manuscript_renders_plan()` (`federated_05_transfer_no_dfci__model_comparison`): Figure 5a's mean AUC(t) bars for all three transferred models (XGBoost, dynamic DeepHit, elastic-net Cox); Figure 5a itself shows XGBoost only |
| `supplement/S7_metastatic_transfer.pdf` | `reviewer_supplements.R` (group `metastatic_transfer`, notebook 04 via `federated_models/metastatic_transfer.py`): elastic-net Cox, XGBoost and dynamic DeepHit mean AUC(t) for platinum, NEPC (t1–t3) and strict AVPC in all patients and three metastatic cohorts; one shared x-axis title, endpoint strips and cohort legend on panel a only |
| `supplement/S8_nepc_tier_specificity.pdf` | `nepc_tier_specificity.R` (notebook 04) |
| `supplement/S9_clinical_increment_alternate.pdf` | `reviewer_supplements.R` (group `clinical_baselines`, notebook 04 via `federated_models/clinical_baselines.py`): mean AUC(t) of the transferred XGBoost score, the endpoint-trained Age + Gleason (ADT clock; a) or Age + TSG count (sequencing clock; b) Cox model and each model plus the score, with events/patients under each landmark; (c) paired combined − baseline change. No subpanel titles; one row of Platinum / NEPC / AVPC column titles on a, with columns aligned down the page. The four-panel `S9_clinical_baselines.pdf`, alternate Figure 5 and its companion S9 were removed 2026-12-17 |
| `supplement/federated_checklist_transfer/*.pdf` | Landmark × horizon checklists; AUC for platinum, NEPC tiers 1 / 1–2 / 1–3 and AVPC, KM for platinum, NEPC tiers 1–3 and AVPC (as Figure 5) |

Supplement order since 2026-12-16: S1 cohort overview, S2 LLM vs metastatic (ADT intent), S3 cohort sensitivity,
S4 checklist, S5 models with adjustment terms, S6 transfer model comparison (formerly S9), S7 metastatic transfer,
S8 NEPC tier specificity (formerly S6); S9 clinical baselines was added 2026-12-17. The old numbered checklist-transfer S7, Cox-cohort S9 and S6 full-transfer
comparison were removed earlier. Removed numbered PDFs are archived after a successful render
of their group. Retired 2026-12-16: S6a (NEPC tier mirror; tiers 1, 1–2, 1–3 are in Figure 5a), S8 (AVPC criteria), S10 (models with adjustment terms,
now S5) and the original IHC Figure 6; their PDFs are archived on the next render (`FIGURE_RETIRED_SUPPLEMENTS`;
S6a by the S8 render), and the notebooks that fed them still export. No AUC plot prints mean AUC(t) values above
its bars (2026-12-16). The unnumbered checklist alternatives remain available. Figure 3 gives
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
| `nepc_tier_specificity` (enabled by default) | `supplement/S8_nepc_tier_specificity.pdf` (data in `ADT_figure_data/supplement/nepc_tier_specificity/`) | Supplementary Fig 8, notebook 04: tiers 1–3, tiers 2–3 excluding tier 1, tier 3 excluding tiers 1–2; mean AUC(t) and Cox HR at days 0/180, decluttered like Figure 6a (one label per contrast, headed estimate / P (Wald) / Events/N table, Day key in panel a, no footer). The mirror S6a was retired 2026-12-16 |
| `ihc_validation_v2` (enabled by default) | `main/06_ihc_validation.pdf` (data in `ADT_figure_data/main/ihc_validation_v2/`) | Main Fig 6 (formerly "v2"), notebook 05_NE_specificity: the notebook's compiled A–C panels restyled for the manuscript |
| `ihc_validation_tested` (disabled by default) | `main/06_ihc_validation_tested.pdf` (data in `ADT_figure_data/main/ihc_validation_tested/`) | Alternate Fig 6 among tested patients, notebook 05_NE_specificity (last analysis section): (a) continuous-score ORs for NE-positive IHC, prostate-lineage loss and AR loss among patients with documented staining; (b–d) ROC curves of out-of-fold LR predictions for the same three outcomes. Not a numbered manuscript figure |
| `clinical_baselines` (enabled by default) | `supplement/S9_clinical_increment_alternate.pdf` (data in `ADT_figure_data/supplement/clinical_baselines/`) | Supplementary Fig 9, notebook 04: XGBoost score vs Age + Gleason (ADT clock) and Age + TSG count (sequencing clock), with the combined models; a/b mean AUC(t), c paired combined − baseline change |
| `score_drivers` (enabled by default) | `supplement/S10_score_drivers.pdf` (data in `ADT_figure_data/supplement/score_drivers/`) | Supplementary Fig 10, notebook 04: TreeSHAP of the transferred XGBoost score at day 180 for NEPC (t1–t3), AVPC and platinum; a mean \|SHAP\| in flagged cases (top 20% of scores), b score gap by lab for caught cases, missed cases and flagged patients without an event, each against all event-free patients |
| `metastatic_transfer` (enabled by default) | `supplement/S7_metastatic_transfer.pdf` (data in `ADT_figure_data/supplement/metastatic_transfer/`) | Supplementary Fig 7, notebook 04 (`metastatic_transfer.py`): one row per model (a elastic-net, b XGBoost, c dynamic DeepHit), Figure 5a-style bars by landmark and endpoint, dodged by cohort |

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

Output: `supplement/S8_nepc_tier_specificity.pdf` (excluding the more specific tiers), with aggregate CSVs,
provenance and caption in `supplement/nepc_tier_specificity/` under the figure data root (see below). Previous
`nepc_tiers_excluding_higher.pdf` and the retired S6a PDF and data folder are moved into the cache. Validate with
`pytest tests/test_nepc_tier_specificity.py` and `Rscript tests/test_nepc_tier_figures.R`.

### Figure 6 (manuscript/05_NE_specificity.ipynb; formerly "Figure 6 v2"; 12 in wide, fonts ×1.2)

Use [`05_NE_specificity.ipynb`](../notebooks/manuscript/05_NE_specificity.ipynb) for the current IHC analysis.
It supersedes the deprecated `deprecated_05_LR_for_IHC.ipynb`.

`ihc_validation_v2` reads `figure6_compiled_data.csv`, `roc_points.csv` and the `figure_manifest.json`
(md5 per file, plus the notebook's caption) that notebook 05_NE_specificity's export cell writes last to
`<COMPASS_DATA_ROOT>/text_interpretation/post_landmark/figure_6_testing/`
(`COMPASS_FIGURE6_TESTING_ROOT` overrides). ROC thresholds (out-of-fold probabilities) are dropped before the snapshot.
All four outcomes are required at both landmarks (eight OR rows); AUCs are allowed only for IHC testing and
NE-positive IHC, the two ROC panels (b–c), side by side. Prostate-lineage loss and AR loss appear in panel a only
and retain the existing negative-or-weak/focal definitions and extraction safeguards. The time-to-event
panel is no longer part of the figure; rerun notebook 05_NE_specificity to regenerate older exports.
It writes `main/06_ihc_validation.pdf` (the old `06_ihc_validation_v2.pdf` is archived; manifests naming the old
figure still render). It shares the S7 runner and does not need notebook 06:

```bash
COMPASS_FIGURE_GROUPS=ihc_validation_v2 Rscript COMPASS/notebooks/figures/final_figure_data_prep.R
COMPASS_FIGURE_GROUPS=ihc_validation_v2 Rscript COMPASS/notebooks/figures/run_figure_render.R
```

`ihc_validation_tested` is the same analysis restricted to tested patients, for comparison with Figure 6
(where an untested patient counts as not having a finding). The notebook's last analysis section limits the
cohort to patients with documented staining in the window (`TESTED_POPULATION`: `ihc_tested` by default, or
`ne_tested` / `full_panel`) and writes the same two table names and their own `figure_manifest.json` to the
`tested_subset/` folder inside the Figure 6 export root. Three outcomes are required at both landmarks (six OR
rows, one population, the same tested cohort for every outcome), each with a ROC panel; IHC testing is not an
outcome. ORs stay per SD of all scored patients and the quintile columns keep the all-scored cutoffs, so
panel a is directly comparable with Figure 6a. It is disabled by default (2026-12-17): set its toggle to `TRUE`
in `figure_run.R`, or name it in `COMPASS_FIGURE_GROUPS`, to write `main/06_ihc_validation_tested.pdf`. When
enabled it stops with a message to rerun the notebook if `tested_subset/` has not been exported yet.

Validate with `pytest tests/test_figure6_testing.py`, `Rscript tests/test_figure6_v2.R` and
`Rscript tests/test_figure6_tested.R`.

### S7 (notebook 04: metastatic transfer)

The S7 cell of notebook 04 calls `federated_models/metastatic_transfer.py` and writes `metastatic_mean_auc.csv`, then
`figure_manifest.json` (md5 per file), to `<transfer no-DFCI>/metastatic_transfer/`
(`COMPASS_METASTATIC_TRANSFER_ROOT` overrides the folder). No manuscript figure reads the testing notebooks:
every group in `reviewer_supplements.R` reads a manuscript notebook's export, and a spec without its own input is an
error. Like S8 the group has its own checksum-validated snapshot and does not need notebook 06:

```bash
COMPASS_FIGURE_GROUPS=metastatic_transfer Rscript COMPASS/notebooks/figures/final_figure_data_prep.R
COMPASS_FIGURE_GROUPS=metastatic_transfer Rscript COMPASS/notebooks/figures/run_figure_render.R
```

S7 needs every model x endpoint x cohort x landmark cell, and the export refuses a table without them. The cell
re-scores the dynamic DeepHit arm once per endpoint x landmark frame (its per-week CIF is not in the saved scores),
so it needs `torch`, and compares the full-cohort rows with the Figure 5a transfer metrics. Cells below the 10-event
floor are drawn as n/e. Validate with `pytest tests/test_metastatic_transfer.py tests/test_reviewer_v3.py`
and `Rscript tests/test_reviewer_supplements.R`.

### S9 (notebook 04: clinical baselines)

The S9 cell of notebook 04 (after the Figure 5 KM inputs) calls `federated_models/clinical_baselines.py` on the
frames the notebook already holds: `res` / `clinical` (ADT clock) and `res_seq` / `clinical_seq` (sequencing clock).
Two analysis sets compare the frozen no-DFCI XGBoost score with a local Cox model in the same patients:
Age + Gleason among patients with a valid Gleason score (2–10) before the landmark, and Age + TSG count (TP53, RB1
and PTEN with any alteration, 0–3) among sequenced patients. Every local model is fit directly to the endpoint it is
scored on (platinum, NEPC t1–t3, AVPC) with 5-fold cross-validation stratified by event status, and refit with the
score as one more input. Mean AUC(t) and the paired differences use 1,000 bootstrap draws stratified by event status.
S9 has no event-count cutoff. Zero-event groups and undefined fits retain counts and a note. Intervals use finite
bootstrap draws, paired within each contrast. Older exports contain counts alone for some NEPC groups. To recover
these estimates, rerun the S9 cell of notebook 04, refresh the standard S9 export, then prepare and render alternate S9.

The cell writes `clinical_baselines.csv` and then `figure_manifest.json` to
`<COMPASS_FEDERATED_TRANSFER_NO_DFCI>/clinical_baselines/` (`COMPASS_CLINICAL_BASELINES_ROOT` overrides it in both the
notebook and R). The group has its own checksum-validated snapshot and does not need notebook 06:

```bash
COMPASS_FIGURE_GROUPS=clinical_baselines Rscript COMPASS/notebooks/figures/final_figure_data_prep.R
COMPASS_FIGURE_GROUPS=clinical_baselines Rscript COMPASS/notebooks/figures/run_figure_render.R
```

R refuses an export with a missing cell, models of one cell scored in different patients, or a difference that does
not equal the difference of its mean AUC(t) rows. Validate with `pytest tests/test_clinical_baselines.py` and
`Rscript tests/test_clinical_baselines_figure.R`.

### Supplementary Figure S10: what drives the transferred XGBoost score

Notebook 04's S10 cell calls `federated_models/score_drivers.py` with `local`, the lab mapping, the merged no-DFCI
XGBoost bundle and `res["scores"]`. For NEPC (t1–t3), strict AVPC and platinum it rebuilds each day-180 transfer risk
set, runs XGBoost's TreeSHAP with the frozen preprocessing, and stops unless bias + contributions reproduce every
saved score. Flagged = score at or above the endpoint's 80th percentile. Two aggregate tables:

- `score_driver_magnitude.csv` (a): mean |SHAP| among flagged cases, for the 12 inputs with the largest value in any
  endpoint (one ranking, so the columns share rows).
- `score_driver_gap.csv` (b): for caught cases, missed cases and flagged patients without an event, the difference in
  mean contribution from all event-free patients, by lab (all inputs of a lab summed): the 8 labs with the largest
  difference in any group, plus the strongest alkaline phosphatase and PSA labs, the other inputs summed, and the total.
  Rows add up to the gap in mean score. 95% intervals from 1,000 bootstrap draws within caught, missed, flagged
  event-free and unflagged event-free patients.

The cell writes both tables and then `figure_manifest.json` (landmarks `[180]`) to
`<COMPASS_FEDERATED_TRANSFER_NO_DFCI>/score_drivers/` (`COMPASS_SCORE_DRIVERS_ROOT` overrides it in both the notebook and R):

```bash
COMPASS_FIGURE_GROUPS=score_drivers Rscript COMPASS/notebooks/figures/final_figure_data_prep.R
COMPASS_FIGURE_GROUPS=score_drivers Rscript COMPASS/notebooks/figures/run_figure_render.R
```

R refuses a table whose lab rows do not add up to the total, a manifest for other landmarks, or a changed export.
`notebooks/testing/xgboost_case_shap.ipynb` (Section 9) previews the same figure from the same module, alongside the
exploratory analyses (beeswarms, dependence, missed-case strata). Validate with `pytest tests/test_score_drivers.py`
and `Rscript tests/test_score_drivers_figure.R`.

### Primary models without adjustment terms, and S5 (models with adjustment terms)

rhino_data_v3 ships each multivariable family refit with `adjust_only_mode="drop"` in
`<pool>/<family>_wo_adjustment_terms/` (elastic-net Cox and XGBoost for both pools). **Since 2026-12-16 these refits
are the primary elastic-net Cox / XGBoost models in every figure**: `federated_v2_export_files()` (R and Python) reads
them for Figure 4 and skips the regular `<pool>/elastic_net/` / `<pool>/xgboost/` copies (same file names), and
notebook 04's `find_bundles` scores them, so Figure 5, S6, S7, S8 and Figure 6 follow through `transfer_scores.csv`.
A regular file without its refit stops the render (`FEDERATED_PRIMARY_ADJUSTMENT`, `adjustment_terms.PRIMARY`);
DeepHit and the checklists have no refit and are read as delivered.

Supplementary Figure S5 shows the regular four-site models (adjustment terms kept at inference):
`render_federated_multivariable(..., adjustment="with")` reads `w_DFCI/elastic_net/` and `w_DFCI/xgboost/` through
`federated_v2_export_files(..., adjustment="with")` and writes only the `*_with_adjustment__platinum.csv` tables, which
the manuscript stage draws as S5 (group `federated_multivariable`). The former S10 (paired with vs without, notebook
04's last section, `adjustment_terms.py`) was retired 2026-12-16; that notebook section still writes its aggregates.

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
(tables, captions, methods and provenance) for `ihc_validation_v2`, `ihc_validation_tested`, `metastatic_transfer`, `clinical_baselines` and `nepc_tier_specificity`
goes to `COMPASS_MANUSCRIPT_DATA_ROOT`, using the same
`main/` and `supplement/` subpaths. That root defaults to:

- `<COMPASS_FIG_ROOT>/ADT_figure_data`, or
- a sibling `<COMPASS_MANUSCRIPT_FIG_ROOT>_data` when the figure root is overridden.

A `data/` folder left inside the figure exports by an earlier run is moved into
that group's cache under `previous_exports/`.

## Alternative figure set

A second rendering of Figures 2–6 and the supplement uses Arial, sentence case, 1 pt axis
lines and the palette of the Figure 1 schematic. Panel letters are 10.5 pt bold; panel, endpoint and axis titles 8.5 pt bold;
numeric tick labels and keys 8 pt; names on either axis and the row names of odds and hazard ratio plots 8.5 pt; values and counts 7.5 pt; exponents 5.5 pt. Every page is 190.5 mm (7.5 in) wide and at
most 228.6 mm (9 in) high: the text area of a letter-size Word page with 0.5 in side and 1 in top and bottom margins, so
insert the figures at 100%. Rows sit as close as their text allows: panel letters share a line with titles and column heads
(`alt_letter`), and keys sit directly under their plots (`ALT_KEY_GAP`, `ALT_KEY_ROW`). Each lettered panel has its own key, except Figure 3a,b and 3c,d, which share one key per pair, and Figure 5f–h, where the axis names the groups. Page width, panel widths, line weights and marker sizes are the `ALT_*` constants of
`alt_figure_style.R`. It reads the finished exports of the standard figures and does not change them, so render the standard set
first:

```sh
Rscript COMPASS/notebooks/figures/alt_final_figure_data_prep.R   # checks and copies the source tables
Rscript COMPASS/notebooks/figures/alt_run_figure_render.R        # draws the PDFs and publishes manuscript_data/
```

| Variable | Default |
| --- | --- |
| `COMPASS_ALT_FIGURES` | all; a comma-separated subset such as `figure5,S6` |
| `COMPASS_ALT_SOURCE_ROOT` | `COMPASS_MANUSCRIPT_FIG_ROOT`, or `<COMPASS_FIG_ROOT>/ADT_figures` (its `manuscript_data/` is read) |
| `COMPASS_ALT_FIG_ROOT` | `<COMPASS_FIG_ROOT>/ADT_figures_alt` with `main/`, `supplement/` and `manuscript_data/`. The preparation cache stays in `<root>_data`. |
| `COMPASS_METASTATIC_TRANSFER_UNION_ROOT` | `<transfer no-DFCI>/metastatic_transfer_union` |
| `COMPASS_CLINICAL_BASELINES_DETAIL_ROOT` | `<transfer no-DFCI>/clinical_baselines_detail` |
| `COMPASS_NE_SPECIFICITY_ROOT` | `<figure_6_testing>/ne_specificity` |

The alternative render publishes `manuscript_data/index.csv` and a directory for each PDF. Each directory
contains the named CSVs used for drawing in `plot_data/`, the original aggregate inputs in `statistics/`,
the caption, column inventory, checksums and provenance. Preparation snapshots the inputs so the render
can run offline. Rerun preparation once for caches created before manuscript data publication was added.
Rendering a subset keeps other published figures in the index.

A figure whose source is missing is listed as "Not available" and the others are still drawn.
The panel letters stand alone. Descriptions belong in the captions. S2 uses the standard S2 agreement table and
the standard S3 platinum counts and hazard ratios (the NEPC counts are not shown). Agreement and counts sit side by side above the forest
plot.

The main figures are published as `main/fig_<n>.pdf` (2–6), with their data in `manuscript_data/main/fig_<n>/`.
The supplement is published as Extended Data Figs. 1–9: `supplement/extended_data_fig_<n>.pdf`, with its data in
`manuscript_data/supplement/extended_data_fig_<n>/`. The code, `COMPASS_ALT_FIGURES` and this section call them S1–S9. From S2 on, each number is one lower than in the standard set, because the standard S2 and
S3 are one figure here: S2 is the standard S3, and so on to S9, the standard S10. "Standard S9" below always means the
standard set's number, as do the cells and toggles (`s7_alternative`, `s9_alternative`) of notebook 04. Rendering a figure
moves the PDF and data published under its earlier names to `<root>_data/retired`; nothing is deleted.

The alternative S6 has its own input, written by the cell after the S7 cell in notebook 04 (`union_members`,
`score_detail` and `export_union` in `metastatic_transfer.py`). It shows the COMPASS score only (elastic-net Cox and
dynamic DeepHit stay in the standard S7 and in the export), in all patients and two metastatic cohorts:

- **Metastatic, any time**: LLM or ADT-intent metastatic anywhere in the record.
- **Metastatic by landmark**: LLM-dated metastasis, or `FIRST_DEFINITIVE_ESCALATION_DATE` (taxane, mitoxantrone,
  radium-223, sipuleucel-T, estramustine), on or before the landmark. The ADT-intent label itself has no date and reads
  the whole medication history, so its dated evidence is used instead.

Its two panels read two tables in that folder:

| Panel | Table | Content |
| --- | --- | --- |
| a | `metastatic_mean_auc.csv` | Mean AUC(t) by cohort (XGBoost rows) |
| b | `metastatic_hazard.csv` | Hazard ratio per SD of the score: all patients and within each metastatic cohort. The table also has all patients adjusted for metastasis by the landmark and the score × metastasis interaction P; neither is drawn |

Notebook 04 also writes `metastatic_difference.csv` (paired change from all patients) and
`metastatic_score_distribution.csv`; no figure draws them.

The alternative S8 takes panels a and b from the standard S9 tables and panel c from notebook 04's
`clinical_baselines_detail/` export (`run_detail` and `export_detail` in `clinical_baselines.py`, written by the S9
cell). Without that export S8 is not prepared.

| Panel | Source | Content |
| --- | --- | --- |
| a, b | standard S9 tables | Mean AUC(t) of the score alone, age + baseline, and age + baseline + score, for Gleason score (a) and altered TSGs (b) |
| c | `clinical_adjusted_hazard.csv` | Hazard ratio per SD of the score in a Cox model with the baseline's variables, with the likelihood-ratio P for adding the score |

The export's `clinical_risk_grid.csv` is not drawn.

The alternative Figure 6 adds rows from the "NE specificity" section of `manuscript/05_NE_specificity.ipynb`
(`text_interpretability/ne_specificity.py`; run notebook 04 first, for its sequencing-clock scores):

- **NE-positive IHC among IHC-tested and among NE-stained patients**, per SD of the score in all scored patients.
- ***TP53*, *RB1*, *PTEN*, and two or more of the three**, in patients with an OncoPanel report. These landmarks count
  from the sequencing report, not ADT start, and the odds ratios are adjusted for log(1 + number of other
  altered genes), a proxy for genome instability. An older export without this adjustment stops the build.

Without that export the figure is drawn with its original rows and a message. The standard Figure 6 is unchanged.

### Palette

Colours are those of Figure 1, and each has one meaning (`alt_figure_style.R`):

| Colour | Meaning |
| --- | --- |
| Ink `#15213A` | Text, axes, single-series estimates, day-180 curves |
| Blue `#51B9F5` to `#17699C` | Platinum treatment; the lighter shade is the lower-risk group |
| Indigo `#7F78DA` to `#37308F` | AVPC and NEPC, and groups of androgen-axis values (PSA, testosterone) |
| Pale blue `#BFD4E6` | PRAD; patient counts and histograms |
| Slate `#9AA6B8` | Reference series: age-only models, day 0 curves, "No platinum", not significant |
| Orange `#D58213` | Missed cases (S9) |
| Six hues, each with its own point shape | Laboratory category: androgen axis, CBC, LFT, CMP, vitals, other |

The score and its comparators have one name each, set in `alt_figure_data.R`: `ALT_SCORE` ("COMPASS score", the score of the transferred XGBoost model; "XGBoost" stays where models are compared: Figure 4, S4, S5),
`ALT_GLEASON` ("Gleason score") and `ALT_TSG` ("Altered TSGs").

### Panels that differ from the standard set

Values come from the published tables; only the plot changes, apart from the Wilson intervals of Figure 2b.

Each kind of result has its own display, following recent Nature Cancer and Nature Medicine AI papers:

- **Discrimination of several models** (Figures 4a, S4a, S5): bars from 0.5 with 95% intervals and the value above. S5 has
  one cluster of three models per endpoint, with events/patients under it.
- **Mean AUC(t)** (Figure 5a) uses paired bars for ADT days 0 and 180 with 95% intervals for each endpoint.
  Preparation checks the published means against the horizon grid, which remains in the manuscript data.
- **Feature importance** (Figures 4b–c and S4b–c) uses horizontal lollipops with one laboratory colour key per panel, shared by its two landmarks.
  Lines run from 1 to the hazard ratio or from 0 to the split gain.
  The 12 largest terms are ranked by absolute log hazard ratio for elastic-net Cox and by split gain for XGBoost.
- **Time to event** (Figures 3e,f and 5b–d, S1b) uses Kaplan-Meier curves with intervals, log-rank P and events/patients.
- **Classification agreement** (Figure 2b) shows one-vs-rest estimates on a 0.5–1 scale with a subtype key below the plot.
  Wilson intervals use the counts in
  `statistics/classification_by_class.csv`. Preparation checks that the counts reproduce the published metrics.
  Figure 2d shows the share given platinum as labelled bars with Wilson intervals.
- **Risk by group** (Figures 5f–h) shows five-year probabilities as points with vertical 95% intervals and events/patients below.
- **Hazard and odds ratios** (Figures 5e, 6a–b, S2, S6b, S7a, S8c) use forest plots with row names on the left and printed estimates on the right.
  In the hazard-ratio and odds-ratio (Figure 6a–b) plots a circle marks P < 0.05 and a diamond P ≥ 0.05 (q in S2).
  In Figures 5e, 6a–b, S7a and S8c, open and filled points distinguish day 0 and day 180. Figure 6c labels the days directly.
- **Checklist AUC** (S3) uses vertical bars with events/patients per horizon. The scale extends below 0.5 to show
  the lower bounds of the confidence intervals.
- **Metastatic cohorts** (S6) use one colour per cohort in both forests (a, b) with a key under each.
- **Clinical comparisons** (S8) retain all endpoint rows, including counts for unavailable estimates. Panels a and b
  use one colour for each of the score alone, the baseline and both together.

Other differences from the standard set:

- **Figure 5f-h**: like-for-like groups (score below and above the median, Gleason score 7 or less and 8 or more, no
  or any TSG alteration), from `km/transfer_km_gradient_no_dfci__platinum.csv`. Prepare stops if its Gleason and TSG
  rows disagree with the standard panels.
- **Figure 6** (with the NE specificity export): panel c shows who was NE-stained and who was NE-positive in the bottom
  and top 20% of scores, and the caption says for each landmark whether the odds ratio among NE-stained patients
  excludes 1. The ROC curves become panels d and e.

Code: `alt_figure_run.R` (settings, dispatch), `alt_figure_style.R` (style and layout), `alt_figure_data.R` (sources and
checksums), `alt_main_figures.R`, `alt_supplement_figures.R`. Test: `Rscript tests/test_alt_figures.R` from the
repository root.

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
