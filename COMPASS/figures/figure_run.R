# Shared run logic for the COMPASS manuscript figures (ADT cohort, platinum endpoint).
# Sourced by the two entry scripts in COMPASS/notebooks/figures/:
#   final_figure_data_prep.R  stage "prepare": builds the cached figure data R needs
#   run_figure_render.R       stage "render":  draws PDFs and writes figure data tables
# Both expect `script_dir` (this folder) and `FIGURE_STAGE` to be set before sourcing.
# Run 06_prep_figure_data.ipynb first for standard groups and notebook 05_NE_specificity for
# ihc_validation_v2 (main Figure 6) and ihc_validation_tested (its tested-patients alternate).
# Flip the toggles below to run a subset of
# figure groups. Only manuscript figures are rendered.
#
# Paths and render settings can be overridden with the environment variables
# read in the configuration section. COMPASS_FIGURE_GROUPS (comma-separated
# group names) overrides the toggles, e.g. for cluster jobs:
#
#   COMPASS_FIGURE_GROUPS=transfer_survival,transfer_checklists Rscript COMPASS/notebooks/figures/run_figure_render.R
#
# Only the original primary_label set runs, under <COMPASS_FIG_ROOT>/ADT_figures.
# w_avpc_adj is disabled for preparation, rendering and manuscript_data export;
# inherited COMPASS_SUBTYPE_LABEL_VARIANT values cannot enable it.

# ---- Figure groups ----------------------------------------------------------
# Mean AUC(t): "ci" (default) shows 95% CIs; "values" prints the metric above bars/points.
# Applies to both preparation and rendering; rerun preparation after switching.
# This switch is authoritative, including when the shell inherits an older
# COMPASS_MEAN_AUC_DISPLAY=values setting. Edit it here to change both stages.
MEAN_AUC_DISPLAY <- "ci"
Sys.setenv(COMPASS_MEAN_AUC_DISPLAY=MEAN_AUC_DISPLAY)
# Prepare and render only the manuscript figures.
MANUSCRIPT_ONLY <- TRUE
# Groups select manuscript figures under <COMPASS_FIG_ROOT>/ADT_figures/main or supplement;
# aggregate plot data/statistics are also published to ADT_figures/manuscript_data/.
# Working tables, legends, captions and the legacy index remain in ADT_figure_data/.
FIGURES <- c(
  cohort                  = TRUE,  # 01_cohort: Fig 1 (consort, KM, spans, DFCI data, site counts)
  llm                     = TRUE,  # 02_llm: Fig 2 LLM subtype validation, day-0 cohort
  cohort_sensitivity      = TRUE,  # 03_univariate/cohort_sensitivity: Fig 3 supplement, metastatic labels
  federated_univariable   = TRUE,  # 03_univariate/federated: federated Fig 3, forests, KMs, trajectories
  federated_multivariable = TRUE,  # 04_multivariate/federated: federated Fig 4, performance, checklist cards
  transfer_survival       = TRUE,  # 05_transfer_survival: federated Fig 5 (no-DFCI transfer)
  transfer_checklists     = FALSE, # 06_transfer_checklists: checklist transfer grid, dropped 2026-12-03 (not cited)
  nepc_tier_specificity   = TRUE,  # notebook 04: NEPC tiers excluding higher tiers (S8)
  metastatic_transfer     = TRUE,  # notebook 04: transfer within metastatic cohorts, EN / XGBoost / DeepHit (S7)
  clinical_baselines      = TRUE,  # notebook 04: XGBoost score vs Age + Gleason (ADT clock) / Age + TSG count (sequencing clock) (S9)
  score_drivers           = TRUE,  # notebook 04: TreeSHAP drivers of the transferred XGBoost score, day 180 (S10)
  ihc_validation_v2       = TRUE,  # manuscript/05_NE_specificity: main Figure 6, lineage-finding ORs (a) + OOF LR ROCs (b-c)
  ihc_validation_tested   = FALSE) # manuscript/05_NE_specificity (tested_subset/): alternate Figure 6 among tested patients, ORs (a) + ROCs (b-d); disabled 2026-12-17
# Supplement order (2026-12-16): S1 cohort overview, S2 LLM vs metastatic, S3 cohort sensitivity, S4 checklist,
# S5 models with adjustment terms, S6 transfer model comparison, S7 metastatic transfer, S8 NEPC tier specificity.
# clinical_baselines writes S9 (S9_clinical_increment_alternate.pdf). The four-panel S9_clinical_baselines.pdf,
# alternate Figure 5 and its companion S9 were removed 2026-12-17; the next render archives any old copies.
# score_drivers writes S10 (S10_score_drivers.pdf, added 2026-12-21): mean |SHAP| in flagged cases (a) and the
# score gap by lab for caught / missed / flagged event-free patients (b), NEPC t1–t3, AVPC and platinum.
# Retired 2026-12-16: the original IHC Figure 6 (ihc_validation), S6a, the AVPC-criteria S8 (avpc_criteria) and
# S10 (adjustment_terms; the models with adjustment terms are now S5 in federated_multivariable).

# Authoritative for both entry scripts, including existing RStudio sessions.
SUBTYPE_LABEL_VARIANT <- "default"
Sys.setenv(COMPASS_SUBTYPE_LABEL_VARIANT=SUBTYPE_LABEL_VARIANT)
options(compass.subtype_label_variant=SUBTYPE_LABEL_VARIANT)

# ---- Configuration ----------------------------------------------------------
options(readr.num_threads = 1L, readr.read_lazy = FALSE)

if (!exists("script_dir")) script_dir <- file.path(Sys.getenv("CAIA_PROJECT_ROOT",
  "/data/gusev/USERS/jpconnor/code/CAIA"), "COMPASS", "figures")
pipeline_path <- normalizePath(file.path(script_dir, "COMPASS_generate_figures_pipeline.R"), mustWork = TRUE)
source(pipeline_path)
invisible(figure_mean_auc_display())
message("Mean AUC(t) display: ",figure_mean_auc_display(),
  if(figure_mean_auc_ci()) " (95% confidence intervals)" else " (numeric values)")
SUBTYPE_LABEL_VARIANTS_RUN <- SUBTYPE_LABEL_VARIANT
for (variant in SUBTYPE_LABEL_VARIANTS_RUN) {  # validates each value
  options(compass.subtype_label_variant = variant); invisible(subtype_label_variant())
}
options(compass.subtype_label_variant = SUBTYPE_LABEL_VARIANTS_RUN[[1]])
source(file.path(script_dir, "figure_workflow.R"))
source(file.path(script_dir, "figure_supplements.R"))
source(file.path(script_dir, "checklist_supplement.R"))

env_flag <- function(name, default = FALSE) {
  value <- tolower(Sys.getenv(name, if (default) "true" else "false"))
  if (!value %in% c("true", "false", "1", "0", "yes", "no")) stop(name, " must be true or false")
  value %in% c("true", "1", "yes")
}
env_workers <- function(name, default) {
  value <- suppressWarnings(as.integer(Sys.getenv(name, as.character(default))))
  if (is.na(value) || value < 1L) stop(name, " must be a positive integer")
  value
}

NEPC_PROJ_PATH <- Sys.getenv("COMPASS_DATA_ROOT", "/data/gusev/USERS/jpconnor/data/CAIA/COMPASS")
FIG_ROOT <- Sys.getenv("COMPASS_FIG_ROOT", "/data/gusev/USERS/jpconnor/figures/CAIA/COMPASS")
FIGURE_DATA_ROOT <- Sys.getenv("COMPASS_FIGURE_DATA_ROOT", file.path(NEPC_PROJ_PATH, "figure_data"))
FIGURE_STAGE <- match.arg(get0("FIGURE_STAGE", ifnotfound = "all"), c("all", "prepare", "render"))

# Cohorts compared in the Figure 3 cohort-sensitivity forest. Must match the 05 notebook.
ADT_COHORT_OPTIONS <- c("adt", "adt_noprecastrate", "adt_metastatic_adt",
  "adt_metastatic_adt_noprecastrate", "adt_metastatic_llm", "adt_metastatic_llm_noprecastrate")
COHORT_FOREST_CONFIG <- list(script = file.path(script_dir, "figure_supplements.R"),
                             cohorts = ADT_COHORT_OPTIONS, landmark = 180L)
METASTATIC_SUPPLEMENT <- list(
  prepare_script = file.path(script_dir, "figure_supplements.R"),
  r_script = file.path(script_dir, "figure_supplements.R"),
  intent = file.path(NEPC_PROJ_PATH, "mrn_lists", "adt_intent_labels_model_cohort.csv"),
  stage = Sys.getenv("COMPASS_REGEX_STAGE_PATH", file.path(
    Sys.getenv("PROFILE_DATA_PATH", "/data/gusev/USERS/jpconnor/data/PROFILE_DATA"),
    "CANCER_ANNOTATIONS", "CANCER_STAGE_NOTE_LEVEL.parquet")),
  llm = Sys.getenv("LLM_MET_LABELS_PATH", "/data/gusev/USERS/jpconnor/data/LLM_annotations/LLM_met_diagnosis/met_dx_labels.parquet"),
  icd = file.path(NEPC_PROJ_PATH, "prostate_icd_data.csv"))
RHINO_ROOT <- Sys.getenv("COMPASS_RHINO_ROOT", file.path(NEPC_PROJ_PATH, "rhino_data_v3"))
FEDERATED_SUPPLEMENT <- list(
  results = Sys.getenv("COMPASS_FEDERATED_RESULTS", file.path(RHINO_ROOT, "cox_federated_univariate_adt.csv")),
  transfer_no_dfci = Sys.getenv("COMPASS_FEDERATED_TRANSFER_NO_DFCI",
    file.path(RHINO_ROOT, "federated_transfer_adt_no_DFCI")),
  figure_data = Sys.getenv("COMPASS_FEDERATED_FIGURE_DATA", file.path(RHINO_ROOT, "figure_data")))

RENDER_PROFILE <- match.arg(tolower(Sys.getenv("COMPASS_RENDER_PROFILE", "fast")), c("fast", "publication"))
RENDER_DPI <- if (RENDER_PROFILE == "publication") 600 else 200
RENDER_OVERWRITE <- env_flag("COMPASS_RENDER_OVERWRITE")
PREPARE_OVERWRITE <- env_flag("COMPASS_PREPARE_OVERWRITE")
RENDER_WORKERS <- env_workers("COMPASS_RENDER_WORKERS", 2L)
# Preparation holds patient tables and nested plot objects in each worker.
# Keep its peak memory bounded by default; larger cluster allocations can opt in.
PREPARE_WORKERS <- env_workers("COMPASS_PREPARE_WORKERS", 1L)
MANUSCRIPT_ONLY <- TRUE

# ---- Run --------------------------------------------------------------------
stopifnot(setequal(names(FIGURES), names(FIGURE_GROUPS)))
env_groups <- trimws(strsplit(Sys.getenv("COMPASS_FIGURE_GROUPS", ""), ",", fixed = TRUE)[[1]])
env_groups <- env_groups[nzchar(env_groups)]
if (length(env_groups)) {
  unknown <- setdiff(env_groups, names(FIGURES))
  if (length(unknown)) stop("Unknown COMPASS_FIGURE_GROUPS: ", paste(unknown, collapse = ", "))
  FIGURES[] <- names(FIGURES) %in% env_groups
}
enabled_groups <- names(FIGURES)[FIGURES]
if (!length(enabled_groups)) stop("Enable at least one figure group in FIGURES.")
# Nests a root under the current variant's subfolder (none for the original set).
variant_path <- function(root) do.call(file.path, as.list(c(root, setdiff(subtype_variant_subdir(), ""))))
figure_runs <- list(); figure_configs <- list()
for (variant in SUBTYPE_LABEL_VARIANTS_RUN) {
  options(compass.subtype_label_variant = variant)
  groups <- enabled_groups
  if (!length(groups)) {
    message("Subtype-label variant ", variant, ": no enabled subtype groups, skipped")
    next
  }
  # Groups drawn only from federated exports skip the DFCI patient-level checks.
  federated_only <- all(vapply(FIGURE_GROUPS[setdiff(groups,STANDALONE_FIGURE_GROUPS)],
    function(g) identical(g$jobs, "federated"), logical(1)))

  figure_config <- list(
    data_root = NEPC_PROJ_PATH, cache_root = FIGURE_DATA_ROOT, fig_root = FIG_ROOT,
    cohorts = "adt", endpoints = "platinum", scope = if (federated_only) "federated" else "all",
    classifier_path = DEFAULT_LLM_ANNOTATIONS_PATH,
    forest_cohorts = COHORT_FOREST_CONFIG$cohorts, forest_landmark = COHORT_FOREST_CONFIG$landmark,
    metastatic = TRUE,
    metastatic_sources = METASTATIC_SUPPLEMENT[c("intent", "stage", "llm", "icd")],
    federated = TRUE,
    federated_path = FEDERATED_SUPPLEMENT$results,
    federated_transfer_no_dfci_path = FEDERATED_SUPPLEMENT$transfer_no_dfci,
    federated_figure_data_path = FEDERATED_SUPPLEMENT$figure_data,
    nepc_tier_specificity_path = Sys.getenv("COMPASS_NEPC_TIER_ROOT",
      file.path(FEDERATED_SUPPLEMENT$transfer_no_dfci,"nepc_tier_specificity")),
    # S9: notebook 04's clinical-baseline export (clinical_baselines.csv, figure_manifest.json written last).
    clinical_baselines_path = Sys.getenv("COMPASS_CLINICAL_BASELINES_ROOT",
      file.path(FEDERATED_SUPPLEMENT$transfer_no_dfci,"clinical_baselines")),
    # S10: notebook 04's score-driver export (score_driver_*.csv, figure_manifest.json written last).
    score_drivers_path = Sys.getenv("COMPASS_SCORE_DRIVERS_ROOT",
      file.path(FEDERATED_SUPPLEMENT$transfer_no_dfci,"score_drivers")),
    # Figure 6: notebook 05_NE_specificity exports (figure_manifest.json written last).
    figure6_testing_root = Sys.getenv("COMPASS_FIGURE6_TESTING_ROOT",
      file.path(NEPC_PROJ_PATH, "text_interpretation", "post_landmark", "figure_6_testing")),
    # S7: notebook 04's metastatic-transfer export (metastatic_mean_auc.csv, figure_manifest.json written last).
    metastatic_transfer_path = Sys.getenv("COMPASS_METASTATIC_TRANSFER_ROOT",
      file.path(FEDERATED_SUPPLEMENT$transfer_no_dfci,"metastatic_transfer")),
    # An explicit COMPASS_MANUSCRIPT_FIG_ROOT is the original ADT_figures root; variants nest under it.
    manuscript_fig_root = if (!nzchar(Sys.getenv("COMPASS_MANUSCRIPT_FIG_ROOT"))) figure_arm_root(FIG_ROOT,"ADT") else
      variant_path(Sys.getenv("COMPASS_MANUSCRIPT_FIG_ROOT")),
    # Working sidecars for those renderers (publication copies go to manuscript_data):
    # COMPASS_MANUSCRIPT_DATA_ROOT, else a sibling "<COMPASS_MANUSCRIPT_FIG_ROOT>_data",
    # else ADT_figure_data.
    manuscript_data_root = if (nzchar(Sys.getenv("COMPASS_MANUSCRIPT_DATA_ROOT")))
      variant_path(Sys.getenv("COMPASS_MANUSCRIPT_DATA_ROOT")) else
      if (nzchar(Sys.getenv("COMPASS_MANUSCRIPT_FIG_ROOT")))
        variant_path(paste0(sub("/+$", "", Sys.getenv("COMPASS_MANUSCRIPT_FIG_ROOT")), "_data")) else
        figure_arm_data_root(FIG_ROOT, "ADT"))

  message("Subtype-label variant: ", variant, " -> ", figure_arm_root(FIG_ROOT, "ADT"))
  message("Figure groups: ", paste(groups, collapse = ", "))
  message("Manuscript-only figures: ", MANUSCRIPT_ONLY)
  figure_run <- run_cached_figure_workflow(
    figure_config, pipeline_path, FIGURE_STAGE,
    prepare_workers = PREPARE_WORKERS, render_workers = RENDER_WORKERS,
    dpi = RENDER_DPI, pdf = FALSE,
    prepare_overwrite = PREPARE_OVERWRITE, render_overwrite = RENDER_OVERWRITE,
    metastatic_config = METASTATIC_SUPPLEMENT,
    forest_config = COHORT_FOREST_CONFIG,
    federated_config = FEDERATED_SUPPLEMENT,
    groups = groups, manuscript_only = MANUSCRIPT_ONLY)
  figure_runs[[variant]] <- figure_run; figure_configs[[variant]] <- figure_config
}
# The first set built stays available as figure_run / figure_config.
if (length(figure_runs)) {
  figure_run <- figure_runs[[1]]; figure_config <- figure_configs[[1]]
}
options(compass.subtype_label_variant = SUBTYPE_LABEL_VARIANTS_RUN[[1]])
