if (!exists("figure_style_plot", mode="function")) {
  .source_files <- Filter(Negate(is.null), lapply(sys.frames(), function(frame) frame$ofile))
  .source_file <- if(length(.source_files)) tail(.source_files,1)[[1]] else
    sub("^--file=", "", grep("^--file=", commandArgs(), value=TRUE)[1])
  source(file.path(dirname(.source_file), "figure_typography.R"), local=TRUE)
  rm(.source_files, .source_file)
}

.source_files <- Filter(Negate(is.null),lapply(sys.frames(),function(frame) frame$ofile))
.source_file <- if(length(.source_files)) tail(.source_files,1)[[1]] else
  sub("^--file=", "", grep("^--file=",commandArgs(),value=TRUE)[1])
source(file.path(dirname(.source_file),"manuscript_data.R"),local=TRUE)
rm(.source_files,.source_file)

# COMPASS figure workflow: presentation helpers, federated and manuscript
# figures, and the cached prepare/render bridge used by COMPASS/figures/figure_run.R.
# Source after COMPASS_generate_figures_pipeline.R.

# ============================================================================
# ---- publication -----------------------------------------------------------
# ============================================================================
# Presentation-only compilation. Statistical inputs and cached RDS stay in data.
figure_slug <- function(x) tolower(gsub("^_|_$", "", gsub("[^A-Za-z0-9]+", "_", x)))

# Each arm has two sibling folders under the figure root: <arm>_figures holds
# PDFs (plus ADT's manuscript_data publication bundle), and <arm>_figure_data
# holds working tables, legends, captions and the legacy HTML index.
# The w_avpc_adj subtype-label variant (subtype_variant_subdir() in
# COMPASS_generate_figures_pipeline.R) nests the ADT arm one level deeper, e.g.
# ADT_figures/w_avpc_adj and ADT_figure_data/w_avpc_adj.
figure_variant_subdir <- function(arm) {
  if (!identical(arm, "ADT") || !exists("subtype_variant_subdir", mode = "function")) return("")
  subtype_variant_subdir()
}
figure_arm_dir <- function(fig_root, arm, suffix) {
  root <- file.path(fig_root, paste0(arm, suffix))
  sub <- figure_variant_subdir(arm)
  if (nzchar(sub)) file.path(root, sub) else root
}
figure_arm_root <- function(fig_root, arm = "ADT") figure_arm_dir(fig_root, arm, "_figures")
figure_arm_data_root <- function(fig_root, arm = "ADT") figure_arm_dir(fig_root, arm, "_figure_data")
figure_arm_data_path <- function(path) sub("/(ADT|ARPI)_figures/", "/\\1_figure_data/", path)

# Data root for the standalone manuscript renderers (reviewer_supplements,
# nepc_tier_specificity): working sidecars stay separate
# from the publication bundle inside manuscript_data. figure_run.R sets
# config$manuscript_data_root; otherwise an <arm>_figures root maps to
# <arm>_figure_data and any other root to a sibling "<root>_data".
figure_manuscript_data_root <- function(config) {
  if (!is.null(config$manuscript_data_root)) return(config$manuscript_data_root)
  root <- config$manuscript_fig_root
  if (is.null(root)) return(figure_arm_data_root(config$fig_root, "ADT"))
  root <- sub("/+$", "", root)
  mapped <- sub("/+$", "", figure_arm_data_path(paste0(root, "/")))
  if (!identical(mapped, root)) mapped else paste0(root, "_data")
}

# Moves a data folder left inside the figure exports by earlier runs into the
# renderer cache (recoverable), then drops the emptied export folder.
figure_retire_export_data <- function(folder, cache) {
  old <- file.path(folder, FIGURE_SIDECAR_DIR)
  if (dir.exists(old)) {
    archive <- file.path(cache, "previous_exports", paste0("data-", format(Sys.time(), "%Y%m%d%H%M%S")))
    dir.create(dirname(archive), recursive = TRUE, showWarnings = FALSE)
    if (!file.rename(old, archive)) stop("Cannot move legacy figure data out of the exports: ", old)
  }
  if (dir.exists(folder) && !length(list.files(folder, all.files = TRUE, no.. = TRUE))) unlink(folder, recursive = TRUE)
  invisible(old)
}

# Paths outside an arm root (scratch directories) keep the older layout: a
# "data" folder beside the figures.
FIGURE_SIDECAR_DIR <- "data"
figure_sidecar_path <- function(path) {
  if (grepl("/(ADT|ARPI)_figure_data/", path)) return(path)
  mapped <- figure_arm_data_path(path)
  if (!identical(mapped, path)) return(mapped)
  if (basename(dirname(path)) == FIGURE_SIDECAR_DIR) return(path)
  file.path(dirname(path), FIGURE_SIDECAR_DIR, basename(path))
}

# Export sections under each arm root, numbered so file browsers and the HTML
# index list them in reading order. Univariate and multivariate results are
# split into DFCI-only ("internal") and pooled-site ("federated") halves;
# models refit without DFCI count as multivariate, and only their scoring at
# DFCI is a transfer. Every non-canonical cohort is a cohort sensitivity.
FIGURE_SECTIONS <- c(cohort = "01_cohort", llm = "02_llm",
  univariate_internal = "03_univariate/internal", univariate_federated = "03_univariate/federated",
  multivariate_internal = "04_multivariate/internal", multivariate_federated = "04_multivariate/federated",
  transfer = "05_transfer_survival", transfer_checklists = "06_transfer_checklists", cohort_sensitivity = "03_univariate/cohort_sensitivity")
FIGURE_CANONICAL_COHORT <- "all__incl"
figure_internal_path <- function(path) grepl("/(03_univariate|04_multivariate)/internal(/|$)", path)
# Pre-restructure top-level folders, archived once their job re-renders.
FIGURE_RETIRED_FOLDERS <- c("cohort", "labels", "associations", "prediction",
  "trajectories", "federated", "compiled", "manuscript figures", "06_cohort_sensitivity", "05_transfer")

figure_public_path <- function(path) {
  if (!grepl("/by_figure/", path, fixed = TRUE)) return(path)
  root <- sub("/by_figure/.*$", "", path)
  parts <- strsplit(sub("^.*?/by_figure/", "", path), "/", fixed = TRUE)[[1]]
  group <- parts[1]; leaf <- tail(parts, 1)
  artifact <- paste(parts[seq.int(2, length(parts)-1)], collapse = "_")
  section <- switch(group, figure1 = , androgen_pre_adt_coverage = , figure1s_analysis_sets = "cohort",
    figure2v3_llm = , km_llm = "llm",
    cohort_comparison = , supplement_adt_intent = , metastatic_labels = "cohort_sensitivity",
    # Co-mutation KM curves are somatic univariate associations; the rest of
    # Figure 4 is multivariable models and their sensitivity analyses.
    figure4 = if (grepl("^h_comutation", artifact)) "univariate_internal" else "multivariate_internal",
    federated = "univariate_federated", "univariate_internal")
  topic <- FIGURE_SECTIONS[[section]]
  # Univariate KM curves and lab trajectories have their own folders; per-lab
  # panels are nested by lab beneath them.
  if (group == "labs") {
    topic <- file.path(topic, if (startsWith(parts[4], "km_")) "km" else "trajectories", figure_slug(parts[3]))
    artifact <- paste(parts[4:(length(parts)-1)], collapse = "_")
  }
  cohort <- paste(strsplit(leaf, "__", fixed = TRUE)[[1]][-1], collapse = "__")
  if (nzchar(cohort) && cohort != FIGURE_CANONICAL_COHORT && section != "cohort_sensitivity")
    topic <- file.path(FIGURE_SECTIONS[["cohort_sensitivity"]], cohort, topic)
  artifact <- sub("^[a-h]_", "", artifact)
  artifact <- sub("^sequencing_", "somatic_", artifact)
  artifact <- sub("gleason_platinum_km_gleason_score", "gleason_km", artifact)
  artifact <- gsub("(^|_)(platinum|nepc)(_|$)", "_", artifact)
  # Restore strata names: an endpoint in a trajectory artifact is the grouping,
  # not redundant endpoint metadata.
  if (group == "labs") artifact <- paste(parts[4:(length(parts)-1)], collapse = "_")
  artifact <- gsub("landmark([0-9]+)", "lm\\1", artifact)
  if (group == "figure3") artifact <- paste0("labs_", artifact)
  if (group == "cohort_comparison" && grepl("^_?lm", artifact)) artifact <- paste0("cohort_forest_", artifact)
  if (group == "androgen_pre_adt_coverage") artifact <- paste0("pre_adt_coverage_", artifact)
  artifact <- figure_slug(artifact)
  if(artifact=="time_to") artifact <- "time_to_event"
  if(artifact=="km") artifact <- "event_free_survival"
  if (section == "univariate_internal" && group != "labs") {
    if (group == "KM_curves" || grepl("(^|_)km(_|$)", artifact) || startsWith(artifact, "comutation_"))
      topic <- file.path(topic, "km")
    else if (group %in% c("gam_trajectories", "androgen_trajectories", "androgen_distributions"))
      topic <- file.path(topic, "trajectories")
  }
  file.path(root, topic, paste0(artifact, "__", leaf))
}

# Federated outputs are written by stem rather than through by_figure.
figure_federated_section <- function(stem) {
  section <- if (grepl("^transfer_(checklist_|predictive_checklist_|all_models_supplement)", stem)) "transfer_checklists" else
    if (grepl("^transfer_", stem)) "transfer" else
    if (grepl("^(elasticnet|xgboost|deephit|checklist)_", stem)) "multivariate_federated" else
    if (grepl("^(site_incidence|federated_cohort_km)", stem)) "cohort" else "univariate_federated"
  FIGURE_SECTIONS[[section]]
}
# Pooled KM curves and trajectories mirror the local km/<lab>/ and trajectories/<lab>/ folders.
federated_univariate_folder <- function(stem) {
  if (grepl("^transfer_km_", stem)) return("km")
  kind <- if (grepl("^federated_km_", stem)) "km" else if (grepl("^federated_trajectory_", stem)) "trajectories" else
    return(character())
  lab <- sub("^federated_(km_quintile|trajectory)_(.+?)(_landmark[0-9]+)?(_by_site)?$", "\\2", stem, perl = TRUE)
  if (lab == "summary") kind else file.path(kind, lab)
}
federated_output_path <- function(arm_root, stem, extension = "") {
  do.call(file.path, as.list(c(arm_root, figure_federated_section(stem), federated_univariate_folder(stem),
    paste0(stem, "__platinum", extension))))
}

# Manuscript figures sit in their section.
# A key may carry a "__<variant>" suffix (alternative versions of one figure);
# variants share their base key's section.
MANUSCRIPT_SECTIONS <- c(`01_cohort_overview` = "cohort", `02_llm_nepc_avpc` = "llm",
  `03_cohort_sensitivity_supplement` = "cohort_sensitivity",
  federated_03_univariable = "univariate_federated", federated_04_multivariable = "multivariate_federated",
  federated_05_transfer_no_dfci = "transfer", federated_06_checklist_no_dfci = "transfer_checklists")
manuscript_base_key <- function(key) sub("__.*$", "", key)
manuscript_folder <- function(arm_root, key) {
  base <- manuscript_base_key(key)
  if (!base %in% names(MANUSCRIPT_SECTIONS)) stop("No manuscript section defined for: ", key)
  file.path(arm_root, FIGURE_SECTIONS[[MANUSCRIPT_SECTIONS[[base]]]], "manuscript")
}

figure_overview_km_landmark <- function() {
  value <- Sys.getenv("COMPASS_COMBINED_KM_LANDMARK","180")
  if(!value %in% c("0","180"))
    stop("COMPASS_COMBINED_KM_LANDMARK must be 0 or 180.")
  as.integer(value)
}

figure_dfci_overview_spec <- function(landmark=figure_overview_km_landmark()) {
  stopifnot(landmark %in% c(0,180))
  list(key=paste0("dfci_labs_overview_km_lm",landmark),
    title=paste0("DFCI lab associations, trajectories and extreme-decile survival (KM day ",landmark,")"),
    width=24, height=22, cols=6, row_heights=c(8,7,7),
    layout_matrix=rbind(c(1,1,1,2,2,2),c(3,3,3,4,4,4),c(5,5,5,6,6,6)),
    members=c(paste0("figure3_univariate_platinum_landmark",c(0,180)),
      "longitudinal_platinum_psa_log",paste0("km_quintile_psa_landmark",landmark),
      "longitudinal_platinum_testosterone_log",paste0("km_quintile_testosterone_landmark",landmark)),
    panel_tags=letters[1:6], keep_individuals=TRUE, endpoint="platinum",
    shared_caption=FALSE, shared_legend=FALSE)
}

# Supplementary non-androgen DFCI labs: each row pairs the trajectory (log1p for
# the right-skewed enzymes, raw otherwise) with the extreme-decile KM.
DFCI_SUPPLEMENT_LAB_SCALES <- c(LDH="log1p",Hemoglobin="raw",Albumin="raw",`Alkaline phosphatase`="log1p")
figure_dfci_supplement_labs_spec <- function(landmark=figure_overview_km_landmark(),
                                             scales=DFCI_SUPPLEMENT_LAB_SCALES) {
  stopifnot(landmark %in% c(0,180))
  slugs <- figure_slug(names(scales))
  n <- length(slugs)
  list(key=paste0("dfci_supplement_labs_lm",landmark),
    title=paste0("DFCI supplementary lab trajectories and extreme-decile survival (KM day ",landmark,")"),
    width=16, height=5.5*n, cols=2, layout_matrix=matrix(seq_len(2*n),ncol=2,byrow=TRUE),
    members=as.vector(rbind(paste0("longitudinal_platinum_",slugs,ifelse(scales=="log1p","_log","")),
      sprintf("km_quintile_%s_landmark%d",slugs,landmark))),
    panel_tags=letters[seq_len(2*n)], keep_individuals=TRUE, endpoint="platinum", multi_lab=TRUE,
    shared_caption=FALSE, shared_legend=FALSE)
}

# Figure 2 is drawn once per cohort; stems are figure2v3_<variant>_<panel>.
FIGURE2_COHORTS <- c(lm0="DFCI analysis cohort")
FIGURE2_PANELS <- c("confusion_matrix", "metric_bar", "subtype_landscape", "enrichment")
figure2v3_variant <- function(stem) {
  pattern <- sprintf("^figure2v3_(%s)_(%s)$", paste(names(FIGURE2_COHORTS), collapse="|"),
    paste(FIGURE2_PANELS, collapse="|"))
  ifelse(grepl(pattern, stem), sub(pattern, "\\1", stem), NA_character_)
}
figure2v3_panel <- function(stem) sub("^figure2v3_[^_]+_", "", stem)
figure2v3_stems <- function(variant) paste0("figure2v3_", variant, "_", FIGURE2_PANELS)

figure_compilation_spec <- function(stem) {
  cohort_panels <- c("figure1a_consort", "figure1b_km", "figure1c_span",
    "figure1c_dx_to_tx", "figure1c_time_to_platinum")
  if (stem %in% cohort_panels)
    return(list(key="figure1_cohort", title="Cohort selection and follow-up",
      width=22.5, height=11, cols=3, keep_individuals=TRUE,
      members=cohort_panels, panel_tags=letters[1:5],
      layout_matrix=rbind(c(1,2,3),c(1,4,5)),
      shared_caption=FALSE, shared_legend=FALSE))
  if (grepl("^figure3_univariate_(platinum|nepc)_landmark[0-9]+$", stem))
    return(list(key="labs_univariate_all_landmarks", title="Univariate lab associations",
      width=16, height=9, cols=2, keep_individuals=TRUE,
      shared_caption=FALSE, shared_legend=TRUE))
  llm_variant <- figure2v3_variant(stem)
  if (!is.na(llm_variant) && figure2v3_panel(stem) %in% c("confusion_matrix", "metric_bar"))
    return(list(key=paste0("classifier_validation_", llm_variant),
      title=paste("Subtype classifier validation:", FIGURE2_COHORTS[[llm_variant]]), width=12, height=6, cols=2,
      keep_individuals=TRUE, shared_caption=TRUE, shared_legend=FALSE))
  if (!is.na(llm_variant) && figure2v3_panel(stem) %in% c("subtype_landscape", "enrichment"))
    return(list(key=paste0("subtype_platinum_", llm_variant),
      title=paste("Subtype landscape and platinum enrichment:", FIGURE2_COHORTS[[llm_variant]]), width=15, height=7, cols=2,
      keep_individuals=TRUE, shared_caption=FALSE, shared_legend=FALSE))
  if (grepl("^figure4[acd]_", stem)) {
    key <- sub("_(auc|cindex)_[^_]+$", "", stem)
    title <- if (grepl("somatic", key)) "Somatic vs. labs sensitivity" else "Labs vs. age baseline"
    # One discrimination panel (mean AUC(t)) per figure; the C-index panel was retired.
    return(list(key=sub("^figure4[a-z]_", "", key), title=title, width=8.5, height=6.5, cols=1,
      shared_caption=TRUE, shared_legend=TRUE))
  }
  # Risk-score stratification KMs: one page per scheme x source x landmark,
  # and one per clinical stratifier for the within-level panels.
  if (grepl("^figure4f_riskstrat_", stem)) {
    key <- sub("^figure4f_(riskstrat_(test|cv_oof)_(full|gleason_somatic_(cox|xgboost)|gleason_(cox|xgboost)))_.*_landmark([0-9]+)$",
               "\\1_lm\\6", stem, perl=TRUE)
    return(list(key=key, title="Labs risk score vs. clinical stratifiers: KM", width=21, page_row_height=6.5,
      cols=3, page_size=9, shared_caption=TRUE, shared_legend=FALSE))
  }
  if (grepl("^figure4g_withinstrat_", stem)) {
    # Stratifier slugs are known; level slugs vary, so match the stratifier.
    strat <- sub("^(gleason|stage|tp53_rb1|tp53|pten|rb1|trio_burden|trio_combinations)_.*$", "\\1",
      sub("^figure4g_withinstrat_(test|cv_oof)_", "", stem), perl=TRUE)
    scheme <- sub("^figure4g_withinstrat_(test|cv_oof)_.*$", "\\1", stem)
    landmark <- sub("^.*_landmark([0-9]+)$", "\\1", stem)
    return(list(key=paste0("withinstrat_", scheme, "_", strat, "_lm", landmark),
      title="Labs risk within clinical strata: KM", width=21, page_row_height=6.5,
      cols=3, page_size=9, shared_caption=TRUE, shared_legend=FALSE))
  }
  if (grepl("^figure4b_importance_", stem)) {
    model <- sub("^.*_(cox|xgb)_landmark.*$", "\\1", stem)
    return(list(key=paste0("importance_",model), title=paste(if(model=="cox") "Elastic-Net Cox" else "XGBoost", "feature importance"),
      width=19, height=8, cols=3, shared_caption=TRUE, shared_legend=TRUE))
  }
  if (grepl("^km_quintile_", stem))
    return(list(key=sub("_landmark[0-9]+$", "", stem), title="Lab extremes: time to platinum",
      width=24, height=7.5, cols=3, keep_individuals=TRUE, shared_caption=TRUE, shared_legend=FALSE))
  if (grepl("^figure3b_sequencing_(snv|any)_.*_km_", stem)) {
    variant_mode <- sub("^figure3b_sequencing_(snv|any)_.*$", "\\1", stem)
    return(list(key=paste0("somatic_", variant_mode, "_carrier_km"),
      title=paste(if (variant_mode == "snv") "SNV" else "Any-alteration", "carrier status: time to platinum"),
      width=16, height=12, cols=2, page_size=4, shared_caption=TRUE, shared_legend=FALSE))
  }
  NULL
}

# A panel can belong to both an existing paired export and a complete figure.
figure_compilation_specs <- function(stem) {
  spec <- figure_compilation_spec(stem)
  specs <- if(is.null(spec)) list() else list(spec)
  llm_variant <- figure2v3_variant(stem)
  if(!is.na(llm_variant)) specs <- c(specs, list(list(
    key=paste0("figure2v3_llm_", llm_variant),
    title=paste("LLM annotation validation and subtype landscape:", FIGURE2_COHORTS[[llm_variant]]),
    width=16, height=12, cols=2, keep_individuals=TRUE,
    members=figure2v3_stems(llm_variant), panel_tags=letters[1:4],
    shared_caption=FALSE, shared_legend=FALSE)))
  for(compiled in list(figure_dfci_overview_spec(),figure_dfci_supplement_labs_spec()))
    if(stem %in% compiled$members) specs <- c(specs,list(compiled))
  specs
}

figure_measure_device <- function(path, width, height) {
  figure_require_font()
  if (requireNamespace("ragg", quietly=TRUE)) ragg::agg_png(path, width=width, height=height, units="in", res=144)
  else grDevices::png(path, width=width, height=height, units="in", res=144, type="cairo")
}

figure_grob <- function(plot, width, height, directory=tempdir()) {
  path <- tempfile(".measure-", tmpdir=directory, fileext=".png")
  figure_measure_device(path, width, height)
  device <- grDevices::dev.cur()
  on.exit({
    if(device %in% grDevices::dev.list()) grDevices::dev.off(device)
    unlink(path)
  }, add=TRUE)
  if (inherits(plot,"ggplot")) figure_plot_grob(prepare_figure_text(plot,width)) else figure_style_grob(plot)
}

figure_combine <- function(items, spec, directory) {
  is_volcano <- identical(spec$key,"labs_univariate_all_landmarks")
  is_overview <- startsWith(spec$key,"dfci_labs_overview_")
  volcano_panels <- vapply(items,function(x) grepl("^figure3_univariate_",x$stem),logical(1))
  # Compare landmarks on common axes, without dropping observations or changing
  # the source plots used by the individual exports. Empty panels stay explicit.
  if(is_volcano || is_overview) {
    axes <- lapply(items,function(x) x$plot$coordinates$limits)
    available <- volcano_panels & vapply(axes,function(x) length(x$x)==2 && length(x$y)==2,logical(1))
    if(any(available)) {
      xlim <- range(unlist(lapply(axes[available],`[[`,"x")),finite=TRUE)
      ylim <- range(unlist(lapply(axes[available],`[[`,"y")),finite=TRUE)
      for(i in which(available)) items[[i]]$plot <- items[[i]]$plot +
        ggplot2::coord_cartesian(xlim=xlim,ylim=ylim)
    }
  }
  captions <- lapply(items, function(x) if(inherits(x$plot,"ggplot")) x$plot$labels$caption else NULL)
  same_caption <- isTRUE(spec$shared_caption) && length(captions) > 1 &&
    all(vapply(captions, identical, logical(1), captions[[1]]))
  legends <- list(); grobs <- list()
  for (i in seq_along(items)) {
    p <- items[[i]]$plot; stem <- items[[i]]$stem
    if (inherits(p,"ggplot")) {
      title <- p$labels$title
      if (volcano_panels[i]) {
        title <- paste0("Landmark ",sub("^.*landmark","",stem)," days")
      } else if (grepl("^figure4[acd]_",stem)) {
        # Counts formerly in the supertitle belong to the panel subtitle now.
        if (length(title) && grepl("\n",title)) p <- p + ggplot2::labs(
          subtitle=paste(c(p$labels$subtitle,sub("^[^\n]*\n", "",title)),collapse="\n"))
        title <- if(grepl("cindex",stem)) "C-index" else "Mean AUC(t)"
      } else if (grepl("^figure4b_|^km_quintile_",stem)) {
        title <- paste0("Landmark ", sub("^.*landmark", "",stem), " days")
        if (grepl("^km_quintile_",stem)) {
          lab <- sub("^km_quintile_(.*)_landmark.*$", "\\1",stem)
          spec$title <- paste(if(lab=="psa") "PSA" else tools::toTitleCase(gsub("_"," ",lab)), "extremes: time to platinum")
          if(is_overview) title <- paste(if(lab=="psa") "PSA" else "Testosterone",
            sprintf("bottom vs top %d%%",round(100*LAB_EXTREME_FRACTION)),paste0("(day ",sub("^.*landmark","",stem),")"))
        }
      } else if (grepl("^figure4[fg]_",stem)) {
        # Compiled titles are dropped; the stratifier/level must stay on the panel.
        p <- p + ggplot2::labs(subtitle=paste(c(title,p$labels$subtitle),collapse=" \u2014 "))
      } else if (grepl("^figure3b_.*_km_",stem)) {
        title <- sub(" carrier status: time to platinum$", "", title)
      } else if (!is.na(figure2v3_variant(stem))) {
        title <- switch(figure2v3_panel(stem), confusion_matrix="Agreement with chart review",
          metric_bar="Classification metrics", subtype_landscape="Subtype composition",
          enrichment="Platinum enrichment")
      } else if (startsWith(stem,"adt_labels_")) {
        title <- switch(stem, adt_labels_llm_vs_regex_max_any="LLM vs regex stage",
          adt_labels_adt_vs_llm="ADT intent vs LLM", title)
      }
      p <- p + ggplot2::labs(title=NULL) # retain letter tags; descriptions live in the catalog/legends
      tag <- if(length(spec$panel_tags)) spec$panel_tags[i] else letters[i]
      p <- p + ggplot2::labs(tag=tag) +
        ggplot2::theme(plot.tag=ggplot2::element_text(size=18,face="bold"),
          axis.title=ggplot2::element_text(face="bold"))
      if (same_caption) p <- p + ggplot2::labs(caption=NULL)
      # Shared captions/legends do not remove per-panel n/events in KM legends.
      if (isTRUE(spec$shared_legend)) {
        if(!length(legends)) {
          g <- figure_grob(p, spec$width/spec$cols, spec$height-1, directory)
          boxes <- g$grobs[grepl("^guide-box",g$layout$name)]
          boxes <- Filter(function(x) inherits(x,"gtable"), boxes)
          if (length(boxes)) legends <- boxes[1]
        }
        p <- p + ggplot2::theme(legend.position="none")
      }
      # Long category names need space at the smaller compiled panel width.
      if(!volcano_panels[i]) p <- p + ggplot2::theme(plot.title=ggplot2::element_text(size=13,face="bold"),
        axis.title=ggplot2::element_text(size=12,face="bold"), axis.text=ggplot2::element_text(size=11),
        legend.text=ggplot2::element_text(size=10), plot.caption=ggplot2::element_text(size=9))
      # The flowchart has no axes; resizing must not revive theme_void labels.
      if(stem=="figure1a_consort") p <- p + ggplot2::labs(x=NULL,y=NULL) +
        ggplot2::theme(axis.text=ggplot2::element_blank())
    }
    panel_width <- spec$width/spec$cols
    panel_height <- spec$height/ceiling(length(items)/spec$cols)
    if(!is.null(spec$layout_matrix)) {
      cells <- which(spec$layout_matrix==i,arr.ind=TRUE)
      panel_width <- spec$width * length(unique(cells[,"col"])) / ncol(spec$layout_matrix)
      heights <- if(is.null(spec$row_heights)) rep(1,nrow(spec$layout_matrix)) else spec$row_heights
      panel_height <- spec$height * sum(heights[unique(cells[,"row"])]) / sum(heights)
    }
    grobs[[i]] <- figure_grob(p,panel_width,panel_height,directory)
  }
  caption <- if(same_caption) captions[[1]] else NULL
  # Identity/title remain in filenames and the catalog, not in a supertitle.
  # Explicit population caveats (federated comparisons) must remain visible.
  if(length(spec$context)) caption <- paste(c(caption,spec$context),collapse="\n")
  bottom <- list()
  if(length(legends)) bottom <- c(bottom,legends)
  if(length(caption) && nzchar(caption)) bottom <- c(bottom,list(grid::textGrob(
    paste(unlist(lapply(strsplit(caption,"\n",fixed=TRUE)[[1]],strwrap,
      width=floor(spec$width*12))),collapse="\n"),gp=figure_text_gpar("body"))))
  # Reserve the actual legend/caption heights. Equal null rows can overlap or
  # clip multi-line captions when this footer is nested as arrangeGrob's bottom.
  footer <- if(length(bottom)) gridExtra::arrangeGrob(grobs=bottom,ncol=1,
    heights=do.call(grid::unit.c,lapply(bottom,function(g)
      (if(inherits(g,"gtable")) sum(g$heights) else grid::grobHeight(g)) + grid::unit(4,"pt")))) else NULL
  if(!is.null(footer)) footer <- gtable::gtable_add_rows(footer,grid::unit(12,"pt"),pos=-1)
  combined <- do.call(gridExtra::arrangeGrob,c(list(grobs=grobs,ncol=spec$cols,
    bottom=footer,
    padding=grid::unit(1,"lines")),
    if(!is.null(spec$layout_matrix)) list(layout_matrix=spec$layout_matrix),
    if(!is.null(spec$row_heights)) list(heights=spec$row_heights)))
  attr(combined,"compass_compiled") <- TRUE
  combined
}

figure_html_escape <- function(x) {
  x <- gsub("&","&amp;",x,fixed=TRUE); x <- gsub("<","&lt;",x,fixed=TRUE)
  x <- gsub(">","&gt;",x,fixed=TRUE); gsub('"',"&quot;",x,fixed=TRUE)
}

figure_href <- function(path) paste(vapply(strsplit(path,"/",fixed=TRUE)[[1]],
  utils::URLencode,character(1),reserved=TRUE),collapse="/")

# Move tables/notes left beside figures by earlier exports into the sidecar
# folder. When both copies exist the newer one wins. by_figure/ is left to the
# archiver, and manuscript captions already have their own folder.
figure_relocate_sidecars <- function(root) {
  paths <- list.files(root,recursive=TRUE,full.names=TRUE,pattern="\\.(csv|md|txt|html)$")
  rel <- substring(paths,nchar(root)+2)
  in_arm <- grepl("/(ADT|ARPI)_figures$",root)
  stray <- !grepl("(^|/)(by_figure|main|supplements|manuscript_data)/",rel) &
    (in_arm | !basename(dirname(paths)) %in% c(FIGURE_SIDECAR_DIR,"captions"))
  for(path in paths[stray]) {
    target <- figure_sidecar_path(path)
    # Older exports kept tables in a data/ subfolder; the data tree mirrors the sections directly.
    if(in_arm && basename(dirname(target))==FIGURE_SIDECAR_DIR)
      target <- file.path(dirname(dirname(target)),basename(target))
    dir.create(dirname(target),recursive=TRUE,showWarnings=FALSE)
    if(file.exists(target) && file.mtime(target) >= file.mtime(path)) {
      if(unlink(path)!=0) stop("Cannot remove superseded table: ",path)
    } else if(!file.rename(path,target)) stop("Cannot move table into ",FIGURE_SIDECAR_DIR,"/: ",path)
  }
  invisible(paths[stray])
}

# Map selected figure sources to manuscript filenames.
manuscript_renders_plan <- function() {
  manuscript <- function(key) file.path(FIGURE_SECTIONS[[MANUSCRIPT_SECTIONS[[manuscript_base_key(key)]]]],
    "manuscript",paste0(key,".pdf"))
  keys <- list(
    main=c("02_llm_nepc_avpc__lm0","federated_03_univariable","federated_04_multivariable",
      "federated_05_transfer_no_dfci__top_bottom_20_all_endpoints"),
    supplement=c("01_cohort_overview","03_cohort_sensitivity_supplement",
      "federated_04_multivariable__full_features",FEDERATED_TRANSFER_MODEL_COMPARISON_KEY))
  # Checklist transfer grid dropped 2026-12-03 (not cited in the text); uncomment here and the
  # data.frame below, set transfer_checklists=TRUE in figure_run.R and rerun notebook 04's grid cell.
  # grid <- vapply(seq_len(nrow(FEDERATED_CHECKLIST_GRID)),function(i) federated_checklist_grid_key(
  #   federated_checklist_cell(FEDERATED_CHECKLIST_GRID$landmark_days[i],FEDERATED_CHECKLIST_GRID$horizon_days[i])),character(1))
  plan <- rbind(
    data.frame(source=vapply(keys$main,manuscript,character(1)),
      target=file.path("main",paste0(c("02_llm_phenotyping","03_federated_lab_associations",
        "04_federated_predictions","05_federated_transfer_to_DFCI"),".pdf"))),
    data.frame(source=file.path(FIGURE_SECTIONS[["multivariate_federated"]],"checklist_supplement__platinum.pdf"),
      target=file.path("supplement","S4_checklist_supplement_platinum.pdf")),
    data.frame(source=vapply(keys$supplement,manuscript,character(1)),
      target=file.path("supplement",paste0(c("S1_cohort_overview","S3_cohort_sensitivity",
        "S5_models_with_adjustment_terms","S6_transfer_model_comparison"),".pdf"))),
    data.frame(source=vapply(c("federated_05_transfer_no_dfci__clinical_alternate",
      "federated_05_transfer_no_dfci__clinical_companion"),manuscript,character(1)),
      target=c("main/05_federated_transfer_to_DFCI_alternate.pdf","supplement/S9_transfer_companion_alternate.pdf")),
    # Main Figure 6, S7 and S8 (NEPC tiers) are written by the standalone renderers.
    # data.frame(source=vapply(grid,manuscript,character(1)),
    #   target=file.path("supplement","federated_checklist_transfer",paste0(grid,".pdf"))),
    data.frame(source=file.path(FIGURE_SECTIONS[["cohort_sensitivity"]],"adt_vs_llm__platinum__all__incl.pdf"),
      target=file.path("supplement","S2_llm_metastatic_vs_adt_intent.pdf")))
  rownames(plan) <- NULL
  plan
}

# Resolve the selected source to its final manuscript filename, preserving
# the checklist family subfolders specified by the export plan.
figure_manuscript_destination <- function(destination, fig_root) {
  root <- figure_arm_root(fig_root, "ADT")
  relative <- paste0(substring(destination, nchar(root) + 2L), ".pdf")
  plan <- manuscript_renders_plan()
  index <- match(relative, plan$source)
  if (is.na(index)) stop("No manuscript destination for ", destination)
  target <- plan$target[index]
  file.path(root, tools::file_path_sans_ext(target))
}


# Names are the group whose render retires the file; "always" is retired by any render of the main
# workflow (its own group no longer exists). Retired 2026-12-16: S8 (AVPC criteria) and S10 (models with
# adjustment terms; now S5, renamed below).
FIGURE_RETIRED_SUPPLEMENTS <- c(transfer_checklists="S7_federated_checklist_transfer_to_DFCI.pdf",
  transfer_survival="S9_transfer_cox_hr_cohorts.pdf",
  transfer_survival="S6_full_transfer_to_dfci.pdf",
  federated_multivariable="S5_multivariable_full_features.pdf",
  # Supplements reordered 2026-12-16: the transfer model comparison moved S9 -> S6.
  transfer_survival="S9_transfer_model_comparison.pdf",
  always="S8_avpc_criteria.pdf",
  always="S10_models_with_adjustment_terms.pdf",
  always="S10_models_without_adjustment_terms.pdf")
figure_archive_removed_supplements <- function(config, groups) {
  retired <- FIGURE_RETIRED_SUPPLEMENTS
  root <- config$manuscript_fig_root
  if(is.null(root)) root <- figure_arm_root(config$fig_root,"ADT")
  paths <- file.path(root,"supplement",retired[names(retired) %in% c(groups,"always")])
  paths <- paths[file.exists(paths)]
  if(!length(paths)) return(invisible(NULL))
  parent <- file.path(config$cache_root,"previous_exports")
  dir.create(parent,recursive=TRUE,showWarnings=FALSE)
  archive <- tempfile("removed-supplements-",tmpdir=parent)
  dir.create(archive)
  for(path in paths) {
    target <- file.path(archive,basename(path))
    if(!file.copy(path,target) || !identical(unname(tools::md5sum(path)),unname(tools::md5sum(target))))
      stop("Cannot verify retired supplement archive: ",path)
    if(unlink(path)!=0) stop("Cannot retire archived supplement: ",path)
  }
  invisible(archive)
}

figure_write_catalog <- function(config, prepared) {
  scenes <- unlist(lapply(prepared,function(m) m$scenes),recursive=FALSE)
  for (arm in c("ADT","ARPI")) {
    root <- figure_arm_root(config$fig_root,arm); data_root <- figure_arm_data_root(config$fig_root,arm)
    if(!dir.exists(root)) next
    figure_relocate_sidecars(root)
    skip <- "/by_figure/|/main/|/supplements/|/manuscript_renders/"
    fig_paths <- list.files(root,recursive=TRUE,full.names=TRUE,pattern="\\.pdf$")
    data_paths <- if(dir.exists(data_root)) list.files(data_root,recursive=TRUE,full.names=TRUE,pattern="\\.(csv|md)$") else character()
    data_paths <- data_paths[dirname(data_paths)!=data_root | basename(data_paths)!="manifest.csv"]
    fig_paths <- fig_paths[!grepl(skip,fig_paths)]; data_paths <- data_paths[!grepl(skip,data_paths)]
    paths <- c(fig_paths,data_paths)
    if(!length(paths)) next
    rel <- c(substring(fig_paths,nchar(root)+2),substring(data_paths,nchar(data_root)+2))
    # Index sections are the export sections, internal/federated kept apart.
    split_sections <- unique(dirname(FIGURE_SECTIONS[grepl("/",FIGURE_SECTIONS)]))
    records <- lapply(seq_along(paths),function(i) {
      stem <- tools::file_path_sans_ext(basename(paths[i]))
      segments <- strsplit(rel[i],"/",fixed=TRUE)[[1]]
      topic <- if(segments[1] %in% split_sections && length(segments)>2)
        paste(segments[1:2],collapse="/") else segments[1]
      fields <- strsplit(stem,"__",fixed=TRUE)[[1]]
      matches <- Filter(function(s) identical(s$destination,tools::file_path_sans_ext(paths[i])),scenes)
      title <- if(length(matches)) matches[[1]]$title else gsub("_"," ",fields[1])
      data.frame(path=rel[i],topic=topic,figure_id=fields[1],
        endpoint=if(length(fields)>1) fields[2] else "",cohort=if(length(fields)>2) paste(fields[-c(1,2)],collapse="__") else "",
        landmark=if(length(matches)) matches[[1]]$landmark else "",title=title,
        format=tools::file_ext(paths[i]),stringsAsFactors=FALSE)
    })
    registry <- do.call(rbind,records)
    # Keep metadata for previously rendered cohorts outside this run's scope.
    old_path <- file.path(data_root,"manifest.csv")
    if(file.exists(old_path)) {
      previous <- readr::read_csv(old_path,show_col_types=FALSE,col_types=readr::cols(.default="c"))
      for(i in seq_len(nrow(registry))) {
        old <- match(registry$path[i],previous$path)
        if(!is.na(old) && !any(vapply(scenes,function(s) identical(paste0(s$destination,".",registry$format[i]),paths[i]),logical(1)))) {
          registry$title[i] <- previous$title[old]; registry$landmark[i] <- previous$landmark[old]
        }
      }
    }
    dir.create(dirname(old_path),showWarnings=FALSE)
    readr::write_csv(registry,old_path)
    cards <- vapply(which(registry$format=="pdf"),function(i) {
      row <- registry[i,]; stem <- tools::file_path_sans_ext(row$path)
      figure_stem <- tools::file_path_sans_ext(registry$path)
      sidecars <- registry$path[figure_stem==stem & registry$format!="pdf"]
      # The index lives in <arm>_figure_data/; figures are in the sibling <arm>_figures/.
      href <- function(p) if(endsWith(p,".pdf")) paste0("../",basename(root),"/",figure_href(p)) else figure_href(p)
      paste0('<article><iframe loading="lazy" src="',href(row$path),
        '" title="',figure_html_escape(row$title),'"></iframe><h3>',figure_html_escape(row$title),'</h3><p>',
        figure_html_escape(paste(row$topic,row$endpoint,row$cohort,row$landmark,sep=" · ")),'</p>',
        paste(vapply(c(row$path,sidecars),function(p) paste0('<a href="',href(p),'">',toupper(tools::file_ext(p)),'</a>'),character(1)),collapse=" · "),'</article>')
    },character(1))
    tables <- registry$path[registry$format %in% c("csv","md")]
    figure_topics <- registry$topic[registry$format=="pdf"]
    sections <- unlist(lapply(unique(figure_topics),function(topic) c(
      paste0('<h2 id="',figure_html_escape(topic),'">',figure_html_escape(tools::toTitleCase(gsub("/"," / ",gsub("_"," ",topic)))),'</h2><main>'),
      cards[figure_topics==topic],'</main>')))
    html <- c('<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">',
      paste0('<title>',arm,' figure index</title>'),
      '<style>body{font:16px system-ui;margin:2rem;background:#f7f8fa;color:#20242a}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:1rem}article{background:white;padding:1rem;border:1px solid #ddd;border-radius:8px}iframe{width:100%;height:260px;border:0}h3{font-size:1rem}p{color:#555}a{color:#165b91}</style></head><body>',
      paste0('<h1>',arm,' figures</h1><p>Open a PDF link for the full-size figure. <a href="manifest.csv">Download manifest</a>.</p>'),
      paste(vapply(unique(figure_topics),function(topic) paste0('<a href="#',topic,'">',figure_html_escape(topic),'</a>'),character(1)),collapse=" · "),sections,
      '<h2>Tables</h2><ul>',vapply(tables,function(p) paste0('<li><a href="',figure_href(p),'">',figure_html_escape(p),'</a></li>'),character(1)),
      '</ul></body></html>')
    writeLines(html,file.path(data_root,"index.html"))
  }
}

# Retire only the removed local score + clinical checklist figures and their
# aggregate figure tables. Keep verified copies in the normal export archive;
# do not touch model results or the frozen federated checklist figures.
figure_archive_retired_transfer_checklists <- function(config, prepared) {
  job <- prepared[["federated"]]
  if(is.null(job) || !is.null(job$error) || !length(job$scenes)) return(invisible(character()))
  paths <- character()
  for(arm in c("ADT","ARPI")) for(section in c("05_transfer","05_transfer_survival","06_transfer_checklists")) {
    folder <- file.path(figure_arm_root(config$fig_root,arm),section)
    if(!dir.exists(folder)) next
    paths <- c(paths,list.files(folder,full.names=TRUE,
      pattern="^transfer_clinical_checklist_(elastic_net_cox|xgboost_cox)_(platinum|nepc|avpc)__platinum[.](pdf|png|svg)$"))
    sidecars <- file.path(figure_arm_data_root(config$fig_root,arm),section)
    if(dir.exists(sidecars)) paths <- c(paths,list.files(sidecars,full.names=TRUE,
      pattern="^transfer_clinical_checklist_(cells|items|metrics)__platinum[.]csv$"))
  }
  paths <- unique(paths)
  if(!length(paths)) return(invisible(paths))
  parent <- file.path(config$cache_root,"previous_exports")
  dir.create(parent,recursive=TRUE,showWarnings=FALSE)
  archive <- tempfile("retired-transfer-checklist-",tmpdir=parent)
  for(path in paths) {
    target <- file.path(archive,substring(path,nchar(config$fig_root)+2))
    dir.create(dirname(target),recursive=TRUE,showWarnings=FALSE)
    if(!file.copy(path,target,copy.date=TRUE) || !identical(unname(tools::md5sum(path)),unname(tools::md5sum(target))))
      stop("Cannot verify archived export; original retained: ",path)
  }
  for(path in paths) if(unlink(path)!=0) stop("Cannot remove verified retired export: ",path)
  message("Archived ",length(paths)," retired transfer checklist figures/tables at ",archive)
  invisible(paths)
}

figure_archive_old_exports <- function(config, prepared) {
  # Archive only successfully regenerated run identities. Unselected cohorts and
  # unknown files are untouched; copies are verified before removing originals.
  successful <- names(Filter(function(m) length(m$scenes)>0 && is.null(m$error),prepared))
  paths <- character()
  # A cohort job owns exports whose name ends in its <endpoint>__<leaf> identity.
  cohort_job_owns <- function(path,arm) {
    name <- sub("[.][^.]+$","",basename(path))
    any(vapply(successful,function(job) {
      bits <- strsplit(job,"__",fixed=TRUE)[[1]]
      if(length(bits)!=2 || toupper(cohort_arm(bits[1]))!=arm) return(FALSE)
      identity <- paste0(bits[2],"__",cohort_leaf_slug(bits[1]))
      name==identity || endsWith(name,paste0("__",identity))
    },logical(1)))
  }
  # Section compiled/ folders (compiled figures now sit beside their panels, or
  # only in manuscript/ when they duplicate a manuscript figure).
  section_compiled <- function(arm) {
    root <- figure_arm_root(config$fig_root,arm)
    dirs <- if(dir.exists(root)) list.dirs(root,recursive=TRUE) else character()
    dirs[basename(dirs)=="compiled" & dirname(dirs)!=root & !grepl("/by_figure(/|$)",dirs)]
  }
  # Folders whose KM curves and trajectories moved into km/ and trajectories/,
  # and the retired internal Gleason sensitivity (figure and manuscript Figure 5).
  normalize <- function(x) file.path(normalizePath(dirname(x),mustWork=FALSE),basename(x))
  destinations <- as.character(unlist(lapply(prepared[successful],function(m) vapply(m$scenes,`[[`,character(1),"destination"))))
  current <- normalize(destinations)
  section_moved <- function(arm) {
    root <- figure_arm_root(config$fig_root,arm)
    dirs <- if(dir.exists(root)) list.dirs(root,recursive=TRUE) else character()
    rel <- substring(dirs,nchar(root)+2)
    list(moved=dirs[grepl("^(06_cohort_sensitivity/[^/]+/)?03_univariate/(internal(/trajectories/[^/]+)?|federated)$",rel)],
      gleason=dirs[grepl("^(06_cohort_sensitivity/[^/]+/)?04_multivariate/internal(/manuscript)?(/data|/captions)?$",rel)])
  }
  for(arm in c("ADT","ARPI")) {
    folders <- section_moved(arm)
    for(folder in folders$moved)
      for(path in list.files(folder,full.names=TRUE,pattern="\\.(png|svg|pdf)$")) {
        if(normalize(tools::file_path_sans_ext(path)) %in% current) next
        keep <- if(endsWith(folder,"/03_univariate/federated")) "federated" %in% successful else cohort_job_owns(path,arm)
        if(keep) paths <- c(paths,path)
      }
    for(folder in folders$gleason)
      for(path in list.files(folder,full.names=TRUE,pattern="^(sensitivity_gleason_|05_gleason_sensitivity|figure5[.])")) {
        keep <- if(grepl("/manuscript(/|$)",folder)) "adt__platinum" %in% successful else cohort_job_owns(path,arm)
        if(keep) paths <- c(paths,path)
      }
    for(folder in section_compiled(arm))
      for(path in list.files(folder,recursive=TRUE,full.names=TRUE,pattern="\\.(png|svg|pdf|csv|md)$")) {
        name <- tools::file_path_sans_ext(basename(path))
        keep <- if(grepl("^(cohort_forest_|event_incidence_)",name))
          "cohort_overview" %in% successful else cohort_job_owns(path,arm)
        if(keep) paths <- c(paths,path)
      }
    root <- file.path(figure_arm_root(config$fig_root,arm),"by_figure")
    candidates <- if(dir.exists(root)) list.files(root,recursive=TRUE,full.names=TRUE,pattern="\\.(png|svg|pdf|csv|md)$") else character()
    for(path in candidates) {
      rel <- substring(path,nchar(root)+2); group <- strsplit(rel,"/",fixed=TRUE)[[1]][1]
      special <- if(group=="federated") "federated" else if(group=="cohort_comparison") "cohort_overview" else NULL
      keep <- if(length(special)) special %in% successful else cohort_job_owns(path,arm)
      if(keep) paths <- c(paths,path)
    }
    # The pre-section layout (topic folders, top-level compiled/ and
    # "manuscript figures/") is retired per job once that job has re-rendered.
    for(folder in FIGURE_RETIRED_FOLDERS) {
      root <- file.path(figure_arm_root(config$fig_root,arm),folder)
      if(!dir.exists(root)) next
      for(path in list.files(root,recursive=TRUE,full.names=TRUE,pattern="\\.(png|svg|pdf|csv|md|txt)$")) {
        segments <- strsplit(substring(path,nchar(figure_arm_root(config$fig_root,arm))+2),"/",fixed=TRUE)[[1]]
        if(segments[1]=="compiled") segments <- segments[-1]
        name <- tools::file_path_sans_ext(basename(path))
        job <- if(folder=="06_cohort_sensitivity" &&
            grepl("^(06_dfci_cohort_sensitivity|figure6$|cohort_forest_|event_incidence_)",name)) {
          "cohort_overview"
        } else if(folder=="05_transfer") {
          "federated"
        } else if(folder=="manuscript figures") {
          if(grepl("^(federated|0[78]_|figure[78]$)",name)) "federated" else
            if(grepl("^(06_|figure6$)",name)) "cohort_overview" else "adt__platinum"
        } else if(segments[1]=="federated") "federated" else
          if(segments[1]=="cohort" && grepl("^(cohort_forest_|event_incidence_)",name)) "cohort_overview" else NULL
        keep <- if(length(job)) job %in% successful else cohort_job_owns(path,arm)
        if(keep) paths <- c(paths,path)
      }
    }
  }
  # PDF is the only export format: PNG/SVG copies left by earlier runs beside a
  # re-rendered figure are archived with the rest.
  for(destination in destinations) paths <- c(paths,Filter(file.exists,paste0(destination,c(".png",".svg"))))
  paths <- unique(paths)
  if (!isTRUE(config$internal)) paths <- paths[!figure_internal_path(paths)]
  archive <- tempfile("export-",tmpdir=file.path(config$cache_root,"previous_exports"))
  for(path in paths) {
    target <- file.path(archive,substring(path,nchar(config$fig_root)+2))
    dir.create(dirname(target),recursive=TRUE,showWarnings=FALSE)
    if(!file.copy(path,target,copy.date=TRUE) || !identical(unname(tools::md5sum(path)),unname(tools::md5sum(target))))
      stop("Cannot verify archived export; original retained: ",path)
  }
  for(path in paths) if(unlink(path)!=0) stop("Cannot remove verified legacy export: ",path)
  for(arm in c("ADT","ARPI")) for(folder in c(file.path(figure_arm_root(config$fig_root,arm),c("by_figure",FIGURE_RETIRED_FOLDERS)),
                                                  section_compiled(arm))) {
    if(!dir.exists(folder)) next
    dirs <- list.dirs(folder,recursive=TRUE)
    for(dir in dirs[order(nchar(dirs),decreasing=TRUE)])
      if(!length(list.files(dir,all.files=TRUE,no..=TRUE))) unlink(dir,recursive=TRUE)
  }
  if(length(paths)) message("Archived ",length(paths)," superseded exports; recoverable at ",archive)
}

# ============================================================================
# ---- federated figures -----------------------------------------------------
# ============================================================================
# Federated PSA/testosterone forests, site counts, and elastic-net/XGBoost Figure 4 reports.
# Covers all participating sites, including MSK.
# Significance uses the supplied
# p/q values, never an FDR recalculation on this selected subset.
federated_lab_label <- function(raw) {
  short <- gsub("_", " ", sub("__.*$", "", raw))
  aliases <- c("Alanine aminotransferase" = "ALT", "Aspartate aminotransferase" = "AST",
    "Bilirubin direct" = "Direct bilirubin", "Bilirubin total" = "Total bilirubin",
    "Carbon dioxide" = "CO2", "Erythrocytes" = "RBC", "Leukocytes" = "WBC",
    "Prostate specific Ag" = "PSA", "Protein" = "Total protein",
    "Prothrombin time" = "PT", "Thyrotropin" = "TSH", "Urea nitrogen" = "BUN",
    "Basophils" = "Basophils absolute", "Eosinophils" = "Eosinophils absolute",
    "Lymphocytes" = "Lymphocytes absolute", "Monocytes" = "Monocytes absolute",
    "Neutrophils" = "Neutrophils absolute")
  mapped <- unname(aliases[short])
  short[!is.na(mapped)] <- mapped[!is.na(mapped)]
  short[grepl("^Erythrocyte__DistWidth", raw)] <- "RDW"
  short[grepl("^aPTT_", raw)] <- "aPTT"
  short[short == "Lactate dehydrogenase"] <- "LDH"
  short
}

FEDERATED_SITE_LABELS <- c(dana_farber_caia_1_1 = "Dana-Farber", fred_hutch_caia_1_1 = "Fred Hutch",
                           jhu_caia_1_1 = "Johns Hopkins", msk_caia_prod_1 = "MSK")

federated_site_label <- function(site_name) {
  coalesce(unname(FEDERATED_SITE_LABELS[site_name]), site_name)
}

validate_federated_sites <- function(site_name) {
  if (any(is.na(site_name) | !nzchar(trimws(site_name)))) stop("Missing federated site name")
  unknown <- setdiff(unique(site_name), names(FEDERATED_SITE_LABELS))
  if (length(unknown)) warning("Unlabeled federated site(s), shown by raw name: ",
    paste(unknown, collapse = ", "))
}

load_federated_forest <- function(path, within_site = FALSE) {
  d <- readr::read_csv(path, show_col_types = FALSE)
  needed <- c("landmark_days", "endpoint", "feature", "ci_lower", "ci_upper", "p_value", "q_value")
  if (within_site) needed <- c(needed, "site_name")
  missing <- setdiff(needed, names(d))
  if (length(missing)) stop("Federated forest input is missing: ", paste(missing, collapse = ", "))
  if (!"hazard_ratio_per_sd" %in% names(d)) {
    if (!"coef_feature" %in% names(d)) stop("Federated forest needs hazard_ratio_per_sd or coef_feature")
    d$hazard_ratio_per_sd <- suppressWarnings(exp(as.numeric(d$coef_feature)))
  }
  for (column in c("hazard_ratio_per_sd", "ci_lower", "ci_upper", "p_value", "q_value", "landmark_days"))
    d[[column]] <- suppressWarnings(as.numeric(d[[column]]))
  if (!"lab_name" %in% names(d)) d$lab_name <- sub("__[^_]+$", "", d$feature)
  if (!"feature_stat" %in% names(d)) d$feature_stat <- sub("^.*__", "", d$feature)
  d$raw_lab_name <- d$lab_name
  d$lab_name <- federated_lab_label(d$lab_name)
  if ("analysis_label" %in% names(d)) d <- filter(d, tolower(analysis_label) == "adt")
  d <- d %>% mutate(feature_stat = tolower(trimws(feature_stat))) %>%
    filter(tolower(endpoint) == "platinum", landmark_days %in% c(0, 180),
           lab_name %in% c("PSA", "Testosterone"), feature_stat %in% c("mean", "min", "max", "last"))
  keys <- c(if (within_site) "site_name", "landmark_days", "lab_name", "feature_stat")
  if (anyDuplicated(d[keys])) stop("Duplicate site/analyte/statistic/landmark rows in federated forest input")
  if (within_site) {
    validate_federated_sites(d$site_name)
    d$site <- federated_site_label(d$site_name)
  }
  d %>% mutate(
    nominal_significant = if_else(is.finite(p_value) & p_value >= 0 & p_value <= 1, p_value < .05, NA),
    fdr_significant = if_else(is.finite(q_value) & q_value >= 0 & q_value <= 1, q_value < .05, NA),
    significance = case_when(
      fdr_significant ~ "FDR q < 0.05",
      nominal_significant & !is.na(fdr_significant) ~ "Nominal p < 0.05 only",
      !is.na(nominal_significant) & !is.na(fdr_significant) ~ "Not significant",
      TRUE ~ "Significance unavailable"),
    valid_estimate = is.finite(hazard_ratio_per_sd) & hazard_ratio_per_sd > 0,
    valid_ci = is.finite(ci_lower) & ci_lower > 0 & is.finite(ci_upper) &
      ci_upper >= ci_lower & ci_lower <= hazard_ratio_per_sd & ci_upper >= hazard_ratio_per_sd)
}

# The within-site bundle directory was renamed between exports
# (nvflare_within_site_cox_univariate -> nvflare_within_site_univariate_cox ->
# within_site_cox_univariate in rhino_data_v2/v3). Accept any, preferring whichever
# actually exists.
FEDERATED_WITHIN_SITE_DIRS <- c("within_site_cox_univariate",
                                "nvflare_within_site_univariate_cox",
                                "nvflare_within_site_cox_univariate")

federated_within_site_file <- function(federated_path, filename) {
  candidates <- file.path(dirname(federated_path), FEDERATED_WITHIN_SITE_DIRS, filename)
  existing <- candidates[file.exists(candidates)]
  if (length(existing)) existing[1] else candidates[1]
}

load_federated_sites <- function(federated_path) {
  path <- federated_within_site_file(federated_path, "cox_within_site_all_sites_cohort.csv")
  if (!file.exists(path)) {
    warning("Federated site counts unavailable; missing: ", path)
    return(NULL)
  }
  d <- readr::read_csv(path, show_col_types = FALSE)
  needed <- c("site_name", "analysis_label", "landmark_days", "n_patients", "n_events")
  if (length(setdiff(needed, names(d)))) stop("Federated site counts missing required columns: ",
    paste(setdiff(needed, names(d)), collapse = ", "))
  # This bundle's ADT cohort counts describe the platinum endpoint. If an
  # endpoint column is supplied by a newer writer, select it explicitly.
  if ("endpoint" %in% names(d)) d <- filter(d, tolower(endpoint) == "platinum")
  d <- filter(d, tolower(analysis_label) == "adt", landmark_days %in% c(0, 180))
  if (!nrow(d)) stop("No ADT platinum site counts at landmarks 0/180")
  validate_federated_sites(d$site_name)
  if (anyDuplicated(d[c("site_name", "landmark_days")])) stop("Duplicate federated site/landmark counts")
  for (column in c("n_patients", "n_events")) {
    d[[column]] <- suppressWarnings(as.numeric(d[[column]]))
    if (any(!is.finite(d[[column]]) | d[[column]] < 0 | d[[column]] != floor(d[[column]])))
      stop("Invalid federated site counts: ", column)
  }
  if (any(d$n_events > d$n_patients)) stop("Federated events exceed patients")
  d %>% mutate(endpoint = "platinum", site = federated_site_label(site_name),
    event_incidence_pct = if_else(n_patients > 0, 100 * n_events / n_patients, NA_real_)) %>%
    arrange(landmark_days, site)
}

prepare_federated_site_incidence <- function(d) {
  # Preserve a blank row for sites with no day-0 result, never borrow day 180.
  d <- distinct(d, site_name, site) %>% left_join(
    filter(d, landmark_days == 0) %>% select(-site), by = "site_name") %>%
    mutate(landmark_days = 0, endpoint = "platinum") %>% arrange(site)
  z <- 1.96
  d %>% mutate(available = !is.na(n_patients) & n_patients > 0,
    p = if_else(available, n_events / n_patients, NA_real_),
    denominator = 1 + z^2 / n_patients,
    centre = (p + z^2 / (2*n_patients)) / denominator,
    half = z * sqrt(p*(1-p)/n_patients + z^2/(4*n_patients^2)) / denominator,
    event_incidence_pct = 100*p, ci_lower_pct = 100*pmax(0, centre-half),
    ci_upper_pct = 100*pmin(1, centre+half), thin = available & n_events < 25) %>%
    select(-p, -denominator, -centre, -half)
}

save_federated_panel <- function(plot, path, width, height, dpi, overwrite) {
  capture <- getOption("compass.figure_capture")
  if (is.function(capture)) {
    capture(plot, sub("\\.pdf$", "", path), width, height, sub("__.*$","",basename(path)))
    return(invisible(TRUE))
  }
  if (is.null(plot)) return(FALSE)
  figure_require_font()
  plot <- figure_style_plot(plot)
  complete <- exists("figure_file_complete", mode = "function") && figure_file_complete(path)
  if (!overwrite && complete) { message("Skipped ", path); return(TRUE) }
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  temp <- tempfile(".federated-", tmpdir = dirname(path), fileext = ".pdf")
  on.exit(unlink(temp), add = TRUE)
  ggplot2::ggsave(temp, plot, width = width, height = height, bg = "white",
                  device = figure_pdf_device, limitsize = FALSE)
  if (!file.rename(temp, path)) stop("Could not publish federated supplement panel: ", path)
  message("Wrote ", path)
  TRUE
}

# Federated multivariable models (elastic-net Cox and XGBoost) share one export
# schema: held-out test metrics per landmark/config plus per-feature values.
FEDERATED_MULTIVARIABLE <- list(
  elastic_net=list(label="Elastic-net Cox",directory="federated_cox_multivariate",
    files=c(metrics="cox_federated_elasticnet_metrics_adt.csv",
      features="cox_federated_elasticnet_coefficients_adt.csv"),
    model="elastic_net_cox",value="coefficient",kind="cox",
    stems=c(metrics="elasticnet_performance",features="elasticnet_coefficients"),
    series=c(both="Elastic-Net Cox",baseline="Cox baseline (age)")),
  xgboost=list(label="XGBoost",directory="federated_xgboost",
    files=c(metrics="xgboost_federated_metrics_adt.csv",
      features="xgboost_federated_importance_adt.csv"),
    model="xgboost_cox",value="gain",kind="xgb",
    stems=c(metrics="xgboost_performance",features="xgboost_importance"),
    # v1_fallback=TRUE reads the first delivery (rhino_results) when the current one has no
    # XGBoost; off because rhino_data_v3 ships it. Mirrors FEDERATED_V1_FALLBACK_FILES (Python).
    series=c(both="XGBoost Survival",baseline="XGBoost baseline (age)"),v1_fallback=FALSE))
# Local Figure 4 series colors; age baselines are the lighter twins.
FEDERATED_MODEL_COLORS <- c("Elastic-Net Cox"="#4C72B0","Cox baseline (age)"="#9DB3D6",
  "XGBoost Survival"="#B58900","XGBoost baseline (age)"="#E0CC8A",
  "Dynamic DeepHit"="#2A9D8F")
FEDERATED_FEATURE_STATS <- c("mean","min","max","last","delta","n_observations")

# The same bundles refit without Dana-Farber sit in "<directory>_no_DFCI";
# rhino_data_v2/v3 mark both variants (marker: "w_DFCI" or "no_DFCI").
FEDERATED_MULTIVARIABLE_VARIANTS <- list(
  pooled=list(suffix="",marker="w_DFCI",stem="",label="",
    note="Trained on pooled Dana-Farber, Fred Hutch, Johns Hopkins and MSK data."),
  no_dfci=list(suffix="_no_DFCI",marker="no_DFCI",stem="_no_dfci",label=" (trained without Dana-Farber)",
    note="Refit without Dana-Farber; trained and tested on Fred Hutch, Johns Hopkins and MSK data."))
# Darker twins of the pooled full-model colors, used where both variants share a panel.
FEDERATED_NO_DFCI_MODEL_COLORS <- c("Elastic-Net Cox, no DFCI"="#1F3D73",
  "XGBoost Survival, no DFCI"="#6E5200",
  "Dynamic DeepHit, no DFCI"="#17675D")

# Federated exports beside the univariate CSV, for one variant: a directory per
# variant (federated_elastic_net_cox_w_DFCI/), a Rhino package per landmark
# (<model>/lm_<days>/w_DFCI/; rhino_data_v2), or a family folder per variant
# (w_DFCI/<model>/, e.g. w_DFCI/deephit_lm0/; rhino_data_v3), each with an
# optional adt/ subfolder. A family's
# per-landmark files load together; the duplicate-key checks catch overlaps.
# Mirrors federated_v2_export_files() in prepare_figure_data.py.
# Elastic-net Cox and XGBoost come in two copies with the same file names: the regular
# <marker>/<model>/ (adjustment terms kept at inference) and the rhino_data_v3 refit
# <marker>/<model>_wo_adjustment_terms/ (adjust_only_mode="drop"). Since 2026-12-16 the refit
# is the primary model everywhere (FEDERATED_PRIMARY_ADJUSTMENT, mirrors adjustment_terms.PRIMARY);
# the other copy is excluded here except for adjustment="with", which Supplementary Figure S5 (the models
# with adjustment terms, 2026-12-16; formerly S10) reads. A regular file whose primary refit is missing is an
# error, never a silent fallback.
# Dynamic DeepHit and the predictive checklists have no refit and are read as delivered.
FEDERATED_WO_ADJUSTMENT_SUFFIX <- "_wo_adjustment_terms"
FEDERATED_PRIMARY_ADJUSTMENT <- "without"
FEDERATED_ADJUSTMENT_FAMILY_DIRS <- c("elastic_net","xgboost")
federated_regular_family_path <- function(relative)
  grepl(paste0("(^|/)(w_DFCI|no_DFCI)/(",paste(FEDERATED_ADJUSTMENT_FAMILY_DIRS,collapse="|"),")/"),relative)
federated_v2_export_files <- function(federated_path, file, variant="pooled", adjustment=FEDERATED_PRIMARY_ADJUSTMENT) {
  adjustment <- match.arg(adjustment,c("without","with"))
  marker <- FEDERATED_MULTIVARIABLE_VARIANTS[[variant]]$marker
  root <- dirname(federated_path)
  paths <- sort(unique(Sys.glob(c(file.path(root,paste0("*_",marker),c(file,file.path("adt",file))),
    file.path(root,"*","lm_*",marker,c(file,file.path("adt",file))),
    file.path(root,marker,"*",c(file,file.path("adt",file)))))))
  relative <- substring(paths,nchar(root)+2L)
  wo <- grepl(paste0(FEDERATED_WO_ADJUSTMENT_SUFFIX,"/"),relative,fixed=TRUE)
  if(identical(adjustment,"with")) return(paths[!wo])
  regular <- federated_regular_family_path(relative)
  twins <- file.path(root,sub(paste0("(^|/)(w_DFCI|no_DFCI)/(",paste(FEDERATED_ADJUSTMENT_FAMILY_DIRS,collapse="|"),")/"),
    paste0("\\1\\2/\\3",FEDERATED_WO_ADJUSTMENT_SUFFIX,"/"),relative[regular]))
  if(any(!file.exists(twins)))
    stop("Primary models are the refits without adjustment terms; missing: ",
      paste(twins[!file.exists(twins)],collapse=", "),call.=FALSE)
  paths[!regular]
}

# Per-landmark files are read as text and typed together, so a column that is
# empty in one landmark's file still binds with the others.
read_federated_csvs <- function(paths) {
  if(length(paths)==1L) return(readr::read_csv(paths,show_col_types=FALSE))
  d <- dplyr::bind_rows(lapply(paths,readr::read_csv,col_types=readr::cols(.default="c")))
  readr::type_convert(d,col_types=readr::cols())
}

FEDERATED_DEEPHIT_METRIC_DIRS <- c("fast_federated_deephit", "federated_deephit")
FEDERATED_DEEPHIT_METRIC_FILE <- "deephit_federated_metrics_adt.csv"
# Candidate exports in order: each legacy file alone, then the v2 files together.
federated_deephit_metric_sources <- function(federated_path, variant="pooled") {
  legacy <- unlist(lapply(paste0(FEDERATED_DEEPHIT_METRIC_DIRS,FEDERATED_MULTIVARIABLE_VARIANTS[[variant]]$suffix),
    function(directory) file.path(dirname(federated_path),directory,
      c(FEDERATED_DEEPHIT_METRIC_FILE,file.path("adt",FEDERATED_DEEPHIT_METRIC_FILE)))),use.names=FALSE)
  v2 <- setdiff(federated_v2_export_files(federated_path,FEDERATED_DEEPHIT_METRIC_FILE,variant),legacy)
  c(as.list(legacy),if(length(v2)) list(v2))
}
federated_deephit_metric_paths <- function(federated_path, variant="pooled")
  unlist(federated_deephit_metric_sources(federated_path,variant),use.names=FALSE)

# Federated held-out mean AUC(t) 95% CIs (rhino_data_v3: test_mean_auc_t_ci_lower/_ci_upper).
# Missing columns become NA, so the figure marks those rows "CI unavailable".
FEDERATED_AUC_CI_COLUMNS <- c("test_mean_auc_t_ci_lower","test_mean_auc_t_ci_upper")
federated_check_auc_ci <- function(d,what) {
  for(column in setdiff(FEDERATED_AUC_CI_COLUMNS,names(d))) d[[column]] <- NA_real_
  lo <- d$test_mean_auc_t_ci_lower; hi <- d$test_mean_auc_t_ci_upper
  if((!is.numeric(lo) && !all(is.na(lo))) || (!is.numeric(hi) && !all(is.na(hi))))
    stop("Non-numeric mean AUC(t) CI in ",what)
  lo <- suppressWarnings(as.numeric(lo)); hi <- suppressWarnings(as.numeric(hi))
  if(any(xor(is.na(lo),is.na(hi))) || any(!is.na(lo) & (lo<0 | hi>1 | lo>hi)) ||
     any(!is.na(lo) & !is.na(d$test_mean_auc_t) & (d$test_mean_auc_t<lo-1e-9 | d$test_mean_auc_t>hi+1e-9)))
    stop("Invalid mean AUC(t) CI in ",what," (need 0 <= lower <= estimate <= upper <= 1)")
  d$test_mean_auc_t_ci_lower <- lo; d$test_mean_auc_t_ci_upper <- hi
  d
}

load_federated_dynamic_deephit <- function(federated_path,variant="pooled") {
  found <- FALSE
  for(paths in federated_deephit_metric_sources(federated_path,variant)) {
    if(!all(file.exists(paths))) next
    d <- read_federated_csvs(paths)
    path <- paste(paths,collapse="; ")
    # The older DeepHit exporter contains only the landmark arm.
    if(!"training_arm" %in% names(d)) next
    needed <- c("analysis_label","endpoint","landmark_days","config","training_arm",
      "test_mean_auc_t","n_test","n_events_test")
    if(length(missing <- setdiff(needed,names(d))))
      stop("Federated DeepHit metrics are missing: ",paste(missing,collapse=", ")," in ",path)
    d <- dplyr::filter(d,tolower(analysis_label)=="adt",tolower(endpoint)=="platinum",
      training_arm=="dynamic",config=="both",landmark_days %in% c(0,180))
    if(nrow(d)) { found <- TRUE; break }
  }
  if(!found) return(NULL)
  if(anyDuplicated(d$landmark_days)) stop("Duplicate dynamic DeepHit landmark rows in ",path)
  if(!is.numeric(d$test_mean_auc_t) && !all(is.na(d$test_mean_auc_t)))
    stop("Non-numeric dynamic DeepHit AUC in ",path)
  if(any(!is.na(d$test_mean_auc_t) & (!is.finite(d$test_mean_auc_t) |
      d$test_mean_auc_t<0 | d$test_mean_auc_t>1)) ||
      any(!is.finite(d$n_test) | !is.finite(d$n_events_test) |
        d$n_test<0 | d$n_events_test<0 | d$n_events_test>d$n_test))
    stop("Invalid dynamic DeepHit held-out metrics in ",path)
  if(!any(is.finite(d$test_mean_auc_t))) return(NULL)
  if(!"test_c_index" %in% names(d)) d$test_c_index <- NA_real_
  d <- federated_check_auc_ci(d,paste("federated dynamic DeepHit metrics",path))
  d <- d %>% tidyr::complete(landmark_days=c(0,180)) %>%
    dplyr::mutate(name=if(variant=="pooled") "Dynamic DeepHit" else "Dynamic DeepHit, no DFCI",
      landmark=landmark_days,auc=test_mean_auc_t,cindex=test_c_index,
      family="dynamic_deephit",input_audit_note=NA_character_,source_path=path)
  d
}

# First delivery's multivariable exports, as in 04 (COMPASS_RHINO_V1_ROOT,
# default rhino_results/ beside the current delivery). Mirrors
# federated_v1_multivariable_dir() in prepare_figure_data.py.
federated_v1_multivariable_dir <- function(federated_path)
  file.path(Sys.getenv("COMPASS_RHINO_V1_ROOT",
    file.path(dirname(dirname(federated_path)),"rhino_results")),"federated_model_results")

# The legacy "<directory><suffix>/<file>" when present, else the v2/v3
# files (federated_v2_export_files), else, for a v1_fallback family (XGBoost),
# the first delivery's copy, else the legacy path, reported as missing.
federated_multivariable_files <- function(federated_path, family, variant="pooled", adjustment=FEDERATED_PRIMARY_ADJUSTMENT) {
  spec <- FEDERATED_MULTIVARIABLE[[family]]
  directory <- paste0(spec$directory,FEDERATED_MULTIVARIABLE_VARIANTS[[variant]]$suffix)
  legacy <- file.path(dirname(federated_path),directory,spec$files)
  v1 <- file.path(federated_v1_multivariable_dir(federated_path),directory,spec$files)
  setNames(lapply(seq_along(legacy),function(i) {
    v2 <- federated_v2_export_files(federated_path,spec$files[[i]],variant,adjustment)
    # Legacy layouts carry a single copy; the models with adjustment terms exist only as rhino_data_v3 regular folders.
    if(identical(adjustment,"with") && !identical(adjustment,FEDERATED_PRIMARY_ADJUSTMENT))
      return(if(length(v2)) v2 else legacy[[i]])
    if(file.exists(legacy[[i]])) legacy[[i]] else if(length(v2)) v2 else
      if(isTRUE(spec$v1_fallback) && file.exists(v1[[i]])) v1[[i]] else legacy[[i]]
  }),names(spec$files))
}
federated_multivariable_v1_note <- function(federated_path, paths) {
  v1 <- unlist(paths,use.names=FALSE)
  v1 <- startsWith(v1,paste0(federated_v1_multivariable_dir(federated_path),"/"))
  if(any(v1)) "Not in the current federated delivery; read from the first delivery (rhino_results)." else ""
}

# OMOP names contain internal double underscores, and missingness indicators
# follow the statistic ("__delta__missing" -> "delta missing"). Unknown
# suffixes fall back to the last "__" component.
federated_feature_stat <- function(feature) {
  pattern <- paste0("^.*__(",paste(FEDERATED_FEATURE_STATS,collapse="|"),")(__missing)?$")
  stat <- sub("__missing$"," missing",sub(pattern,"\\1\\2",feature))
  if_else(grepl(pattern,feature),stat,
    if_else(grepl("__",feature,fixed=TRUE),sub("^.*__","",feature),""))
}

load_federated_multivariable <- function(path, family=names(FEDERATED_MULTIVARIABLE),
                                         kind=c("metrics","features")) {
  family <- match.arg(family); kind <- match.arg(kind)
  spec <- FEDERATED_MULTIVARIABLE[[family]]
  what <- paste("Federated",spec$label,if(kind=="metrics") "metrics" else
    if(spec$kind=="cox") "coefficients" else "importance")
  if (!all(file.exists(path))) {
    warning(what," unavailable; missing: ",paste(path[!file.exists(path)],collapse=", "))
    return(NULL)
  }
  d <- read_federated_csvs(path)
  needed <- c("analysis_label","endpoint","landmark_days",if(kind=="metrics")
    c("model","cohort","config","test_mean_auc_t","n_test","n_events_test") else c("feature",spec$value))
  missing <- setdiff(needed,names(d))
  if(length(missing)) stop(what," input is missing: ",paste(missing,collapse=", "))
  # The C-index is kept in the sidecar when present but is no longer plotted.
  if(kind=="metrics" && !"test_c_index" %in% names(d)) d$test_c_index <- NA_real_
  d <- filter(d,tolower(analysis_label)=="adt",tolower(endpoint)=="platinum",landmark_days %in% c(0,180))
  if(kind=="metrics") {
    d <- filter(d,tolower(model)==spec$model,tolower(cohort)=="all",config %in% c("both","baseline"))
    keys <- c("landmark_days","config")
    for(column in c("test_c_index","test_mean_auc_t")) {
      if(!is.numeric(d[[column]]) && !all(is.na(d[[column]]))) stop("Non-numeric ",spec$label," metric: ",column)
      if(any(!is.na(d[[column]]) & (!is.finite(d[[column]]) | d[[column]]<0 | d[[column]]>1)))
        stop("Invalid ",spec$label," metric: ",column)
    }
    d <- federated_check_auc_ci(d,what)
    if(any(!is.na(d$n_test) & (!is.finite(d$n_test) | d$n_test<0)) ||
       any(!is.na(d$n_events_test) & (!is.finite(d$n_events_test) | d$n_events_test<0 | d$n_events_test>d$n_test),na.rm=TRUE))
      stop("Invalid ",spec$label," test counts")
  } else {
    keys <- c("landmark_days","feature")
    if(any(is.na(d$feature) | !nzchar(trimws(d$feature)))) stop("Missing ",spec$label," feature name")
    value <- d[[spec$value]]
    if(!is.numeric(value) || any(!is.finite(value)) || (spec$kind=="xgb" && any(value<0)))
      stop("Invalid ",spec$label," ",spec$value)
    # Keep original names and values in the CSV; labels are display-only.
    d <- mutate(d,lab_name=federated_lab_label(feature),feature_stat=federated_feature_stat(feature),
      identifier_feature=tolower(feature) %in% c("person_id","patient_id","dfci_mrn","mrn"))
    if(spec$kind=="cox") d$coef <- d$coefficient
  }
  if(anyDuplicated(d[keys])) stop("Duplicate landmark/",if(kind=="metrics") "config" else "feature",
    " rows in ",what," input")
  if(!nrow(d)) warning("No ADT/platinum rows in ",what," input: ",paste(path,collapse=", "))
  d
}

prepare_federated_performance <- function(metrics, family) {
  series <- FEDERATED_MULTIVARIABLE[[family]]$series
  metrics %>% complete(landmark_days=c(0,180),config=c("both","baseline")) %>%
    mutate(family=.env$family,name=factor(unname(series[config]),levels=unname(series)),
      landmark=landmark_days,auc=test_mean_auc_t,cindex=test_c_index)
}

federated_input_audit_note <- function(features, family) {
  spec <- FEDERATED_MULTIVARIABLE[[family]]
  noun <- if(spec$kind=="cox") "coefficients" else "importance"
  if(is.null(features)) return(paste0("Feature-input audit unavailable: ",spec$label," ",noun," file missing."))
  ids <- features[features$identifier_feature & features[[spec$value]]!=0,,drop=FALSE]
  if(!nrow(ids)) return("")
  paste0("CAUTION: identifier feature(s) ",paste(unique(ids$feature),collapse=", "),
    " have nonzero ",spec$label," ",if(spec$kind=="cox") "coefficients" else "gain",
    " at landmark(s) ",paste(sort(unique(ids$landmark_days)),collapse=", "),
    " days; audit model inputs before interpreting performance or ",noun,".")
}

# adjustment="with" (Supplementary Figure S5) reads the regular models that keep their adjustment terms at
# inference and writes only their tables, under "<stem>_with_adjustment"; no standalone PDFs.
FEDERATED_WITH_ADJUSTMENT_STEM <- "_with_adjustment"
render_federated_multivariable <- function(root,federated_path,family,dpi,overwrite,variant="pooled",
                                           adjustment=FEDERATED_PRIMARY_ADJUSTMENT) {
  spec <- FEDERATED_MULTIVARIABLE[[family]]
  version <- FEDERATED_MULTIVARIABLE_VARIANTS[[variant]]
  comparator <- !identical(adjustment,FEDERATED_PRIMARY_ADJUSTMENT)
  spec$stems <- setNames(paste0(spec$stems,version$stem,if(comparator) FEDERATED_WITH_ADJUSTMENT_STEM else ""),
    names(spec$stems))
  if(comparator) {
    version$label <- paste0(version$label," (with adjustment terms)")
    version$note <- paste(version$note,"Regular model: observation counts and missing-value indicators kept at inference.")
    save_federated_panel <- function(...) invisible(FALSE)
  }
  paths <- federated_multivariable_files(federated_path,family,variant,adjustment)
  metrics <- load_federated_multivariable(paths[["metrics"]],family,"metrics")
  features <- load_federated_multivariable(paths[["features"]],family,"features")
  audit <- federated_input_audit_note(features,family)
  if(startsWith(audit,"CAUTION")) warning(audit)
  if(nzchar(delivery <- federated_multivariable_v1_note(federated_path,paths))) {
    message("Federated ",spec$label,version$label,": ",delivery)
    version$note <- paste(version$note,delivery)
  }
  capture <- getOption("compass.figure_table_capture")
  write_table <- function(data,stem) {
    path <- figure_sidecar_path(federated_output_path(root,stem,".csv"))
    dir.create(dirname(path),recursive=TRUE,showWarnings=FALSE)
    readr::write_csv(data,path)
    if(is.function(capture)) capture(path)
  }
  context <- paste0("ADT · platinum endpoint · federated ",
    if(variant=="pooled") "(all sites)" else "(without Dana-Farber)")
  if(!is.null(metrics) && nrow(metrics)) {
    d <- prepare_federated_performance(metrics,family)
    colors <- FEDERATED_MODEL_COLORS[unname(spec$series)]
    count_note <- d %>% arrange(landmark_days,config) %>%
      transmute(note=sprintf("%dd %s: n=%s, events=%s",landmark_days,
        if_else(config=="both","labs","baseline"),scales::comma(n_test),scales::comma(n_events_test))) %>%
      pull(note) %>% paste(collapse="; ")
    caption <- paste(version$note,"Held-out test metrics (not training or tuning CV). Gaps indicate unavailable metrics.",
      paste0("Test counts — ",count_note,"."),audit,sep="\n")
    items <- list(list(plot=plot_model_discrimination(d,"auc","Test Mean AUC(t)",colors,show_legend=TRUE)+
      labs(caption=caption),stem="figure4a_discrimination_auc_platinum",destination=file.path(root,"platinum")))
    figure <- figure_compilation_spec(items[[1]]$stem)
    figure$title <- paste0("Federated ",spec$label,version$label,": labs vs. age baseline"); figure$context <- context
    p <- figure_combine(items,figure,tempdir())
    write_table(mutate(d,input_audit_note=audit),spec$stems[["metrics"]])
    save_federated_panel(p,federated_output_path(root,spec$stems[["metrics"]],".pdf"),
      figure$width,figure$height,dpi,overwrite)
  }
  if(!is.null(features) && nrow(features)) {
    caption <- if(spec$kind=="cox") paste(
      "Top 15 nonzero coefficients by absolute value per landmark; age and body height excluded from display, as in local plots.",
      "Coefficients are signed log hazard-ratio coefficients, conditional on the other selected features. All source features remain in the CSV.",
      version$note,audit,sep="\n") else paste(
      "Top 15 positive-gain features per landmark; age and body height excluded from display, as in local plots.",
      "Gains are supplied model split gains, not signed effects or SHAP values. All source features remain in the CSV.",
      version$note,audit,sep="\n")
    items <- lapply(c(0,180),function(lm) {
      d <- features[features$landmark_days==lm & tolower(features$feature)!="age" &
        features[[spec$value]]!=0,,drop=FALSE]
      stem <- paste0("figure4b_importance_platinum_",spec$kind,"_landmark",lm)
      p <- plot_model_importance(d,spec$kind,paste("Landmark",lm,"days"))+labs(caption=caption)
      if(!any(features$landmark_days==lm))
        p <- p+labs(subtitle=paste(if(spec$kind=="cox") "Coefficients" else "Importance","unavailable"))
      list(plot=p,stem=stem,destination=file.path(root,"platinum"))
    })
    shown <- bind_rows(tibble(landmark_days=numeric(),feature=character()),
      Filter(is.data.frame,lapply(items,function(item) item$plot$data)))
    exported <- features %>% mutate(displayed=paste(landmark_days,feature) %in% paste(shown$landmark_days,shown$feature),
      input_audit_note=audit)
    figure <- figure_compilation_spec(items[[1]]$stem)
    figure$title <- paste0(if(spec$kind=="cox") "Federated elastic-net Cox coefficients" else
      "Federated XGBoost feature importance",version$label)
    figure$context <- context
    p <- figure_combine(items,figure,tempdir())
    write_table(exported,spec$stems[["features"]])
    save_federated_panel(p,federated_output_path(root,spec$stems[["features"]],".pdf"),
      figure$width,figure$height,dpi,overwrite)
  }
  invisible(NULL)
}

render_federated_deephit_performance <- function(root,federated_path,dpi,overwrite,variant="pooled") {
  d <- load_federated_dynamic_deephit(federated_path,variant)
  if(is.null(d)) return(invisible(NULL))
  stem <- paste0("deephit_performance",FEDERATED_MULTIVARIABLE_VARIANTS[[variant]]$stem)
  path <- figure_sidecar_path(federated_output_path(root,stem,".csv"))
  dir.create(dirname(path),recursive=TRUE,showWarnings=FALSE)
  readr::write_csv(d,path)
  capture <- getOption("compass.figure_table_capture")
  if(is.function(capture)) capture(path)
  colors <- c(FEDERATED_MODEL_COLORS,FEDERATED_NO_DFCI_MODEL_COLORS)[unique(d$name)]
  p <- plot_model_discrimination(d,"auc","Test Mean AUC(t)",colors,show_legend=TRUE) +
    ggplot2::labs(title=paste0("Federated dynamic DeepHit",
      FEDERATED_MULTIVARIABLE_VARIANTS[[variant]]$label),
      caption="Held-out test metrics from the dynamic arm; missing landmarks are shown as gaps.")
  save_federated_panel(p,federated_output_path(root,stem,".pdf"),7.5,5.5,dpi,overwrite)
  invisible(d)
}

# Federated predictive checklists (the adjust-only refit in feature_set_models/<variant>/predictive_checklists/
# or, in rhino_data_v3, <variant>/predictive_checklists/; the regular federated_predictive_checklists/lm_<days>/<variant>/):
# a unit-weight M-of-N checklist per landmark x horizon ("both") and a one-item
# age checklist ("baseline"), with metrics on the sites' pooled held-out test patients.
FEDERATED_CHECKLIST_FILES <- c(items="predictive_checklist_checklists_adt.csv",
  metrics="predictive_checklist_metrics_adt.csv")
FEDERATED_CHECKLIST_HORIZONS <- c(`1-year`=365,`5-year`=1825)
FEDERATED_CHECKLIST_MODELS <- c(checklist="Checklist",age_checklist="Age-only checklist")
FEDERATED_CHECKLIST_COLORS <- c(Checklist="#6A3D9A",`Age-only checklist`="#9F86C0")

# The default checklist is the adjust-only feature-set refit; the regular
# per-landmark packages are read only where the two are compared (Figure S1).
federated_checklist_files <- function(federated_path,variant="pooled")
  federated_feature_set_checklist_files(federated_path,variant)

# rhino_data_v3's <variant>/predictive_checklists/ holds the adjust-only refit
# (federated_feature_set_file), never the regular checklist, so it is excluded here.
federated_regular_checklist_files <- function(federated_path,variant="pooled") {
  v3 <- file.path(dirname(federated_path),FEDERATED_MULTIVARIABLE_VARIANTS[[variant]]$marker,
    FEDERATED_FEATURE_SET_PARTS[["checklist"]])
  lapply(FEDERATED_CHECKLIST_FILES,function(file) {
    paths <- federated_v2_export_files(federated_path,file,variant)
    paths[!startsWith(paths,paste0(v3,"/"))]
  })
}

# Canonical units used by data_preprocessing_common/dfci_labs.py. Federated
# exports can supply a unit column to override these local canonical units.
FEDERATED_CHECKLIST_UNITS <- c(
  WBC="10³/µL", Hemoglobin="g/dL", CEA="ng/mL", `Lymphocytes absolute`="10³/µL",
  Glucose="mg/dL", Calcium="mg/dL", ALT="IU/L", `Creatine kinase`="IU/L",
  `Free T4`="ng/dL", Testosterone="ng/dL", TSH="mIU/L", AFP="ng/mL",
  MCHC="g/dL", MCH="pg", `Basophils absolute`="10³/µL", aPTT="s", PSA="ng/mL",
  `Neutrophils absolute`="10³/µL", BUN="mg/dL", ESR="mm/h", AST="IU/L",
  Chloride="mEq/L", CO2="mEq/L", Fibrinogen="mg/dL", LDH="IU/L", Creatinine="mg/dL",
  Sodium="mEq/L", RDW="%", RBC="10⁶/µL", CRP="mg/dL", `Total protein`="g/dL",
  `CA19-9`="U/mL", Potassium="mEq/L", Hematocrit="%", MCV="fL",
  `Total bilirubin`="mg/dL", `Respiratory rate`="breaths/min", Albumin="g/dL",
  Platelets="10³/µL", `Heart rate`="beats/min", `Direct bilirubin`="mg/dL",
  Globulin="g/dL", `Eosinophils absolute`="10³/µL", `Monocytes absolute`="10³/µL",
  PT="s", `Alkaline phosphatase`="IU/L", CA125="U/mL",
  `Systolic blood pressure`="mmHg", `Diastolic blood pressure`="mmHg",
  `Body temperature`="°C", `Body weight`="kg", `Body height`="cm")

# Thresholds are shown to three significant digits (exact values stay in CSV).
federated_checklist_item_label <- function(feature,op,threshold,unit=NULL) {
  lab <- federated_lab_label(feature)
  stat <- federated_feature_stat(feature)
  name <- manuscript_federated_feature_label(if_else(feature=="age_at_anchor","Age",
    format_label(lab,stat)))
  canonical <- unname(FEDERATED_CHECKLIST_UNITS[lab])
  canonical[feature=="age_at_anchor"] <- "years"
  canonical[!feature %in% "age_at_anchor" & !stat %in% c("mean","min","max","last","delta")] <- NA_character_
  if (is.null(unit)) unit <- rep(NA_character_,length(feature))
  unit <- as.character(unit)
  unit[is.na(unit) | !nzchar(trimws(unit))] <- canonical[is.na(unit) | !nzchar(trimws(unit))]
  suffix <- ifelse(!is.na(unit) & nzchar(trimws(unit)),paste0(" ",unit),"")
  if_else(op=="is_missing",paste(name,"is missing"),
    paste0(name," ",op," ",trimws(formatC(signif(threshold,3),format="fg",digits=3)),suffix))
}

federated_checklist_units <- function(items) {
  for (column in c("unit", "units", "canonical_unit"))
    if (column %in% names(items)) return(items[[column]])
  NULL
}

load_federated_checklists <- function(federated_path,variant="pooled",
                                      paths=federated_checklist_files(federated_path,variant)) {
  if(!all(lengths(paths))) {
    warning("Federated predictive checklists unavailable; no ",
      paste(FEDERATED_CHECKLIST_FILES[!lengths(paths)],collapse=", ")," under ",dirname(federated_path))
    return(NULL)
  }
  items <- read_federated_csvs(paths$items)
  metrics <- read_federated_csvs(paths$metrics)
  needed <- list(items=c("landmark_days","horizon_days","config","position","feature","op",
    "threshold_value","M","N"),metrics=c("landmark_days","horizon_days","config","dataset","status",
    "n","n_cases","auc","auc_lower","auc_upper","brier","sensitivity","specificity","ppv","npv"))
  for(part in names(needed)) if(length(missing <- setdiff(needed[[part]],names(list(items=items,metrics=metrics)[[part]]))))
    stop("Federated checklist ",part," are missing: ",paste(missing,collapse=", "))
  keep <- function(d) dplyr::filter(d,landmark_days %in% c(0,180),
    horizon_days %in% FEDERATED_CHECKLIST_HORIZONS,config %in% c("both","baseline"))
  items <- keep(items)
  metrics <- dplyr::filter(keep(metrics),dataset=="test")
  if(anyDuplicated(items[c("landmark_days","horizon_days","config","position")]) ||
     anyDuplicated(metrics[c("landmark_days","horizon_days","config")]))
    stop("Duplicate federated checklist rows in ",paste(unlist(paths),collapse="; "))
  for(column in c("auc","auc_lower","auc_upper"))
    if((!is.numeric(metrics[[column]]) && !all(is.na(metrics[[column]]))) ||
       any(!is.na(metrics[[column]]) & (metrics[[column]]<0 | metrics[[column]]>1)))
      stop("Invalid federated checklist ",column)
  list(items=dplyr::mutate(items,display_item=federated_checklist_item_label(feature,op,threshold_value,
    federated_checklist_units(items))),
    metrics=dplyr::mutate(metrics,model=if_else(config=="both","checklist","age_checklist")))
}

# Held-out AUC(t) per landmark (a) above the 1-year (b) and 5-year (c) checklists,
# one column per landmark. Cards come from checklist_supplement.R (sourced by figure_run.R).
render_federated_checklist_cards <- function(root,federated_path,dpi,overwrite,variant="pooled") {
  loaded <- load_federated_checklists(federated_path,variant)
  if(is.null(loaded) || !nrow(loaded$metrics)) return(invisible(NULL))
  version <- FEDERATED_MULTIVARIABLE_VARIANTS[[variant]]
  stem <- paste0("checklist_supplement",version$stem)
  landmark_levels <- sprintf("Landmark ADT +%d days",c(0,180))
  metrics <- loaded$metrics %>% mutate(
    series=factor(unname(FEDERATED_CHECKLIST_MODELS[model]),levels=unname(FEDERATED_CHECKLIST_MODELS)),
    horizon=factor(names(FEDERATED_CHECKLIST_HORIZONS)[match(horizon_days,FEDERATED_CHECKLIST_HORIZONS)],
      levels=names(FEDERATED_CHECKLIST_HORIZONS)),
    landmark_label=factor(sprintf("Landmark ADT +%d days",landmark_days),levels=landmark_levels))
  capture <- getOption("compass.figure_table_capture")
  for(part in c("items","metrics")) {
    path <- figure_sidecar_path(federated_output_path(root,paste0(stem,"_",part),".csv"))
    dir.create(dirname(path),recursive=TRUE,showWarnings=FALSE)
    readr::write_csv(loaded[[part]],path)
    if(is.function(capture)) capture(path)
  }
  dodge <- ggplot2::position_dodge(width=.7)
  auc <- ggplot2::ggplot(metrics,ggplot2::aes(horizon,auc,fill=series)) +
    ggplot2::geom_col(position=dodge,width=.65,na.rm=TRUE) +
    ggplot2::geom_errorbar(ggplot2::aes(ymin=auc_lower,ymax=auc_upper),position=dodge,
      width=.22,linewidth=.5,na.rm=TRUE) +
    ggplot2::geom_hline(yintercept=.5,color="grey40",linetype="dotted") +
    ggplot2::facet_wrap(~landmark_label,nrow=1,drop=FALSE) +
    ggplot2::scale_x_discrete(drop=FALSE) +
    ggplot2::scale_fill_manual(values=FEDERATED_CHECKLIST_COLORS,name=NULL,drop=FALSE) +
    ggplot2::labs(title="a  Held-out test AUC(t)",x="Checklist horizon",y="AUC(t)") +
    federated_transfer_theme()
  auc <- auc_break_axis(auc)
  cards <- list()
  for(h in names(FEDERATED_CHECKLIST_HORIZONS)) for(lm in c(0,180)) {
    days <- FEDERATED_CHECKLIST_HORIZONS[[h]]
    m <- dplyr::filter(metrics,landmark_days==lm,horizon_days==days)
    full <- dplyr::filter(m,config=="both")
    items <- loaded$items %>% dplyr::filter(landmark_days==lm,horizon_days==days,config=="both") %>%
      dplyr::arrange(position)
    if(nrow(items) && nrow(items)!=items$N[1L])
      stop("Federated checklist at landmark ",lm,", ",h," lists ",nrow(items)," items but N = ",items$N[1L])
    fitted <- nrow(items)>0L && nrow(full)>0L && identical(full$status,"ok")
    cell <- data.frame(landmark_days=lm,status=if(fitted) "ok" else "missing",
      reason=if(nrow(full)) paste("export status", full$status) else "No checklist exported",
      threshold=if(nrow(items)) items$M[1L] else NA,n_items=nrow(items),
      n_test=if(nrow(m)) m$n[1L] else NA,n_events_test=if(nrow(m)) m$n_cases[1L] else NA)
    lines <- checklist_card_lines(cell,dplyr::transmute(items,item_order=position,name=display_item),
      m,round(days/365),FEDERATED_CHECKLIST_MODELS,brier=FALSE,operating_point=FALSE)
    lines$landmark_label <- factor(sprintf("Landmark ADT +%d days",lm),levels=landmark_levels)
    cards[[h]][[length(cards[[h]])+1L]] <- lines
  }
  # Size each horizon row for its longest card, with compact section gaps.
  card_font <- FIGURE_FONT_SIZES[["body"]]
  panel_in <- vapply(cards,function(row) max(vapply(row,function(lines)
    checklist_card_layout(lines,card_font)$height,numeric(1))),numeric(1))
  rows <- lapply(seq_along(cards),function(i) {
    d <- dplyr::bind_rows(lapply(cards[[i]],function(l) {
      checklist_card_layout(l,card_font,panel_in[i])$lines
    }))
    plot_checklist_cards(d,sprintf("%s  %s checklists",letters[i+1L],names(cards)[i]),caption=NULL,
      font_size=card_font,brier=FALSE)
  })
  # Matching gtable widths line the AUC facets up with the card columns.
  grobs <- lapply(c(list(auc),rows),figure_plot_grob)
  if(length(unique(vapply(grobs,function(g) length(g$widths),integer(1))))==1L) {
    widths <- do.call(grid::unit.pmax,lapply(grobs,function(g) g$widths))
    for(i in seq_along(grobs)) grobs[[i]]$widths <- widths
  }
  heights <- c(4.0,panel_in+.4)
  p <- gridExtra::arrangeGrob(grobs=grobs,ncol=1,heights=grid::unit(heights,"in"))
  components <- getOption("compass.manuscript_components")
  if(is.function(components)) components(stem,c(list(auc),rows))
  save_federated_panel(p,federated_output_path(root,stem,".pdf"),FIGURE_MANUSCRIPT_WIDTH,sum(heights),dpi,overwrite)
  invisible(loaded)
}

# Platinum-trained federated bundles refit without Dana-Farber, scored on local
# endpoints by 04_federated_transfer.ipynb (`federated_transfer_adt_no_DFCI/`).
# No Dana-Farber patient was in training, so this is an external validation.
FEDERATED_TRANSFER_FILES <- c("transfer_metrics.csv","transfer_auc_t.csv")
# 04 in the patients with a Gleason score (ADT clock) / sequenced patients /
# sequenced patients with a Gleason score (sequencing-date clock): the
# transferred labs score vs a local out-of-fold clinical Cox and a combined Cox
# of the transferred score + the clinical covariates without age (the transferred
# full model already includes age; federated_clinical_comparison.py).
FEDERATED_TRANSFER_CLINICAL_FILE <- "transfer_clinical_comparison.csv"
# 04's patient-level transferred labs scores with Gleason and TP53/RB1/PTEN
# status on each clock; only aggregate KM / event-free / HR tables leave R.
FEDERATED_TRANSFER_KM_FILE <- "transfer_km_patients.csv"
# 04's Figure 6 inputs: patient-level flags of the frozen no-DFCI checklist (ADT
# clock), and its flag vs Gleason and TP53/RB1/PTEN rules (sequencing clock).
FEDERATED_CHECKLIST_PATIENTS_FILE <- "transfer_checklist_patients.csv"
FEDERATED_CHECKLIST_COMPARISON_FILE <- "transfer_checklist_comparison.csv"
# Figure 6 v2: the rule-comparison (panel b) patients with sequencing-clock flags; grid directories only.
FEDERATED_CHECKLIST_COMPARISON_PATIENTS_FILE <- "transfer_checklist_comparison_patients.csv"
# Run settings written by federated_endpoint_transfer.py (bootstrap count, seed, landmarks,
# horizons, AUC grid); published beside the transfer tables for the Methods.
FEDERATED_TRANSFER_RUN_FILE <- "transfer_run.json"
FEDERATED_TRANSFER_NO_DFCI_FILES <- c(FEDERATED_TRANSFER_FILES,FEDERATED_TRANSFER_CLINICAL_FILE,
  FEDERATED_TRANSFER_KM_FILE,FEDERATED_CHECKLIST_PATIENTS_FILE,FEDERATED_CHECKLIST_COMPARISON_FILE,
  FEDERATED_TRANSFER_RUN_FILE)
FEDERATED_TRANSFER_CLINICAL <- c(gleason="Gleason + age",trio="TP53/RB1/PTEN + age",
  trio_gleason="Gleason + TP53/RB1/PTEN + age")
FEDERATED_TRANSFER_CLINICAL_COLORS <- c(`Gleason + age`="#1baf7a",`TP53/RB1/PTEN + age`="#8e44ad",
  `Gleason + TP53/RB1/PTEN + age`="#d6336c")
# Somatic subpopulations run on a sequencing-date clock; the rest on ADT initiation.
FEDERATED_TRANSFER_CLINICAL_ORIGIN <- c(gleason="ADT initiation",trio="sequencing date",
  trio_gleason="sequencing date")
FEDERATED_TRANSFER_CLINICAL_SCORES <- c("transferred_labs","transferred_age","clinical_cox","combined_cox")
# Plotted scores (shape); color is the bundle, or the clinical model for the local Cox.
FEDERATED_TRANSFER_CLINICAL_TYPES <- c(transferred_labs="Federated score",clinical_cox="Local clinical Cox",
  combined_cox="Federated score + clinical (no age)")
# What the combined Cox adds to the transferred score; names its shape when one subpopulation is drawn.
FEDERATED_TRANSFER_CLINICAL_COMBINED <- c(gleason="Gleason",trio="TP53/RB1/PTEN",
  trio_gleason="Gleason + TP53/RB1/PTEN")
FEDERATED_TRANSFER_CLINICAL_SHAPES <- c(transferred_labs=16,clinical_cox=18,combined_cox=17)
# combined_cox - clinical_cox, absent from CSVs written before 04 fitted the combined Cox.
FEDERATED_TRANSFER_CLINICAL_OPTIONAL <- c("delta_auc_vs_clinical","delta_auc_vs_clinical_lo","delta_auc_vs_clinical_hi")
# Broad NEPC remains readable for historical exports; new runs use the six
# default endpoints. Keep this order aligned with the Python transfer labels.
FEDERATED_TRANSFER_ENDPOINTS_SHORT <- c(platinum="Platinum",nepc_t1="NEPC (t1)",
  nepc_t1_t2="NEPC (t1–t2)",nepc_t1_t2_t3="NEPC (t1–t3)",avpc="AVPC",
  avpc_or_adjacent="AVPC + adjacent",nepc="NEPC (broad)")
FEDERATED_TRANSFER_ENDPOINTS <- FEDERATED_TRANSFER_ENDPOINTS_SHORT
FEDERATED_TRANSFER_ENDPOINTS[["platinum"]] <- "Platinum (training endpoint)"
FEDERATED_TRANSFER_DEFAULT_ENDPOINTS <- setdiff(names(FEDERATED_TRANSFER_ENDPOINTS),"nepc")
# Main Figure 5 and Supplementary Figure 7 show a subset: mean AUC(t) / checklist accuracy for these
# endpoints, and KM curves, Cox HRs and 5-year probabilities for the narrower set.
MANUSCRIPT_TRANSFER_AUC_ENDPOINTS <- c("platinum","nepc_t1","nepc_t1_t2","nepc_t1_t2_t3","avpc")
MANUSCRIPT_TRANSFER_KM_ENDPOINTS <- c("platinum","nepc_t1_t2_t3","avpc")
# The w_avpc_adj subtype-label variant adds the AVPC + adjacent endpoint after AVPC
# to every manuscript transfer panel (AUC, accuracy, Cox HR, KM and probability).
manuscript_transfer_endpoints <- function(km = FALSE) {
  endpoints <- if (km) MANUSCRIPT_TRANSFER_KM_ENDPOINTS else MANUSCRIPT_TRANSFER_AUC_ENDPOINTS
  if (exists("subtype_with_adjacent", mode = "function") && subtype_with_adjacent())
    endpoints <- append(endpoints, "avpc_or_adjacent", after = match("avpc", endpoints))
  endpoints
}

# S6/S9 retain the full endpoint set (including legacy broad NEPC), but the
# combined AVPC + adjacent endpoint belongs only to the adjacent-label set.
manuscript_transfer_supplement_endpoints <- function() {
  endpoints <- names(FEDERATED_TRANSFER_ENDPOINTS)
  if (!subtype_with_adjacent()) endpoints <- setdiff(endpoints,"avpc_or_adjacent")
  endpoints
}

# Select the expected grid for new or historical exports; do not let missing
# endpoint rows make an incomplete grid look complete.
federated_transfer_grid_endpoints <- function(endpoints) {
  if(any(endpoints %in% c("nepc_t1","nepc_t1_t2","nepc_t1_t2_t3","avpc_or_adjacent")))
    FEDERATED_TRANSFER_DEFAULT_ENDPOINTS else c("platinum","avpc","nepc")
}
FEDERATED_TRANSFER_MODELS <- c(xgboost_cox="Federated XGBoost",dynamic_deephit="Federated dynamic DeepHit",
  elastic_net_cox="Federated elastic-net Cox")
FEDERATED_TRANSFER_SPEC <- list(stem="transfer_discrimination_no_dfci",auc_stem="transfer_auc_t_no_dfci",
  title="Federated platinum models trained without Dana-Farber, applied to local Dana-Farber endpoints",
  subtitle="External validation: no Dana-Farber patient contributed to training",
  source="Platinum-trained federated bundles refit without Dana-Farber and scored on the local ADT cohort; every endpoint, platinum included, is out of sample.")

# Path helpers mirror their namesakes in prepare_figure_data.py. Every federated
# input defaults to the rhino_data_v3 delivery under the COMPASS data root.
federated_config_path <- function(config, key, default) {
  path <- config[[key]]
  if(length(path)==1L && !is.na(path) && nzchar(path)) path else default
}
federated_rhino_root <- function(config)
  federated_config_path(config,"federated_rhino_root",file.path(config$data_root,"rhino_data_v3"))
federated_transfer_no_dfci_dir <- function(config)
  federated_config_path(config,"federated_transfer_no_dfci_path",
    file.path(federated_rhino_root(config),"federated_transfer_adt_no_DFCI"))
federated_figure_data_dir <- function(config)
  federated_config_path(config,"federated_figure_data_path",
    file.path(federated_rhino_root(config),"figure_data"))

load_federated_transfer <- function(directory, kind=c("metrics","auc_t")) {
  kind <- match.arg(kind)
  path <- file.path(directory,paste0("transfer_",kind,".csv"))
  if(!file.exists(path)) {
    warning("Federated transfer ",kind," unavailable; missing: ",path)
    return(NULL)
  }
  d <- readr::read_csv(path,show_col_types=FALSE)
  needed <- c("endpoint","bundle","landmark_days","config",if(kind=="metrics")
    c("model_family","n_patients","n_events","mean_auc") else c("horizon_days","auc","n_cases"))
  missing <- setdiff(needed,names(d))
  if(length(missing)) stop("Federated transfer ",kind," input is missing: ",paste(missing,collapse=", "))
  # Bootstrap CIs and the age-only comparison are absent when 04 ran without
  # them (or predates the mean AUC(t) bootstrap); keep the columns so plots
  # show gaps, not errors. Harrell's C stays in the CSV but is not plotted.
  optional <- if(kind=="metrics") c("mean_auc_lo","mean_auc_hi","mean_auc_baseline","delta_auc_vs_baseline",
    "delta_auc_lo","delta_auc_hi","c_index","c_index_lo","c_index_hi","c_index_baseline",
    "delta_c_vs_baseline","delta_c_lo","delta_c_hi") else character()
  for(column in setdiff(optional,names(d))) d[[column]] <- NA_real_
  d <- mutate(d,endpoint=tolower(endpoint),config=as.character(config)) %>%
    filter(endpoint %in% names(FEDERATED_TRANSFER_ENDPOINTS))
  # DeepHit is shown from its dynamic arm only: drop any landmark-arm full model
  # (04 no longer scores it). The landmark arm's age-only model is the bundle's
  # comparator and stays. Other families carry no training_arm.
  if("training_arm" %in% names(d))
    d <- filter(d,!(training_arm %in% "landmark" & config!="baseline"))
  bounded <- if(kind=="metrics") c("mean_auc","mean_auc_lo","mean_auc_hi","mean_auc_baseline",
    "c_index","c_index_lo","c_index_hi","c_index_baseline") else "auc"
  for(column in bounded) {
    if(!is.numeric(d[[column]]) && !all(is.na(d[[column]]))) stop("Non-numeric transfer metric: ",column)
    if(any(!is.na(d[[column]]) & (!is.finite(d[[column]]) | d[[column]]<0 | d[[column]]>1)))
      stop("Invalid transfer metric: ",column)
  }
  if(kind=="metrics" && (any(!is.finite(d$n_patients) | d$n_patients<0) ||
     any(!is.finite(d$n_events) | d$n_events<0 | d$n_events>d$n_patients)))
    stop("Invalid transfer patient/event counts")
  keys <- c("endpoint","bundle","landmark_days","config",if(kind=="auc_t") "horizon_days")
  if(anyDuplicated(d[keys])) stop("Duplicate ",paste(keys,collapse="/")," rows in federated transfer ",kind," input")
  if(!nrow(d)) warning("No platinum/NEPC/AVPC rows in federated transfer ",kind," input: ",path)
  d
}

# A transfer CSV written before 04 bootstrapped mean AUC(t) lacks the AUC
# columns the figures plot: warn and skip it rather than stop the whole run.
federated_transfer_stale <- function(d, needed, path) {
  missing <- setdiff(needed,names(d))
  if(!length(missing)) return(FALSE)
  warning("Federated transfer input predates the mean AUC(t) columns (rerun 04_federated_transfer.ipynb); missing ",
    paste(missing,collapse=", "),": ",path)
  TRUE
}

# 04's clinical comparison: one row per endpoint x landmark x subpopulation x
# bundle x score. The local Cox rows repeat for each bundle (each carries its
# paired ΔAUC(t) vs that bundle's transferred labs score, kept in the table only);
# the combined Cox (that bundle's score + the clinical covariates but age) is per bundle.
load_federated_transfer_clinical <- function(directory) {
  path <- file.path(directory,FEDERATED_TRANSFER_CLINICAL_FILE)
  if(!file.exists(path)) {
    warning("Federated transfer Gleason/TP53-RB1-PTEN comparison unavailable; missing: ",path)
    return(NULL)
  }
  d <- readr::read_csv(path,show_col_types=FALSE)
  needed <- c("endpoint","landmark_days","subpopulation","bundle","model_family","model",
    "n_patients","n_events","n_scored","n_scored_events")
  missing <- setdiff(needed,names(d))
  if(length(missing)) stop("Federated transfer clinical input is missing: ",paste(missing,collapse=", "))
  metrics <- c("mean_auc","mean_auc_lo","mean_auc_hi","delta_auc_vs_transferred","delta_auc_lo","delta_auc_hi")
  if(federated_transfer_stale(d,metrics,path)) return(NULL)
  for(column in setdiff(FEDERATED_TRANSFER_CLINICAL_OPTIONAL,names(d))) d[[column]] <- NA_real_
  metrics <- c(metrics,FEDERATED_TRANSFER_CLINICAL_OPTIONAL)
  d <- mutate(d,endpoint=tolower(endpoint),subpopulation=as.character(subpopulation),model=as.character(model)) %>%
    filter(endpoint %in% names(FEDERATED_TRANSFER_ENDPOINTS),subpopulation %in% names(FEDERATED_TRANSFER_CLINICAL))
  unknown <- setdiff(unique(d$model),FEDERATED_TRANSFER_CLINICAL_SCORES)
  if(length(unknown)) stop("Unknown federated transfer clinical score: ",paste(unknown,collapse=", "))
  for(column in metrics) {
    if(!is.numeric(d[[column]]) && !all(is.na(d[[column]]))) stop("Non-numeric transfer metric: ",column)
    low <- if(startsWith(column,"delta")) -1 else 0
    if(any(!is.na(d[[column]]) & (!is.finite(d[[column]]) | d[[column]]<low | d[[column]]>1)))
      stop("Invalid transfer metric: ",column)
  }
  if(any(!is.finite(d$n_events) | d$n_events<0 | d$n_events>d$n_patients) ||
     any(!is.finite(d$n_scored) | d$n_scored>d$n_patients | d$n_scored_events>d$n_scored))
    stop("Invalid transfer clinical patient/event counts")
  keys <- c("endpoint","landmark_days","subpopulation","bundle","model")
  if(anyDuplicated(d[keys])) stop("Duplicate ",paste(keys,collapse="/")," rows in federated transfer clinical input")
  if(!nrow(d)) warning("No platinum/NEPC/AVPC rows in federated transfer clinical input: ",path)
  d
}

# Mean AUC(t) of each transferred full model, the local Cox (one point; it does
# not depend on the bundle) and each bundle's combined Cox (transferred score +
# clinical covariates but age). The paired ΔAUC(t) columns stay in the exported
# table. series (color) is the bundle, or the clinical model for the local Cox;
# score_type (shape) is the score, the combined one named for its covariates
# when a single subpopulation is drawn.
prepare_federated_transfer_clinical <- function(d, subpopulations=names(FEDERATED_TRANSFER_CLINICAL), counts=NULL) {
  d <- filter(rename(d,score=model),subpopulation %in% subpopulations)
  d <- label_federated_transfer(d,sort(unique(d$landmark_days)),counts)
  clinical <- unname(FEDERATED_TRANSFER_CLINICAL[subpopulations])
  labels <- FEDERATED_TRANSFER_CLINICAL_TYPES
  if(length(subpopulations)==1L)
    labels[["combined_cox"]] <- paste("Federated score +",FEDERATED_TRANSFER_CLINICAL_COMBINED[[subpopulations]])
  types <- unname(labels[intersect(names(labels),d$score)])
  cox <- filter(d,score=="clinical_cox")
  bind_rows(
    mutate(filter(d,score %in% c("transferred_labs","combined_cox")),series=as.character(model)),
    mutate(distinct(cox,endpoint,landmark_days,subpopulation,.keep_all=TRUE),
      series=unname(FEDERATED_TRANSFER_CLINICAL[subpopulation]))) %>%
    mutate(value=mean_auc,lo=mean_auc_lo,hi=mean_auc_hi,
      series=factor(series,levels=c(levels(d$model),clinical)),
      score_type=factor(unname(labels[score]),levels=types),
      metric=factor("Mean AUC(t)"),
      subpopulation_label=factor(unname(FEDERATED_TRANSFER_CLINICAL[subpopulation]),levels=clinical))
}

# counts: optional per-endpoint strip line (federated_transfer_strip_counts).
label_federated_transfer <- function(d, landmarks=sort(unique(d$landmark_days)), counts=NULL) {
  known <- unname(FEDERATED_TRANSFER_MODELS)
  endpoints <- FEDERATED_TRANSFER_ENDPOINTS
  shown <- intersect(names(counts),names(endpoints))
  endpoints[shown] <- paste0(endpoints[shown],"\n",counts[shown])
  mutate(d,
    endpoint_label=factor(unname(endpoints[endpoint]),levels=unname(endpoints)),
    model=coalesce(unname(FEDERATED_TRANSFER_MODELS[tolower(model_family)]),bundle),
    model=factor(model,levels=c(intersect(known,model),sort(setdiff(unique(model),known)))),
    landmark=factor(sprintf("%s%d days",if_else(landmark_days>0,"+",""),landmark_days),
      levels=sprintf("%s%d days",ifelse(landmarks>0,"+",""),landmarks)))
}

# Patients/events per endpoint at one landmark, as facet-strip lines. Rows are
# per bundle/config (or per score) but share one cohort per endpoint.
federated_transfer_strip_counts <- function(d, landmark=0) {
  d <- d[d$landmark_days==landmark,,drop=FALSE]
  if(!nrow(d)) return(NULL)
  d <- d %>% group_by(endpoint) %>% summarise(n=max(n_patients),events=max(n_events),.groups="drop")
  setNames(sprintf("Day %d: n=%s\n%s events",as.integer(landmark),scales::comma(d$n),scales::comma(d$events)),
    d$endpoint)
}

prepare_federated_transfer <- function(metrics, counts=NULL) {
  d <- label_federated_transfer(metrics,counts=counts) %>% mutate(
    features=factor(if_else(config=="baseline","Age only","Full model"),levels=c("Full model","Age only")))
  mutate(d,metric=factor("Mean AUC(t)"),value=mean_auc,lo=mean_auc_lo,hi=mean_auc_hi)
}

federated_transfer_count_note <- function(metrics) {
  metrics %>% distinct(endpoint,landmark_days,n_patients,n_events) %>%
    mutate(endpoint=factor(endpoint,levels=names(FEDERATED_TRANSFER_ENDPOINTS))) %>%
    arrange(endpoint,landmark_days) %>%
    group_by(endpoint) %>%
    summarise(note=paste0(toupper(first(as.character(endpoint))),": ",paste(sprintf("%dd %s/%s",
      as.integer(landmark_days),scales::comma(n_patients),scales::comma(n_events)),collapse=", ")),.groups="drop") %>%
    pull(note) %>% paste(collapse="; ")
}

federated_transfer_colors <- function(models) {
  palette <- c(`Federated XGBoost`="#B58900",`Federated elastic-net Cox`="#2a78d6",
    `Federated dynamic DeepHit`="#2A9D8F")
  extra <- setdiff(models,names(palette))
  c(palette,setNames(rep_len(c("#1baf7a","#eb6834","#7f8c8d"),length(extra)),extra))
}

federated_transfer_theme <- function() {
  theme_fig() +
    theme(strip.placement="outside",strip.background=element_blank(),strip.text=element_text(face="bold"),
      legend.position="top",legend.justification="left",panel.grid.minor=element_blank(),
      panel.spacing=grid::unit(.8,"lines"),plot.title.position="plot",plot.caption.position="plot",
      plot.caption=element_text(hjust=0,size=10))
}

plot_federated_transfer <- function(d, caption, title=FEDERATED_TRANSFER_SPEC$title,
                                    subtitle=FEDERATED_TRANSFER_SPEC$subtitle) {
  references <- tibble(metric=factor(levels(d$metric),levels=levels(d$metric)),reference=.5)
  dodge <- position_dodge(width=.7)
  ggplot(d,aes(landmark,value,color=model,shape=features,group=interaction(model,features))) +
    geom_hline(data=references,aes(yintercept=reference),color="grey55",linetype="dotted",linewidth=.8) +
    figure_mean_auc_layer(position=dodge,width=0) +
    geom_point(position=dodge,size=2.8,stroke=1.1,fill="white",na.rm=TRUE) +
    scale_color_manual(values=federated_transfer_colors(levels(d$model)),name=NULL,drop=FALSE) +
    scale_shape_manual(values=c(`Full model`=16,`Age only`=21),name=NULL,drop=FALSE) +
    facet_grid(metric~endpoint_label,scales="free_y",switch="y") +
    scale_y_continuous(expand=expansion(mult=c(.05,.15))) +
    labs(x="Landmark after ADT start",y=NULL,caption=caption,title=title,subtitle=subtitle) +
    federated_transfer_theme()
}

# One model's discrimination as bars: landmarks on x, one facet per endpoint.
# One model (Figure 5a, XGBoost): a single fill, no legend. Several (Supplementary
# Figure 9: XGBoost, dynamic DeepHit, elastic-net Cox): bars dodged by model within
# each landmark, with a fill legend. No values are printed above the bars (removed 2026-12-16).
plot_federated_transfer_bars <- function(d, ymax=1) {
  d <- droplevels(d)
  models <- levels(d$model)
  if(length(models)<=1L) {
    fill <- unname(federated_transfer_colors(models)[as.character(d$model[1L])])
    p <- ggplot(d,aes(landmark,value)) +
      geom_col(fill=fill,width=.65,na.rm=TRUE) +
      geom_hline(yintercept=.5,color="grey40",linetype="dotted",linewidth=.5) +
      facet_grid(.~endpoint_label) +
      labs(x="Landmark after ADT initiation",y="Mean AUC(t)") +
      federated_transfer_theme() + theme(legend.position="none")
    p <- p + figure_mean_auc_layer()
  } else {
    dodge <- position_dodge(width=.8)
    p <- ggplot(d,aes(landmark,value,fill=model,group=model)) +
      geom_col(position=dodge,width=.75,na.rm=TRUE) +
      geom_hline(yintercept=.5,color="grey40",linetype="dotted",linewidth=.5) +
      scale_fill_manual(values=federated_transfer_colors(models)[models],name=NULL,drop=FALSE) +
      facet_grid(.~endpoint_label) +
      labs(x="Landmark after ADT initiation",y="Mean AUC(t)") +
      federated_transfer_theme() + theme(legend.position="top")
    p <- p + figure_mean_auc_layer(position=dodge,width=.25)
  }
  auc_break_axis(p,upper=max(1.04,ymax))
}

plot_federated_transfer_clinical <- function(d, caption, title=NULL, subtitle=NULL) {
  references <- tibble(metric=factor(levels(d$metric),levels=levels(d$metric)),reference=.5)
  series <- levels(d$series)
  colors <- c(federated_transfer_colors(setdiff(series,FEDERATED_TRANSFER_CLINICAL)),
    FEDERATED_TRANSFER_CLINICAL_COLORS)[series]
  shapes <- setNames(FEDERATED_TRANSFER_CLINICAL_SHAPES[d$score[match(levels(d$score_type),d$score_type)]],
    levels(d$score_type))
  rows <- if(length(unique(d$subpopulation_label))>1) vars(subpopulation_label,metric) else vars(metric)
  dodge <- position_dodge(width=.75)
  ggplot(d,aes(landmark,value,color=series,shape=score_type,group=interaction(series,score_type))) +
    geom_hline(data=references,aes(yintercept=reference),color="grey55",linetype="dotted",linewidth=.8) +
    figure_mean_auc_layer(position=dodge,width=0) +
    geom_point(position=dodge,size=3,stroke=1.1,na.rm=TRUE) +
    scale_color_manual(values=colors,name=NULL,drop=FALSE,guide=guide_legend(override.aes=list(shape=15))) +
    scale_shape_manual(values=shapes,name=NULL,drop=FALSE) +
    facet_grid(rows=rows,cols=vars(endpoint_label),scales="free_y",switch="y") +
    scale_y_continuous(expand=expansion(mult=c(.05,.15))) +
    labs(x="Landmark after ADT start",y=NULL,caption=caption,title=title,subtitle=subtitle) +
    federated_transfer_theme()
}

# Manuscript alternatives retain the same estimates and bootstrap intervals.
# Color represents landmark; model/clinical comparisons are directly labeled.
manuscript_transfer_settings <- function() {
  layout <- match.arg(Sys.getenv("COMPASS_TRANSFER_LAYOUT", "interval"), c("interval", "scatter"))
  landmarks <- suppressWarnings(as.integer(trimws(strsplit(
    Sys.getenv("COMPASS_TRANSFER_LANDMARKS", "0,180"), ",", fixed=TRUE)[[1]])))
  if (!length(landmarks) || anyNA(landmarks) || any(!landmarks %in% c(0L,180L)))
    stop("COMPASS_TRANSFER_LANDMARKS must select from 0,180")
  list(layout=layout,landmarks=sort(unique(landmarks)))
}

federated_transfer_comparisons <- function(d, clinical=FALSE) {
  if (clinical) {
    d <- mutate(d,comparison=case_when(
      score=="clinical_cox" ~ "Clinical only",
      score=="combined_cox" & model_family=="xgboost_cox" ~ "XGBoost + clinical",
      score=="combined_cox" ~ "Elastic-net + clinical",
      model_family=="xgboost_cox" ~ "XGBoost",
      TRUE ~ "Elastic-net Cox"))
    order <- c("Clinical only","XGBoost","XGBoost + clinical","Elastic-net Cox","Elastic-net + clinical")
  } else {
    d <- mutate(d,comparison=if_else(model_family=="xgboost_cox","XGBoost","Elastic-net Cox"))
    order <- c("XGBoost","Elastic-net Cox")
  }
  mutate(d,comparison=factor(comparison,levels=rev(order)))
}

plot_federated_transfer_intervals <- function(d, clinical=FALSE, limits=NULL) {
  d <- mutate(federated_transfer_comparisons(d,clinical),
    landmark=factor(landmark,levels=rev(levels(landmark))))
  colors <- c(`0 days`="#6b7280",`+180 days`="#B58900")
  dodge <- position_dodge(width=.65)
  ggplot(d,aes(comparison,value,color=landmark,group=landmark)) +
    geom_hline(yintercept=.5,color="grey65",linetype="dotted",linewidth=.5) +
    figure_mean_auc_layer(position=dodge,width=0) +
    geom_point(position=dodge,size=2,na.rm=TRUE) +
    scale_color_manual(values=colors,breaks=names(colors),name="Landmark",drop=TRUE) +
    scale_y_continuous(breaks=scales::breaks_extended(n=3),expand=expansion(mult=c(.15,.15))) +
    facet_grid(.~endpoint_label) + coord_flip(ylim=limits) +
    labs(x=NULL,y="Mean AUC(t)") + federated_transfer_theme() +
    theme(legend.position="bottom",panel.grid.major.y=element_line(color="#eeeeee",linewidth=.3))
}

# Equal weight to each prediction landmark, never to bundle rows
# or patient counts. Marginal bootstrap limits cannot give a CI for this mean.
federated_transfer_clinical_count_note <- function(clinical, subpopulation) {
  d <- clinical[clinical$subpopulation==subpopulation,,drop=FALSE]
  if(!nrow(d)) return("none")
  federated_transfer_count_note(d)
}

write_federated_transfer_table <- function(root, data, stem) {
  path <- figure_sidecar_path(federated_output_path(root,stem,".csv"))
  dir.create(dirname(path),recursive=TRUE,showWarnings=FALSE)
  readr::write_csv(data,path)
  capture <- getOption("compass.figure_table_capture")
  if(is.function(capture)) capture(path)
}

render_federated_transfer <- function(root, directory, dpi, overwrite) {
  spec <- FEDERATED_TRANSFER_SPEC
  metrics <- load_federated_transfer(directory,"metrics")
  if(is.null(metrics) || !nrow(metrics)) return(invisible(NULL))
  auc_t <- load_federated_transfer(directory,"auc_t")
  caption <- paste(spec$source,
    "Mean AUC(t): IPCW cumulative/dynamic AUC over the estimable 1-, 2-, 3- and 5-year horizons.",
    figure_mean_auc_note(),
    paste0("Patients/events by landmark — ",federated_transfer_count_note(metrics),"."),sep="\n")
  d <- prepare_federated_transfer(metrics)
  write_federated_transfer_table(root,metrics,spec$stem)
  if(!is.null(auc_t) && nrow(auc_t)) write_federated_transfer_table(root,auc_t,spec$auc_stem)
  run <- file.path(directory,FEDERATED_TRANSFER_RUN_FILE)
  if(file.exists(run)) {
    target <- figure_sidecar_path(federated_output_path(root,"transfer_run_no_dfci",".json"))
    dir.create(dirname(target),recursive=TRUE,showWarnings=FALSE)
    if(!file.copy(run,target,overwrite=TRUE)) stop("Cannot copy federated transfer run settings: ",run)
    capture <- getOption("compass.figure_table_capture")
    if(is.function(capture)) capture(target)
  } else warning("Federated transfer run settings unavailable; missing: ",run)
  save_federated_panel(plot_federated_transfer(d,caption,spec$title,spec$subtitle),
    federated_output_path(root,spec$stem,".pdf"),max(13,3*length(unique(metrics$endpoint))),6,dpi,overwrite)
  invisible(metrics)
}

render_federated_transfer_clinical <- function(root, directory, dpi, overwrite) {
  clinical <- load_federated_transfer_clinical(directory)
  if(is.null(clinical) || !nrow(clinical)) return(invisible(NULL))
  caption <- paste(FEDERATED_TRANSFER_SPEC$source,
    "Transferred full labs models scored unchanged. Local unpenalized Cox models (Gleason score + age; TP53, RB1, PTEN any-alteration indicators + age; Gleason + TP53/RB1/PTEN + age) and combined Cox models (each transferred score, standardized, + the same clinical covariates without age, which the transferred full models already include) are scored out-of-fold (stratified K-fold) on the same patients.",
    "Gleason: ADT-initiation clock. TP53/RB1/PTEN with or without Gleason: sequencing-date clock (sequenced patients; transferred models rescored on labs before sequencing + landmark). Clinical data had to be available before the landmark. Mean AUC(t) over the horizons estimable in each subpopulation.",
    figure_mean_auc_note(),
    paste0("Gleason subpopulation patients/events — ",federated_transfer_clinical_count_note(clinical,"gleason"),"."),
    paste0("Sequenced subpopulation patients/events — ",federated_transfer_clinical_count_note(clinical,"trio"),"."),
    paste0("Sequenced with Gleason subpopulation patients/events — ",
      federated_transfer_clinical_count_note(clinical,"trio_gleason"),"."),sep="\n")
  write_federated_transfer_table(root,clinical,"transfer_clinical_comparison_no_dfci")
  save_federated_panel(plot_federated_transfer_clinical(prepare_federated_transfer_clinical(clinical),caption,
      "Transferred federated labs models alone and combined with Gleason and TP53/RB1/PTEN",
      "Federated models trained without Dana-Farber; local and combined Cox models fitted on Dana-Farber patients and scored out-of-fold"),
    federated_output_path(root,"transfer_clinical_comparison_no_dfci",".pdf"),
    max(13,3*length(unique(clinical$endpoint))),10,dpi,overwrite)
  invisible(clinical)
}

# Time-to-event views of the transferred labs score (Federated Figure 5 e-h and
# 05_transfer_survival/km/). Score groups use Dana-Farber cutpoints computed within each
# clock x endpoint x bundle x landmark cohort: each endpoint has its own at-risk
# patients and scores. Gleason views run on the ADT clock and TP53/RB1/PTEN
# views on the sequencing clock (no somatic data on the ADT clock). The panel-h
# gradient puts every group on the sequencing clock (sequenced patients).
FEDERATED_TRANSFER_KM_CLOCKS <- c(adt="ADT",sequencing="sequencing")
# Single-word labels keep "<label>-free"; multi-word labels ("AVPC + adjacent")
# read ambiguously with a "-free" suffix, so they take "<label> event-free".
FEDERATED_TRANSFER_KM_YLAB <- setNames(paste0(FEDERATED_TRANSFER_ENDPOINTS_SHORT,
  ifelse(grepl(" ",FEDERATED_TRANSFER_ENDPOINTS_SHORT,fixed=TRUE)," event-free","-free")," probability"),
  names(FEDERATED_TRANSFER_ENDPOINTS_SHORT))
# Legend phrase for "Kaplan-Meier <x> survival", worded as the KM y-axis.
federated_transfer_free_phrase <- function(endpoint)
  sub(" probability$","",if(endpoint=="platinum") "platinum-free probability" else FEDERATED_TRANSFER_KM_YLAB[[endpoint]])
FEDERATED_TRANSFER_ENDPOINT_COLORS <- setNames(
  c("#0072B2","#D55E00","#E69F00","#CC79A7","#009E73","#56B4E9","#882255"),
  unname(FEDERATED_TRANSFER_ENDPOINTS))
# Event probabilities (Figure 5 f-h and the transfer gradient tables) are read at 5 years.
FEDERATED_TRANSFER_KM_HORIZON <- 1825
# Panels with fewer events are not drawn.
FEDERATED_TRANSFER_KM_MIN_EVENTS <- 5
# Supplementary Figure S9 Cox cells: estimated whenever at least one event is observed.
FEDERATED_TRANSFER_COX_HR_MIN_EVENTS <- 1
# Manuscript KM panels (top vs bottom 10% of this bundle's score, one per
# endpoint) and gradient; other bundles, landmarks and views are in 05_transfer_survival/km/.
FEDERATED_TRANSFER_KM_FIGURE <- list(model_family="xgboost_cox",landmark_days=180)
FEDERATED_TRANSFER_GLEASON <- c("Gleason ≤7","Gleason ≥8")
FEDERATED_TRANSFER_TRIO <- c("TP53/RB1/PTEN wild-type","TP53/RB1/PTEN altered")
FEDERATED_CHECKLIST_GROUPS <- c("Checklist negative","Checklist positive")
federated_transfer_cross <- function(groups)
  paste(rep(groups,each=2),c("low score","high score"),sep=" · ")
# Literal levels: figure_extreme_labels(.2) and (.1), without needing the pipeline at source time.
FEDERATED_TRANSFER_KM_VIEWS <- list(
  score=list(clock="adt",column="score_extreme",levels=c("Bottom 20%","Top 20%"),label="Federated score"),
  score_decile=list(clock="adt",column="score_decile",levels=c("Bottom 10%","Top 10%"),label="Federated score"),
  gleason=list(clock="adt",column="gleason_group",levels=FEDERATED_TRANSFER_GLEASON,label="Gleason"),
  trio=list(clock="sequencing",column="trio_group",levels=FEDERATED_TRANSFER_TRIO,label="TP53/RB1/PTEN"),
  score_trio=list(clock="sequencing",column="score_trio",levels=federated_transfer_cross(FEDERATED_TRANSFER_TRIO),
    label="Federated score × TP53/RB1/PTEN"),
  # Figure 6 only; fitted from 04's checklist patients, not the score table.
  checklist=list(clock="adt",column="checklist",levels=FEDERATED_CHECKLIST_GROUPS,label="Checklist"),
  # Figure 6 v2: the same groups in the panel b population (sequenced, Gleason available).
  checklist_seq=list(clock="sequencing",column="checklist",levels=FEDERATED_CHECKLIST_GROUPS,label="Checklist"))
FEDERATED_TRANSFER_GRADIENT <- list(
  score_quartile=list(clock="sequencing",levels=paste0("Q",1:4),label="Federated score quartile"),
  score_decile=list(clock="sequencing",levels=c("Bottom 10%","Top 10%"),label="Federated score"),
  score_extreme=list(clock="sequencing",levels=c("Bottom 20%","Top 20%"),label="Federated score"),
  score_tertile=list(clock="sequencing",levels=c("Bottom tertile","Top tertile"),label="Federated score"),
  # Optional median split (Figure 5 f-h used it 2026-12-11 to 12-16); ties at the median go to the bottom half.
  score_half=list(clock="sequencing",levels=c("low score","high score"),label="Federated score"),
  gleason_group=list(clock="sequencing",levels=FEDERATED_TRANSFER_GLEASON,label="Gleason"),
  trio_group=list(clock="sequencing",levels=FEDERATED_TRANSFER_TRIO,label="TP53/RB1/PTEN"),
  trio_pattern=list(clock="sequencing",
    levels=c("WT","TP53","PTEN","RB1","2 MT","3 MT"),
    label="TP53/PTEN/RB1 alteration"))
# Figure 5e: one low vs high pair per stratifier, TP53/RB1/PTEN by number altered.
FEDERATED_TRANSFER_RISK_STRATIFIERS <- c("score_decile","gleason_group","trio_group")
FEDERATED_TRANSFER_TRIO_COUNTS <- c("0 altered","≥1 altered")
FEDERATED_TRANSFER_KM_TABLES <- c(curves="transfer_km_curves_no_dfci",summary="transfer_km_summary_no_dfci",
  gradient="transfer_km_gradient_no_dfci")
federated_transfer_horizon_label <- function(horizon=FEDERATED_TRANSFER_KM_HORIZON)
  sprintf("%d-year",as.integer(round(horizon/365)))

load_federated_transfer_km <- function(directory) {
  path <- file.path(directory,FEDERATED_TRANSFER_KM_FILE)
  if(!file.exists(path)) {
    warning("Federated transfer KM patients unavailable; missing: ",path)
    return(NULL)
  }
  # The ADT_* somatic columns (Supplementary Figure 9 e; absent in older exports) are mostly empty,
  # so pin their parsers rather than let a long NA run be guessed as logical.
  header <- names(readr::read_csv(path,n_max=0,show_col_types=FALSE))
  adt_types <- c(list(ADT_HAS_SEQUENCING=readr::col_character()),
    stats::setNames(rep(list(readr::col_double()),3),paste0("ADT_",c("TP53","RB1","PTEN"),"_ANY")))
  d <- readr::read_csv(path,show_col_types=FALSE,
    col_types=do.call(readr::cols,c(list(HAS_SEQUENCING=readr::col_character()),
      adt_types[names(adt_types) %in% header],list(.default=readr::col_guess()))))
  needed <- c("clock","endpoint","bundle","model_family","landmark_days","person_id","risk_score",
    "duration_days","event","GLEASON_SCORE","HAS_SEQUENCING","TP53_ANY","RB1_ANY","PTEN_ANY")
  missing <- setdiff(needed,names(d))
  if(length(missing)) stop("Federated transfer KM input is missing: ",paste(missing,collapse=", "))
  d <- mutate(d,clock=as.character(clock),endpoint=tolower(endpoint),model_family=as.character(model_family),
      # pandas writes the True/NaN flag as "1.0" once it is concatenated with the all-NaN ADT-clock column.
      sequenced=toupper(HAS_SEQUENCING) %in% c("TRUE","T") | suppressWarnings(as.numeric(HAS_SEQUENCING)) %in% 1) %>%
    filter(endpoint %in% names(FEDERATED_TRANSFER_ENDPOINTS),clock %in% names(FEDERATED_TRANSFER_KM_CLOCKS))
  if(any(!d$event %in% c(0,1)) || any(!is.finite(d$duration_days) | d$duration_days<0))
    stop("Invalid federated transfer KM outcomes")
  keys <- c("clock","endpoint","bundle","landmark_days","person_id")
  if(anyDuplicated(d[keys])) stop("Duplicate ",paste(keys,collapse="/")," rows in federated transfer KM input")
  if(!nrow(d)) warning("No platinum/NEPC/AVPC rows in federated transfer KM input: ",path)
  d
}

# Ties at the median go low, matching the closed-bottom figure_extreme_quintiles.
federated_transfer_score_half <- function(x) {
  out <- rep(NA_character_,length(x)); ok <- is.finite(x)
  if(any(ok)) out[ok] <- ifelse(x[ok]>median(x[ok]),"high score","low score")
  out
}
# Score Q1..Qk. Tied scores stay in one group; if ties collapse a group there is no gradient.
federated_transfer_score_quantile <- function(x, k=4L) {
  out <- rep(NA_character_,length(x)); ok <- is.finite(x)
  if(sum(ok)<k) return(out)
  breaks <- unique(quantile(x[ok],seq(0,1,1/k),names=FALSE))
  if(length(breaks)!=k+1L) return(out)
  out[ok] <- paste0("Q",cut(x[ok],breaks,include.lowest=TRUE,labels=FALSE))
  out
}

federated_transfer_km_groups <- function(d) {
  sequenced <- d$clock=="sequencing" & d$sequenced
  trio_n <- d$TP53_ANY+d$RB1_ANY+d$PTEN_ANY
  d %>% group_by(clock,endpoint,bundle,landmark_days) %>%
    mutate(score_extreme=as.vector(figure_extreme_quintiles(risk_score)),
      score_decile=as.vector(figure_extreme_quintiles(risk_score,.1)),
      score_tertile=as.vector(figure_extreme_quintiles(risk_score,1/3)),
      score_half=federated_transfer_score_half(risk_score),
      score_quartile=federated_transfer_score_quantile(risk_score,4L)) %>% ungroup() %>%
    mutate(gleason_group=if_else(clock=="adt" | sequenced,figure_gleason_groups(GLEASON_SCORE),NA_character_),
      trio_group=if_else(sequenced,FEDERATED_TRANSFER_TRIO[1+(trio_n>0)],NA_character_),
      trio_pattern=case_when(
        sequenced & trio_n==0 ~ "WT",
        sequenced & trio_n==1 & TP53_ANY==1 ~ "TP53",
        sequenced & trio_n==1 & PTEN_ANY==1 ~ "PTEN",
        sequenced & trio_n==1 & RB1_ANY==1 ~ "RB1",
        sequenced & trio_n==2 ~ "2 MT",
        sequenced & trio_n==3 ~ "3 MT",
        TRUE ~ NA_character_),
      score_trio=if_else(is.na(trio_group)|is.na(score_half),NA_character_,
        paste(trio_group,score_half,sep=" · ")))
}

federated_transfer_km_fit <- function(z, column, levels) {
  z <- z[z[[column]] %in% levels,,drop=FALSE]
  present <- levels[levels %in% z[[column]]]
  if(length(present)<2L || sum(z$event)<FEDERATED_TRANSFER_KM_MIN_EVENTS) return(NULL)
  curves <- bind_rows(lapply(present,function(group) {
    fit <- survival::survfit(survival::Surv(duration_days,event)~1,data=z[z[[column]]==group,])
    tibble(stratum=group,time=c(0,fit$time),survival=c(1,fit$surv),lower=c(1,fit$lower),upper=c(1,fit$upper))
  }))
  z$stratum <- z[[column]]
  logrank <- tryCatch({
    test <- survival::survdiff(survival::Surv(duration_days,event)~stratum,data=z)
    pchisq(test$chisq,length(test$n)-1,lower.tail=FALSE)
  },error=function(e) NA_real_)
  counts <- z %>% group_by(stratum) %>% summarise(n=n(),events=sum(event),.groups="drop") %>%
    arrange(match(stratum,levels)) %>% mutate(logrank_p=logrank)
  list(curves=curves,counts=counts)
}

federated_transfer_event_free <- function(z, horizon=FEDERATED_TRANSFER_KM_HORIZON) {
  none <- c(event_free=NA_real_,lo=NA_real_,hi=NA_real_)
  if(!nrow(z)) return(none)
  fit <- survival::survfit(survival::Surv(duration_days,event)~1,data=z)
  # Follow-up ending before the horizon is unestimable unless every patient had the event.
  if(max(z$duration_days)<horizon && utils::tail(fit$surv,1)>0) return(none)
  s <- summary(fit,times=horizon,extend=TRUE)
  if(length(s$surv)!=1L) return(none)
  c(event_free=s$surv,lo=s$lower,hi=s$upper)
}

# Aggregate tables for every endpoint x bundle x landmark: KM curves and
# per-stratum counts with the log-rank p, and event-free probabilities at
# FEDERATED_TRANSFER_KM_HORIZON.
federated_transfer_km_tables <- function(km) {
  d <- federated_transfer_km_groups(km)
  keys <- distinct(d,endpoint,bundle,model_family,landmark_days) %>%
    arrange(match(endpoint,names(FEDERATED_TRANSFER_ENDPOINTS)),model_family,landmark_days)
  out <- list(curves=list(),summary=list(),gradient=list())
  for(i in seq_len(nrow(keys))) {
    key <- keys[i,]
    cell <- semi_join(d,key,by=names(key))
    tag <- function(x,...) bind_cols(key[rep(1L,nrow(x)),],tibble(...,.rows=nrow(x)),x)
    for(view in names(FEDERATED_TRANSFER_KM_VIEWS)) {
      v <- FEDERATED_TRANSFER_KM_VIEWS[[view]]
      if(!v$column %in% names(cell)) next
      z <- cell[cell$clock==v$clock,,drop=FALSE]
      fit <- federated_transfer_km_fit(z,v$column,v$levels)
      if(!is.null(fit)) {
        out$curves[[length(out$curves)+1]] <- tag(fit$curves,view=view,clock=v$clock)
        out$summary[[length(out$summary)+1]] <- tag(fit$counts,view=view,clock=v$clock)
      }
    }
    for(stratifier in names(FEDERATED_TRANSFER_GRADIENT)) {
      g <- FEDERATED_TRANSFER_GRADIENT[[stratifier]]
      z <- cell[cell$clock==g$clock,,drop=FALSE]
      rows <- bind_rows(lapply(g$levels,function(group) {
        zz <- z[z[[stratifier]] %in% group,,drop=FALSE]
        if(!nrow(zz)) return(NULL)
        tibble(group=group,n=nrow(zz),events=sum(zz$event),!!!as.list(federated_transfer_event_free(zz)))
      }))
      if(nrow(rows)) out$gradient[[length(out$gradient)+1]] <- tag(rows,stratifier=stratifier,
        stratifier_label=g$label,clock=g$clock,horizon_days=FEDERATED_TRANSFER_KM_HORIZON)
    }
  }
  lapply(out,bind_rows)
}

# Unpenalized univariable Cox models of time to each endpoint from each landmark,
# one per predictor, within five supplementary cohorts and three main analysis sets.
# Every predictor in a cohort is fit in the same patients, so the patients/events
# of a cell match across its predictors. The supplementary cohorts are:
#   adt                 ADT clock, everyone at risk: score;
#   adt_gleason         ADT clock, valid (2-10) Gleason score before the landmark:
#                       score, Gleason;
#   sequencing          sequencing clock, sequenced with known TP53/RB1/PTEN status:
#                       score, TP53, RB1, PTEN;
#   sequencing_gleason  the sequencing cohort with a valid Gleason score before
#                       sequencing + landmark: score, Gleason, TP53, RB1, PTEN;
#   adt_sequenced       ADT clock, a sequencing report before ADT + landmark (the
#                       ADT_* columns of transfer_km_patients.csv, from the report
#                       closest to the landmark among those reported by then):
#                       score, TP53, RB1, PTEN.
# On the ADT clock somatic status comes only from those ADT_* columns, and only the
# adt_sequenced cohort uses it (the KM strata never do). The score is per SD (standardized within
# the cohort's patients at risk in each endpoint x bundle x landmark cell), Gleason a
# continuous covariate per 1-point increase, TSG count the number of TP53/RB1/PTEN genes with any
# alteration (0-3) per additional altered gene; per-gene MT vs WT predictors remain defined for older tables.
# 95% Wald CIs and two-sided Wald P. Cells without an event (FEDERATED_TRANSFER_COX_HR_MIN_EVENTS), without predictor
# variation (or, for a gene, without events in both groups) or whose fit fails are kept
# with NA estimates so the panels can label them.
FEDERATED_TRANSFER_COX_HR_TABLE <- "transfer_km_cox_hr_no_dfci"
FEDERATED_TRANSFER_COX_HR_PREDICTORS <- list(
  score=list(column="risk_score",type="per SD",label="Score\n(per SD)",color=NULL),
  gleason=list(column="gleason_score",type="per point",label="Gleason\n(per point)",color="#1baf7a"),
  tp53=list(column="tp53_mt",type="binary",label="TP53\nMT vs WT",color="#8e44ad"),
  rb1=list(column="rb1_mt",type="binary",label="RB1\nMT vs WT",color="#c0392b"),
  pten=list(column="pten_mt",type="binary",label="PTEN\nMT vs WT",color="#2e86c1"),
  tsg_count=list(column="tsg_count",type="per gene",label="TSG count\n(per gene)",color="#8e44ad"))
FEDERATED_TRANSFER_COX_HR_COHORTS <- list(
  adt=list(clock="adt",gleason=FALSE,genes=FALSE,predictors="score",
    title="ADT landmark cohort"),
  adt_gleason=list(clock="adt",gleason=TRUE,genes=FALSE,predictors=c("score","gleason"),
    title="ADT landmark cohort with Gleason score"),
  sequencing=list(clock="sequencing",gleason=FALSE,genes=TRUE,predictors=c("score","tsg_count"),
    title="Sequencing cohort"),
  sequencing_gleason=list(clock="sequencing",gleason=TRUE,genes=TRUE,
    predictors=c("score","gleason","tsg_count"),title="Sequencing cohort with Gleason score"),
  adt_sequenced=list(clock="adt",gleason=FALSE,genes=TRUE,predictors=c("score","tsg_count"),
    title="ADT landmark cohort sequenced before the landmark"))
# Alternative Figure 5 panel b: score/Gleason on the ADT clock, genes on the sequencing clock.
# Score uses the full continuous score, not only the displayed Q1/Q5 extremes.
FEDERATED_TRANSFER_COX_HR_MAIN_COHORTS <- list(
  adt_score=list(clock="adt",gleason=FALSE,genes=FALSE,predictors="score"),
  adt_gleason_available=list(clock="adt",gleason=TRUE,genes=FALSE,predictors="gleason"),
  sequencing_tsg=list(clock="sequencing",gleason=FALSE,genes=TRUE,predictors="tsg_count"))
federated_transfer_cox_hr_cell <- function(z, column="risk_score", type=c("per SD","per point","binary","per gene")) {
  type <- match.arg(type)
  na <- tibble(sd_score=NA_real_,log_hr=NA_real_,se=NA_real_,hazard_ratio=NA_real_,
    ci_lower=NA_real_,ci_upper=NA_real_,p_value=NA_real_)
  x <- suppressWarnings(as.numeric(z[[column]]))
  z <- z[is.finite(x),,drop=FALSE]; x <- x[is.finite(x)]
  s <- if(length(x)>1L) stats::sd(x) else NA_real_
  out <- function(r) bind_cols(tibble(n=nrow(z),events=sum(z$event)),
    mutate(r,sd_score=if(type=="per SD") s else NA_real_))
  if(sum(z$event)<FEDERATED_TRANSFER_COX_HR_MIN_EVENTS || !is.finite(s) || s<=0) return(out(na))
  if(type=="per SD") x <- (x-mean(x))/s
  # A binary group without events has no finite Cox estimate.
  if(type=="binary" && (!all(c(0,1) %in% x) || any(tapply(z$event,x,sum)==0))) return(out(na))
  z$predictor_x <- x
  fit <- tryCatch(survival::coxph(survival::Surv(duration_days,event)~predictor_x,data=z,ties="efron"),
    error=function(e) NULL)
  if(is.null(fit)) return(out(na))
  b <- unname(stats::coef(fit)[["predictor_x"]]); se <- sqrt(unname(stats::vcov(fit)[1,1]))
  if(!is.finite(b) || !is.finite(se)) return(out(na))
  out(tibble(log_hr=b,se=se,hazard_ratio=exp(b),ci_lower=exp(b-stats::qnorm(.975)*se),
    ci_upper=exp(b+stats::qnorm(.975)*se),p_value=2*stats::pnorm(-abs(b/se))))
}
federated_transfer_cox_hr <- function(km) {
  if(is.null(km) || !nrow(km)) return(NULL)
  d <- federated_transfer_km_groups(km)
  # Valid Gleason scores only (gleason_group is NA outside 2-10 and off the two clocks' cohorts).
  d$gleason_score <- ifelse(is.na(d$gleason_group),NA_real_,suppressWarnings(as.numeric(d$GLEASON_SCORE)))
  # Gene status per clock: the sequencing specimen on the sequencing clock, the report
  # available before ADT + landmark (ADT_* columns; absent in older exports) on the ADT clock.
  adt <- d$clock=="adt"
  for(gene in c("TP53","RB1","PTEN")) {
    seq_x <- suppressWarnings(as.numeric(d[[paste0(gene,"_ANY")]]))
    adt_col <- paste0("ADT_",gene,"_ANY")
    adt_x <- if(adt_col %in% names(d)) suppressWarnings(as.numeric(d[[adt_col]])) else rep(NA_real_,nrow(d))
    x <- ifelse(adt,adt_x,seq_x)
    d[[paste0(tolower(gene),"_mt")]] <- ifelse(is.finite(x),as.numeric(x>0),NA_real_)
  }
  genes_known <- is.finite(d$tp53_mt) & is.finite(d$rb1_mt) & is.finite(d$pten_mt)
  # Count altered genes (0-3), not individual variants; missing status stays missing.
  d$tsg_count <- d$tp53_mt+d$rb1_mt+d$pten_mt
  rows <- list()
  cohorts <- c(FEDERATED_TRANSFER_COX_HR_COHORTS,FEDERATED_TRANSFER_COX_HR_MAIN_COHORTS)
  for(cohort in names(cohorts)) {
    spec <- cohorts[[cohort]]
    keep <- d$clock==spec$clock
    if(spec$clock=="sequencing") keep <- keep & d$sequenced %in% TRUE
    if(spec$gleason) keep <- keep & is.finite(d$gleason_score)
    if(spec$genes) keep <- keep & genes_known
    z <- d[keep,,drop=FALSE]
    if(!nrow(z)) next
    for(predictor in spec$predictors) {
      p <- FEDERATED_TRANSFER_COX_HR_PREDICTORS[[predictor]]
      # Plain assignment after group_modify(): inside mutate() `predictor` would mask to a column.
      r <- z %>% group_by(endpoint,bundle,model_family,landmark_days) %>%
        group_modify(function(cell,key) federated_transfer_cox_hr_cell(cell,p$column,p$type)) %>% ungroup()
      r$cohort <- cohort; r$predictor <- predictor; r$clock <- spec$clock; r$unit <- p$type
      rows[[length(rows)+1L]] <- r
    }
  }
  out <- bind_rows(rows)
  if(!nrow(out)) return(NULL)
  arrange(out,match(endpoint,names(FEDERATED_TRANSFER_ENDPOINTS)),model_family,
    match(cohort,names(cohorts)),
    match(predictor,names(FEDERATED_TRANSFER_COX_HR_PREDICTORS)),landmark_days)
}

# Forest of the HRs above for one bundle and selected analysis sets: landmarks on y within one row
# block per predictor, one column per endpoint, log-scale HR on x (shared), with HR (CI),
# P and patients/events printed at the right edge. Tables captured before cohorts
# existed (no `cohort` column) are drawn whole; score-only ones (no `predictor`) draw
# the score block alone.
plot_federated_transfer_cox_hr <- function(d, model_family=FEDERATED_TRANSFER_KM_FIGURE$model_family,
    cohort=names(FEDERATED_TRANSFER_COX_HR_MAIN_COHORTS), show_counts=TRUE, compact=FALSE) {
  d <- d[d$model_family==model_family & d$endpoint %in% names(FEDERATED_TRANSFER_ENDPOINTS),,drop=FALSE]
  if("cohort" %in% names(d)) d <- d[d$cohort %in% cohort,,drop=FALSE]
  if(!nrow(d)) return(NULL)
  if(!"predictor" %in% names(d)) d$predictor <- "score"
  if(!"hazard_ratio" %in% names(d)) d$hazard_ratio <- d$hazard_ratio_per_sd
  predictors <- FEDERATED_TRANSFER_COX_HR_PREDICTORS
  d <- d[d$predictor %in% names(predictors),,drop=FALSE]
  if(!nrow(d)) return(NULL)
  short <- FEDERATED_TRANSFER_ENDPOINTS_SHORT
  landmarks <- sort(unique(as.integer(d$landmark_days)))
  shown <- names(predictors)[names(predictors) %in% d$predictor]
  d <- mutate(d,endpoint_label=factor(unname(short[endpoint]),levels=unname(short)),
    predictor_label=factor(vapply(predictor,function(x) predictors[[x]]$label,character(1)),
      levels=vapply(predictors[shown],`[[`,character(1),"label")),
    landmark=factor(paste("Day",as.integer(landmark_days)),levels=rev(paste("Day",landmarks))),
    estimable=is.finite(hazard_ratio),
    # Two-sided Wald P, formatted like the KM log-rank labels.
    label=ifelse(estimable,sprintf("%.2f (%.2f–%.2f)\nP = %.2g · %s/%s",hazard_ratio,ci_lower,ci_upper,
      p_value,scales::comma(n),scales::comma(events)),sprintf("Not estimable\n%s/%s",scales::comma(n),scales::comma(events))))
  if(!show_counts) d$label <- ifelse(d$estimable,
    sprintf("%.2f (%.2f–%.2f)\nP = %.2g",d$hazard_ratio,d$ci_lower,d$ci_upper,d$p_value),
    "Not estimable")
  limits <- range(c(1,d$ci_lower,d$ci_upper),finite=TRUE)
  # In the manuscript, estimates sit below their intervals rather than
  # extending the statistical axis to make a large annotation gutter.
  span <- diff(log(limits))
  limits <- exp(log(limits)+c(-.08,if(compact) .10 else .9)*max(span,.2))
  d$row <- as.numeric(d$landmark)
  # Compact rows leave room below each landmark for its estimate text, so the facet strip's centre sits
  # on the last row. Place the predictor label midway between the landmark rows instead.
  y_limits <- c(-.25,length(landmarks)+.1)
  strip_vjust <- if(compact) (mean(seq_along(landmarks))-y_limits[1])/diff(y_limits) else .5
  model <- federated_transfer_model_label(model_family)
  colors <- vapply(shown,function(x) if(is.null(predictors[[x]]$color))
    unname(federated_transfer_colors(model)[[model]]) else predictors[[x]]$color,character(1))
  names(colors) <- levels(d$predictor_label)
  annotation <- if(compact) geom_text(aes(x=limits[2],y=row-.16,label=label),
    hjust=1,vjust=1,size=2.2,lineheight=.9,color="#52514e") else
    geom_text(aes(x=limits[2],label=label),hjust=1,size=2.2,lineheight=.9,color="#52514e")
  # Preserve the 10% reduction through the shared typography normalization.
  if(compact) annotation$figure_font_size <- FIGURE_FONT_SIZES[["body"]]*.9
  ggplot(d,if(compact) aes(hazard_ratio,row,color=predictor_label) else
    aes(hazard_ratio,landmark,color=predictor_label)) +
    geom_vline(xintercept=1,linetype="dashed",color="grey55",linewidth=.4) +
    geom_errorbar(aes(xmin=ci_lower,xmax=ci_upper),orientation="y",width=.2,linewidth=.6,na.rm=TRUE) +
    geom_point(size=2.4,na.rm=TRUE) +
    annotation +
    (if(compact) scale_y_continuous(breaks=seq_along(levels(d$landmark)),
      labels=levels(d$landmark),limits=y_limits,expand=expansion(0))) +
    scale_color_manual(values=colors,guide="none") +
    scale_x_log10(limits=limits,labels=scales::label_number(accuracy=.1),expand=expansion(0)) +
    facet_grid(predictor_label~endpoint_label,switch="y") +
    labs(x="Hazard ratio (95% CI; log scale)",y=NULL) +
    federated_transfer_theme() + theme(legend.position="none",strip.text.y.left=element_text(angle=0,vjust=strip_vjust))
}

# Supplementary figure: one forest per cohort (a-c), stacked, each row as tall as its
# predictor blocks need.
FEDERATED_TRANSFER_COX_HR_COHORTS_KEY <- "federated_05_transfer_no_dfci__cox_hr_cohorts"
manuscript_federated_transfer_cox_hr_cohorts <- function(cox_hr, model_family=FEDERATED_TRANSFER_KM_FIGURE$model_family,
    key=FEDERATED_TRANSFER_COX_HR_COHORTS_KEY,endpoints=manuscript_transfer_supplement_endpoints()) {
  if(is.null(cox_hr) || !nrow(cox_hr) || !"cohort" %in% names(cox_hr)) return(NULL)
  cox_hr <- cox_hr[cox_hr$endpoint %in% endpoints,,drop=FALSE]
  cohorts <- FEDERATED_TRANSFER_COX_HR_COHORTS[c("adt","adt_gleason","sequencing")]
  plots <- list(); titles <- character(); heights <- numeric(); legend <- character()
  model <- federated_transfer_model_label(model_family)
  for(cohort in names(cohorts)) {
    p <- plot_federated_transfer_cox_hr(cox_hr,model_family,cohort)
    if(is.null(p)) next
    i <- length(plots)+1L
    plots[[i]] <- p; titles[i] <- cohorts[[cohort]]$title
    heights[i] <- .8+1.15*length(unique(p$data$predictor))
    legend[i] <- paste0(letters[i],": ",cohorts[[cohort]]$title," (",if(cohorts[[cohort]]$clock=="adt") "ADT" else "sequencing"," clock); ",
      paste(vapply(cohorts[[cohort]]$predictors,function(x) sub("\n"," ",FEDERATED_TRANSFER_COX_HR_PREDICTORS[[x]]$label),
        character(1)),collapse=", "),".")
  }
  if(!length(plots)) return(NULL)
  spec <- list(key=key,width=max(10,3*length(unique(cox_hr$endpoint))),height=sum(heights),
    layout=matrix(seq_along(plots),ncol=1),titles=titles,
    row_heights=heights,shared_legend_panels=integer())
  data <- cox_hr[cox_hr$model_family==model_family & cox_hr$cohort %in% names(cohorts),,drop=FALSE]
  list(plot=manuscript_combine(plots,spec),spec=spec,data=data,panels=plots,legend=paste(c(
    paste0("Unpenalized univariable Cox models of time to each endpoint from each landmark for the transferred ",model,
      " score and clinical/somatic predictors, one model per predictor; every predictor in a cohort is fit in the same patients.",
      " Score per SD (standardized among the cohort's Dana-Farber patients at risk for each endpoint at each landmark),",
      " Gleason score per 1-point increase, TSG count = number of TP53/RB1/PTEN genes with any alteration (0-3), per additional altered gene.",
      " Cells with at least one event are estimated. 95% Wald CIs, log scale.",
      " Labels give HR (95% CI), the two-sided Wald P and patients/events."),legend),collapse=" "))
}


federated_transfer_km_pick <- function(d, endpoint=NULL, model_family, landmark_days, view=NULL) {
  keep <- d$model_family==model_family & d$landmark_days==landmark_days
  if(!is.null(endpoint)) keep <- keep & d$endpoint==endpoint
  if(!is.null(view)) keep <- keep & d$view==view
  d[keep,,drop=FALSE]
}

federated_transfer_km_colors <- function(levels)
  setNames(if(length(levels)==4L) c("#92c5de","#2166ac","#f4a582","#b2182b") else c("#2166ac","#b2182b"),levels)

# "A", "A and B", "A, B and C".
figure_and_list <- function(x) if(length(x)<=2L) paste(x,collapse=" and ") else
  paste(paste(head(x,-1L),collapse=", "),"and",tail(x,1L))

federated_transfer_model_label <- function(model_family)
  coalesce(unname(FEDERATED_TRANSFER_MODELS[model_family]),model_family)

plot_federated_transfer_km <- function(tables, view, endpoint, model_family, landmark, title=NULL, note=NULL) {
  v <- FEDERATED_TRANSFER_KM_VIEWS[[view]]
  curves <- federated_transfer_km_pick(tables$curves,endpoint,model_family,landmark,view)
  counts <- federated_transfer_km_pick(tables$summary,endpoint,model_family,landmark,view)
  if(!nrow(curves) || !nrow(counts)) return(NULL)
  if(is.null(title)) title <- paste0(FEDERATED_TRANSFER_ENDPOINTS[[endpoint]],": ",v$label)
  plot_km_curves(select(curves,stratum,time,survival,lower,upper),select(counts,stratum,n,events),
    counts$logrank_p[[1]],title,sprintf("the +%d-day %s landmark",as.integer(landmark),
      FEDERATED_TRANSFER_KM_CLOCKS[[v$clock]]),v$levels,note,federated_transfer_km_colors(v$levels),
    ci=length(v$levels)==2L,ylab=FEDERATED_TRANSFER_KM_YLAB[[endpoint]],
    legend_ncol=if(length(v$levels)==4L) 2 else 1,zoom_y=TRUE)
}

# Head-to-head: rows are endpoints; columns the score (ADT clock, all scored
# patients), Gleason (ADT clock, patients with Gleason) and TP53/RB1/PTEN
# (sequencing clock, sequenced patients). Each column is its own cohort.
plot_federated_transfer_km_grid <- function(tables, model_family, landmark) {
  cells <- list()
  endpoints <- intersect(names(FEDERATED_TRANSFER_ENDPOINTS),unique(tables$summary$endpoint[
    tables$summary$model_family==model_family & tables$summary$landmark_days==landmark]))
  for(endpoint in endpoints) for(view in c("score","gleason","trio")) {
    p <- plot_federated_transfer_km(tables,view,endpoint,model_family,landmark,
      title=paste0(FEDERATED_TRANSFER_ENDPOINTS[[endpoint]],": ",FEDERATED_TRANSFER_KM_VIEWS[[view]]$label))
    cells[[length(cells)+1]] <- if(is.null(p)) grid::nullGrob() else p
  }
  if(!any(vapply(cells,inherits,logical(1),"ggplot"))) return(NULL)
  cells <- lapply(cells,function(p) if(inherits(p,"ggplot")) figure_plot_grob(p) else p)
  gridExtra::arrangeGrob(grobs=cells,ncol=3,top=grid::textGrob(sprintf(
    "%s trained without Dana-Farber: Dana-Farber event-free survival from the +%d-day landmark",
    federated_transfer_model_label(model_family),as.integer(landmark)),gp=figure_text_gpar("title", fontface="bold")),
    bottom=grid::textGrob(paste(
      "Score: top vs bottom 20% of the transferred labs score (Dana-Farber cutpoints within each endpoint), ADT clock.",
      "Gleason ≤7 vs ≥8 (available before the landmark), ADT clock. TP53/RB1/PTEN: any alteration vs none, sequenced patients, sequencing clock.",
      sep="\n"),gp=figure_text_gpar("body")),padding=grid::unit(1,"lines"))
}

plot_federated_transfer_gradient <- function(tables, model_family, landmark, title=NULL, caption=NULL,
    stratifiers=c("score_quartile","gleason_group","trio_pattern")) {
  d <- federated_transfer_km_pick(tables$gradient,NULL,model_family,landmark)
  d <- d[d$stratifier %in% stratifiers,,drop=FALSE]
  if(any(d$clock!="sequencing"))
    stop("Transfer event-free gradient must use sequencing-landmark outcomes for every group.")
  d <- d[is.finite(d$event_free),,drop=FALSE]
  if(!nrow(d)) return(NULL)
  groups <- unlist(lapply(FEDERATED_TRANSFER_GRADIENT[stratifiers],`[[`,"levels"),use.names=FALSE)
  # Widen the dodge when more than three endpoints share a group.
  dodge_width <- if(length(unique(d$endpoint))>3L) .8 else .5
  labels <- vapply(FEDERATED_TRANSFER_GRADIENT[stratifiers],`[[`,character(1),"label")
  d <- mutate(d,group=factor(group,levels=unique(groups)),
    stratifier_label=factor(stratifier_label,levels=labels),
    endpoint_label=factor(FEDERATED_TRANSFER_ENDPOINTS[endpoint],levels=FEDERATED_TRANSFER_ENDPOINTS))
  dodge <- position_dodge(width=dodge_width)
  ggplot(d,aes(group,event_free,color=endpoint_label,group=endpoint_label)) +
    geom_line(data=function(x) x[x$stratifier!="trio_pattern",,drop=FALSE],
      position=dodge,linewidth=.6,alpha=.6) +
    geom_linerange(aes(ymin=lo,ymax=hi),position=dodge,linewidth=.7,na.rm=TRUE) +
    geom_point(position=dodge,size=2.4) +
    scale_color_manual(values=FEDERATED_TRANSFER_ENDPOINT_COLORS,name=NULL,drop=TRUE) +
    facet_grid(.~stratifier_label,scales="free_x",space="free_x") +
    labs(x=NULL,y=paste(federated_transfer_horizon_label(),"event-free probability"),
      title=title,caption=caption) +
    federated_transfer_theme()
}

# Probability of the endpoint by the horizon, 1 - KM event-free, so the interval
# bounds swap. Low vs high group per stratifier, all on the sequencing clock.
plot_federated_transfer_horizon_risk <- function(tables, model_family, landmark, endpoint="platinum",
                                                  score_stratifier="score_decile") {
  stopifnot(score_stratifier %in% c("score_decile", "score_extreme", "score_tertile", "score_half"))
  stratifiers <- c(score_stratifier, "gleason_group", "trio_group")
  d <- federated_transfer_km_pick(tables$gradient,endpoint,model_family,landmark)
  d <- d[d$stratifier %in% stratifiers,,drop=FALSE]
  if(any(d$clock!="sequencing"))
    stop("Transfer horizon probabilities must use sequencing-landmark outcomes for every group.")
  if(!nrow(d)) return(NULL)
  shown <- FEDERATED_TRANSFER_GRADIENT[stratifiers]
  expected <- bind_rows(lapply(names(shown),function(stratifier)
    tibble(stratifier=stratifier,group=shown[[stratifier]]$levels)))
  if(anyDuplicated(d[c("stratifier","group")]))
    stop("Duplicate transfer horizon probability group for one endpoint and model")
  # Keep both levels in every facet, including groups lacking enough follow-up
  # or patients. Never replace an unavailable KM estimate with a probability.
  d <- left_join(expected,d,by=c("stratifier","group")) %>% mutate(
    endpoint=coalesce(endpoint,.env$endpoint),model_family=coalesce(model_family,.env$model_family),
    landmark_days=coalesce(landmark_days,as.integer(.env$landmark)),clock=coalesce(clock,"sequencing"))
  groups <- unlist(lapply(shown,`[[`,"levels"),use.names=FALSE)
  # Facet strips name the stratifier, so the x-axis keeps only the level.
  display <- replace(groups,match(FEDERATED_TRANSFER_TRIO,groups),c("WT","≥1 MT"))
  display <- replace(display,match(FEDERATED_TRANSFER_GLEASON,groups),sub("^Gleason ","",FEDERATED_TRANSFER_GLEASON))
  labels <- vapply(shown,`[[`,character(1),"label")
  labels[["gleason_group"]] <- "Gleason Score"
  labels[["trio_group"]] <- "TSG Status"
  model_name <- sub("^Federated ","",federated_transfer_model_label(model_family))
  labels[[score_stratifier]] <- paste(model_name,"score")
  if(score_stratifier=="score_extreme") {
    # Bottom/top 20% of the score are its first and fifth quintiles.
    display <- replace(display,match(shown$score_extreme$levels,groups),c("Q1","Q5"))
    labels[["score_extreme"]] <- paste(model_name,"Quintiles")
  }
  if(score_stratifier=="score_half") {
    # Median split of the score: at or below vs above the median.
    display <- replace(display,match(shown$score_half$levels,groups),c("Bottom 50%","Top 50%"))
  }
  d <- mutate(d,tier=if_else(group %in% groups[c(FALSE,TRUE)],"high","low"),
    group=factor(group,levels=groups,labels=display),
    stratifier_label=factor(labels[stratifier],levels=labels),
    probability=1-event_free,
    probability_lo=if_else(is.finite(probability),1-hi,NA_real_),
    probability_hi=if_else(is.finite(probability),1-lo,NA_real_))
  ggplot(d,aes(group,probability,color=tier)) +
    geom_line(data=function(x) x %>% filter(is.finite(probability)) %>%
      group_by(stratifier_label) %>% filter(n()>1L) %>% ungroup(),
      aes(group=stratifier_label),color="grey75",linewidth=.6) +
    geom_linerange(aes(ymin=probability_lo,ymax=probability_hi),linewidth=.7,na.rm=TRUE) +
    geom_point(size=2.4,na.rm=TRUE) +
    geom_text(data=function(x) x %>% group_by(stratifier_label) %>%
      mutate(label_hjust=if_else(as.integer(droplevels(group))==1L,.15,.85)) %>%
      ungroup() %>% filter(!is.finite(probability)),
      aes(y=0,hjust=label_hjust,label=ifelse(is.na(n) | n==0,"No\npatients","Not\nestimable")),
      color="grey40",vjust=-.5,size=2.5,show.legend=FALSE) +
    scale_color_manual(values=c(low="#2166ac",high="#b2182b"),guide="none") +
    expand_limits(y=0) +
    facet_grid(.~stratifier_label,scales="free_x",space="free_x") +
    labs(x=NULL,y=paste(federated_transfer_horizon_label(),
      if(endpoint=="platinum") "platinum" else FEDERATED_TRANSFER_ENDPOINTS[[endpoint]],"probability")) +
    federated_transfer_theme()
}

FEDERATED_FAMILY_SLUGS <- c(elastic_net_cox="elasticnet",xgboost_cox="xgboost")
federated_transfer_family_slug <- function(model_family)
  if(model_family %in% names(FEDERATED_FAMILY_SLUGS)) FEDERATED_FAMILY_SLUGS[[model_family]] else
    gsub("[^a-z0-9]+","",tolower(model_family))

render_federated_transfer_km <- function(root, directory, dpi, overwrite) {
  km <- load_federated_transfer_km(directory)
  if(is.null(km) || !nrow(km)) return(invisible(NULL))
  tables <- federated_transfer_km_tables(km)
  for(name in names(FEDERATED_TRANSFER_KM_TABLES))
    write_federated_transfer_table(root,tables[[name]],FEDERATED_TRANSFER_KM_TABLES[[name]])
  cox_hr <- federated_transfer_cox_hr(km)
  if(!is.null(cox_hr) && nrow(cox_hr)) write_federated_transfer_table(root,cox_hr,FEDERATED_TRANSFER_COX_HR_TABLE)
  save <- function(p, stem, width, height)
    if(!is.null(p)) save_federated_panel(p,federated_output_path(root,stem,".pdf"),width,height,dpi,overwrite)
  cutoffs <- "Score cutpoints: Dana-Farber patients at risk for this endpoint at this landmark (not federated training cutoffs)."
  cells <- distinct(bind_rows(tables$summary,tables$gradient),model_family,landmark_days)
  for(i in seq_len(nrow(cells))) {
    family <- cells$model_family[[i]]; landmark <- cells$landmark_days[[i]]
    model <- federated_transfer_model_label(family)
    suffix <- sprintf("%s_landmark%d",federated_transfer_family_slug(family),as.integer(landmark))
    horizon <- federated_transfer_horizon_label()
    for(endpoint in names(FEDERATED_TRANSFER_ENDPOINTS)) {
      save(plot_federated_transfer_km(tables,"score_trio",endpoint,family,landmark,
          title=paste0(FEDERATED_TRANSFER_ENDPOINTS[[endpoint]],": ",model," score × TP53/RB1/PTEN"),
          note=paste(cutoffs,"Low/high score: at or below / above the median.",
            "Sequenced patients; landmark from the sequencing date.")),
        sprintf("transfer_km_score_trio_%s_%s",endpoint,suffix),9,7)
      save(plot_federated_transfer_km(tables,"score_decile",endpoint,family,landmark,
          title=paste0(FEDERATED_TRANSFER_ENDPOINTS[[endpoint]],": ",model," score, top vs bottom 10%"),
          note=paste(cutoffs,"ADT clock.")),
        sprintf("transfer_km_score_decile_%s_%s",endpoint,suffix),9,7)
    }
    n_endpoints <- length(unique(tables$summary$endpoint[tables$summary$model_family==family &
      tables$summary$landmark_days==landmark]))
    save(plot_federated_transfer_km_grid(tables,family,landmark),sprintf("transfer_km_grid_%s",suffix),
      16,max(15,5*n_endpoints))
    save(plot_federated_transfer_gradient(tables,family,landmark,
        title=sprintf("%s: observed %s event-free probability from the +%d-day landmark",model,horizon,as.integer(landmark)),
        caption=paste(cutoffs,"Kaplan-Meier estimates with 95% CIs; score quartiles, Gleason and six exclusive TP53/PTEN/RB1 alteration groups,",
          sprintf("all on the sequencing clock (sequenced patients). Missing points: no follow-up to %s.",
            sub("-year"," years",horizon)))),
      sprintf("transfer_km_gradient_%s",suffix),12,5.5)
  }
  invisible(tables)
}

# Figure 6: the frozen no-DFCI 1-year feature-set checklist from +180 days. Its items come
# from the federated export and its patients from 04; aggregate sidecars feed
# manuscript_federated_checklist.
FEDERATED_CHECKLIST_FIGURE <- list(model_family="predictive_checklist",landmark_days=180,
  horizon_days=365,config="both")
# Figure S1 draws the 5-year feature-set checklist beside the regular one.
FEDERATED_FEATURE_SET_FIGURE <- utils::modifyList(FEDERATED_CHECKLIST_FIGURE,list(horizon_days=1825))
FEDERATED_CHECKLIST_TABLES <- c(items="transfer_checklist_items_no_dfci",
  metrics="transfer_checklist_metrics_no_dfci",comparison="transfer_checklist_comparison_no_dfci",
  curves="transfer_checklist_km_curves_no_dfci",summary="transfer_checklist_km_summary_no_dfci")
FEDERATED_CHECKLIST_RULE <- "checklist"
# Figure 6 v2 KM tables (panel b population, sequencing clock).
FEDERATED_CHECKLIST_SEQ_KM_TABLES <- c(curves="transfer_checklist_km_curves_seq_no_dfci",
  summary="transfer_checklist_km_summary_seq_no_dfci")
FEDERATED_GUIDELINE_SEQ_KM_TABLES <- c(curves="transfer_checklist_km_curves_seq_guideline_no_dfci",
  summary="transfer_checklist_km_summary_seq_guideline_no_dfci")
# Supplement: the same figure at every landmark x horizon (04 writes both tables to checklist_grid/).
FEDERATED_CHECKLIST_GRID_DIR <- "checklist_grid"
FEDERATED_CHECKLIST_GRID <- tidyr::expand_grid(landmark_days=c(0L,180L),horizon_days=c(365L,1825L))
federated_checklist_cell <- function(landmark, horizon)
  utils::modifyList(FEDERATED_CHECKLIST_FIGURE,list(landmark_days=landmark,horizon_days=horizon))
federated_checklist_cell_suffix <- function(f) sprintf("_lm%d_h%d",as.integer(f$landmark_days),as.integer(f$horizon_days))
federated_checklist_grid_key <- function(f)
  paste0("federated_06_checklist_no_dfci",sub("^_","__",federated_checklist_cell_suffix(f)))
FEDERATED_CHECKLIST_RULES <- c(checklist="Checklist positive",gleason="Gleason ≥8",tsg="≥1 TSG altered")
# Generalized (guideline) version of the grid: the same checklists with item thresholds rounded to practical
# values (04 writes checklist_grid_guidelines/, with the rounded items beside the patient and comparison tables).
# Its table stems and figure keys carry "guideline"; the PDFs are copied to the generalized supplement folder.
# Checklist accuracy per endpoint in the full within-Dana-Farber ADT cohort (04 writes it beside the other
# checklist tables; older exports lack it and Figure 6 then keeps its three-panel top row).
FEDERATED_CHECKLIST_FULL_FILE <- "transfer_checklist_full_accuracy.csv"
FEDERATED_CHECKLIST_FULL_STEM <- "transfer_checklist_full_accuracy_no_dfci"
FEDERATED_GUIDELINE_FULL_STEM <- "transfer_checklist_full_accuracy_guideline_no_dfci"
FEDERATED_GUIDELINE_GRID_DIR <- "checklist_grid_guidelines"
FEDERATED_GUIDELINE_ITEMS_FILE <- "transfer_checklist_guideline_items.csv"
FEDERATED_GUIDELINE_TABLES <- c(items="transfer_checklist_items_guideline_no_dfci",
  comparison="transfer_checklist_comparison_guideline_no_dfci",
  curves="transfer_checklist_km_curves_guideline_no_dfci",summary="transfer_checklist_km_summary_guideline_no_dfci")

load_federated_checklist_patients <- function(directory, file=FEDERATED_CHECKLIST_PATIENTS_FILE, optional=FALSE) {
  path <- file.path(directory,file)
  if(!file.exists(path)) {
    if(optional) message("Federated checklist patients unavailable; missing: ",path)
    else warning("Federated checklist patients unavailable; missing: ",path)
    return(NULL)
  }
  d <- readr::read_csv(path,show_col_types=FALSE)
  needed <- c("endpoint","bundle","landmark_days","model_horizon_days","person_id","risk_score","flag",
    "duration_days","event")
  missing <- setdiff(needed,names(d))
  if(length(missing)) stop("Federated checklist patients are missing: ",paste(missing,collapse=", "))
  d <- filter(mutate(d,endpoint=tolower(endpoint)),endpoint %in% names(FEDERATED_TRANSFER_ENDPOINTS))
  if(any(!d$event %in% c(0,1)) || any(!is.finite(d$duration_days) | d$duration_days<0) || any(!d$flag %in% c(0,1)))
    stop("Invalid federated checklist patient rows in ",path)
  if(anyDuplicated(d[c("endpoint","landmark_days","model_horizon_days","person_id")]))
    stop("Duplicate endpoint/landmark/horizon/person_id rows in ",path)
  d
}

load_federated_checklist_comparison <- function(directory) {
  path <- file.path(directory,FEDERATED_CHECKLIST_COMPARISON_FILE)
  if(!file.exists(path)) {
    warning("Federated checklist comparison unavailable; missing: ",path)
    return(NULL)
  }
  d <- readr::read_csv(path,show_col_types=FALSE)
  needed <- c("endpoint","landmark_days","horizon_days","rule","n_patients","n_events","n_positive","auc","auc_lo","auc_hi",
    "delta_auc_vs_checklist","delta_auc_lo","delta_auc_hi")
  missing <- setdiff(needed,names(d))
  if(length(missing)) stop("Federated checklist comparison is missing: ",paste(missing,collapse=", "))
  if(any(!d$rule %in% names(FEDERATED_CHECKLIST_RULES))) stop("Unknown rule in ",path)
  filter(mutate(d,endpoint=tolower(endpoint)),endpoint %in% names(FEDERATED_TRANSFER_ENDPOINTS))
}

load_federated_checklist_full_accuracy <- function(directory) {
  path <- file.path(directory,FEDERATED_CHECKLIST_FULL_FILE)
  if(!file.exists(path)) return(NULL)
  d <- readr::read_csv(path,show_col_types=FALSE)
  needed <- c("endpoint","landmark_days","horizon_days","rule","n_patients","n_events","n_positive","auc","auc_lo","auc_hi")
  missing <- setdiff(needed,names(d))
  if(length(missing)) stop("Federated checklist full-cohort accuracy is missing: ",paste(missing,collapse=", "))
  filter(mutate(d,endpoint=tolower(endpoint)),endpoint %in% names(FEDERATED_TRANSFER_ENDPOINTS),
    rule==FEDERATED_CHECKLIST_RULE)
}

# The guideline checklist's items (thresholds already rounded by 04), in the layout of the exported items.
load_federated_guideline_items <- function(directory) {
  path <- file.path(directory,FEDERATED_GUIDELINE_ITEMS_FILE)
  if(!file.exists(path)) {
    warning("Federated guideline checklist items unavailable; missing: ",path)
    return(NULL)
  }
  d <- readr::read_csv(path,show_col_types=FALSE)
  needed <- c("landmark_days","horizon_days","config","position","feature","op","threshold_value","M","N")
  missing <- setdiff(needed,names(d))
  if(length(missing)) stop("Federated guideline checklist items are missing: ",paste(missing,collapse=", "))
  d <- dplyr::filter(d,config=="both")
  if(anyDuplicated(d[c("landmark_days","horizon_days","position")]))
    stop("Duplicate landmark/horizon/position rows in ",path)
  dplyr::mutate(d,display_item=federated_checklist_item_label(feature,op,threshold_value,
    federated_checklist_units(d)))
}

# KM curves and counts by checklist status for each endpoint, shaped like
# federated_transfer_km_tables so plot_federated_transfer_km can draw them.
federated_checklist_km_tables <- function(patients, f=FEDERATED_CHECKLIST_FIGURE, view="checklist") {
  v <- FEDERATED_TRANSFER_KM_VIEWS[[view]]
  d <- mutate(patients,checklist=v$levels[1L+flag])
  fits <- lapply(names(FEDERATED_TRANSFER_ENDPOINTS),function(endpoint) {
    fit <- federated_transfer_km_fit(d[d$endpoint==endpoint,,drop=FALSE],v$column,v$levels)
    tag <- function(x) bind_cols(tibble(endpoint=endpoint,model_family=f$model_family,
      landmark_days=f$landmark_days,view=view,clock=v$clock,.rows=nrow(x)),x)
    if(is.null(fit)) NULL else lapply(fit,tag)
  })
  list(curves=bind_rows(lapply(fits,`[[`,"curves")),summary=bind_rows(lapply(fits,`[[`,"counts")))
}

validate_federated_checklist_cell <- function(d, f, horizon_column, filename) {
  if(!nrow(d) || any(is.na(d$landmark_days) | d$landmark_days!=f$landmark_days) ||
     any(is.na(d[[horizon_column]]) | d[[horizon_column]]!=f$horizon_days))
    stop("Stale or mismatched ",filename,": expected landmark ",f$landmark_days,
      " and horizon ",f$horizon_days," days. Rerun 04_federated_transfer.ipynb, then 06_prep_figure_data.ipynb.")
}

# Empty tables are not written, so Figure 6 is skipped rather than half drawn.
# `grid` selects one cell of the checklist_grid/ tables; their stems then carry the cell.
write_federated_checklist_tables <- function(root, federated_path, directory, f=FEDERATED_CHECKLIST_FIGURE,
                                             grid=FALSE, guideline=FALSE) {
  suffix <- if(grid) federated_checklist_cell_suffix(f) else ""
  # The guideline version has no held-out training-site metrics: only its rounded items, and Dana-Farber rows.
  checklists <- if(guideline) NULL else load_federated_checklists(federated_path,"no_dfci")
  guideline_items <- if(guideline) load_federated_guideline_items(directory) else NULL
  patients <- load_federated_checklist_patients(directory)
  comparison <- load_federated_checklist_comparison(directory)
  if((if(guideline) is.null(guideline_items) else is.null(checklists)) || is.null(patients) || is.null(comparison))
    return(invisible(NULL))
  if(grid) {
    patients <- dplyr::filter(patients,landmark_days==f$landmark_days,model_horizon_days==f$horizon_days)
    comparison <- dplyr::filter(comparison,landmark_days==f$landmark_days,horizon_days==f$horizon_days)
    if(!nrow(patients) || !nrow(comparison)) {
      warning("No checklist transfer rows at landmark ",f$landmark_days,", horizon ",f$horizon_days)
      return(invisible(NULL))
    }
  }
  validate_federated_checklist_cell(patients,f,"model_horizon_days",FEDERATED_CHECKLIST_PATIENTS_FILE)
  validate_federated_checklist_cell(comparison,f,"horizon_days",FEDERATED_CHECKLIST_COMPARISON_FILE)
  cell <- function(d) dplyr::filter(d,landmark_days==f$landmark_days,horizon_days==f$horizon_days)
  items <- dplyr::arrange(dplyr::filter(cell(if(guideline) guideline_items else checklists$items),config==f$config),position)
  if(!nrow(items)) {
    warning("No federated no-DFCI checklist at landmark ",f$landmark_days,", horizon ",f$horizon_days)
    return(invisible(NULL))
  }
  if(nrow(items)!=items$N[1L]) stop("Federated Figure 6 checklist lists ",nrow(items)," items but N = ",items$N[1L])
  # Panel a prints the rule that assigns the groups in panels c-e.
  if(any(patients$flag!=(patients$risk_score>=items$M[1L])))
    stop("Patients in ",FEDERATED_CHECKLIST_PATIENTS_FILE," were not flagged by the exported ",
      items$M[1L],"-of-",items$N[1L]," checklist")
  tables <- c(list(items=items,metrics=if(guideline) NULL else cell(checklists$metrics),comparison=comparison),
    federated_checklist_km_tables(patients,f))
  stems <- if(guideline) FEDERATED_GUIDELINE_TABLES else FEDERATED_CHECKLIST_TABLES
  for(name in names(stems)) if(nrow(tables[[name]]))
    write_federated_transfer_table(root,tables[[name]],paste0(stems[[name]],suffix))
  # Figure 6 v2: KM by checklist status in the panel b population (sequencing clock).
  seq_patients <- if(grid) load_federated_checklist_patients(directory,FEDERATED_CHECKLIST_COMPARISON_PATIENTS_FILE,
    optional=TRUE) else NULL
  if(!is.null(seq_patients)) {
    seq_patients <- dplyr::filter(seq_patients,landmark_days==f$landmark_days,model_horizon_days==f$horizon_days)
    if(nrow(seq_patients)) {
      if(any(seq_patients$flag!=(seq_patients$risk_score>=items$M[1L])))
        stop("Patients in ",FEDERATED_CHECKLIST_COMPARISON_PATIENTS_FILE," were not flagged by the exported ",
          items$M[1L],"-of-",items$N[1L]," checklist")
      seq_km <- federated_checklist_km_tables(seq_patients,f,"checklist_seq")
      seq_stems <- if(guideline) FEDERATED_GUIDELINE_SEQ_KM_TABLES else FEDERATED_CHECKLIST_SEQ_KM_TABLES
      for(name in names(seq_stems)) if(nrow(seq_km[[name]]))
        write_federated_transfer_table(root,seq_km[[name]],paste0(seq_stems[[name]],suffix))
      tables$seq <- seq_km
    }
  }
  full <- load_federated_checklist_full_accuracy(directory)
  if(!is.null(full)) {
    full <- dplyr::filter(full,landmark_days==f$landmark_days,horizon_days==f$horizon_days)
    if(nrow(full)) {
      tables$full <- full
      write_federated_transfer_table(root,full,paste0(
        if(guideline) FEDERATED_GUIDELINE_FULL_STEM else FEDERATED_CHECKLIST_FULL_STEM,suffix))
    }
  }
  invisible(tables)
}

write_federated_checklist_grid_tables <- function(root, federated_path, directory) {
  grid_directory <- file.path(directory,FEDERATED_CHECKLIST_GRID_DIR)
  for(i in seq_len(nrow(FEDERATED_CHECKLIST_GRID)))
    write_federated_checklist_tables(root,federated_path,grid_directory,
      federated_checklist_cell(FEDERATED_CHECKLIST_GRID$landmark_days[i],FEDERATED_CHECKLIST_GRID$horizon_days[i]),
      grid=TRUE)
}

write_federated_checklist_guideline_tables <- function(root, federated_path, directory) {
  grid_directory <- file.path(directory,FEDERATED_GUIDELINE_GRID_DIR)
  for(i in seq_len(nrow(FEDERATED_CHECKLIST_GRID)))
    write_federated_checklist_tables(root,federated_path,grid_directory,
      federated_checklist_cell(FEDERATED_CHECKLIST_GRID$landmark_days[i],FEDERATED_CHECKLIST_GRID$horizon_days[i]),
      grid=TRUE,guideline=TRUE)
}

# Text lines of the Figure 6a card; `y` needs the panel height, so it is left to the caller.
# The card stops before the held-out block: accuracy is shown in its own panels (the guideline checklist has no
# training-site metrics at all). Pass guideline=FALSE to keep the block (standalone use).
federated_checklist_card_lines <- function(items, metrics, f=FEDERATED_CHECKLIST_FIGURE, guideline=TRUE) {
  full <- dplyr::filter(metrics,model=="checklist")
  cell <- data.frame(landmark_days=f$landmark_days,status=if(guideline || identical(full$status,"ok")) "ok" else "missing",
    reason=if(nrow(full)) paste("export status",full$status) else "No checklist exported",
    threshold=items$M[1L],n_items=nrow(items),n_test=if(nrow(full)) full$n[1L] else NA,
    n_events_test=if(nrow(full)) full$n_cases[1L] else NA)
  lines <- checklist_card_lines(cell,dplyr::transmute(items,item_order=position,name=display_item),
    metrics,round(f$horizon_days/365),FEDERATED_CHECKLIST_MODELS)
  if(guideline) {
    held_out <- grep("^Held-out test",lines$text)
    if(length(held_out)) lines <- lines[seq_len(held_out[1L]-1L),,drop=FALSE]
  }
  lines
}

# Each yes/no rule's horizon AUC (its IPCW balanced accuracy) as bars with 95% CIs: rule on x, one group per endpoint.
plot_federated_checklist_comparison <- function(comparison, f=FEDERATED_CHECKLIST_FIGURE) {
  order <- names(FEDERATED_TRANSFER_ENDPOINTS)
  strips <- comparison %>% distinct(endpoint,n_patients,n_events) %>% arrange(match(endpoint,order))
  labels <- setNames(sprintf("%s\nn = %s, %s events",FEDERATED_TRANSFER_ENDPOINTS_SHORT[strips$endpoint],
    scales::comma(strips$n_patients),scales::comma(strips$n_events)),strips$endpoint)
  d <- mutate(comparison,endpoint_label=factor(labels[endpoint],levels=labels),
    rule_label=factor(FEDERATED_CHECKLIST_RULES[rule],levels=FEDERATED_CHECKLIST_RULES))
  p <- ggplot(d,aes(rule_label,auc,fill=rule==FEDERATED_CHECKLIST_RULE)) +
    geom_col(width=.65,na.rm=TRUE) +
    geom_errorbar(aes(ymin=auc_lo,ymax=auc_hi),width=.22,linewidth=.5,na.rm=TRUE) +
    geom_hline(yintercept=.5,color="grey40",linetype="dotted",linewidth=.5) +
    scale_fill_manual(values=c(`TRUE`=FEDERATED_CHECKLIST_COLORS[["Checklist"]],`FALSE`="#9a9a96"),guide="none") +
    facet_grid(.~endpoint_label) +
    labs(x=NULL,y=paste(federated_transfer_horizon_label(f$horizon_days),"AUC")) +
    federated_transfer_theme() +
    theme(axis.text.x=element_text(angle=30,hjust=1))
  auc_break_axis(p)
}

# Aggregate KM curves and binned trajectories exported by the federated run
# (rhino_data_v3/figure_data): pooled across sites and within each site,
# no patient-level rows. Drawn with the local plotters so the panels match.
FEDERATED_FIGURE_DATA_FILES <- c(manifest="manifest.json",cohort_km="cohort_km.csv",
  km="lab_extreme_km.csv",km_summary="lab_extreme_summary.csv",
  trajectories="lab_trajectories.csv",trajectory_cohort="lab_trajectory_cohort.csv",
  within_km="within_site_lab_extreme_km.csv",within_km_summary="within_site_lab_extreme_summary.csv",
  within_trajectories="within_site_lab_trajectories.csv",
  within_trajectory_cohort="within_site_lab_trajectory_cohort.csv")
FEDERATED_FIGURE_DATA_COLUMNS <- list(
  cohort_km=c("landmark_days","time","n_risk","events","survival","lower","upper"),
  km=c("cutoff_scope","landmark_days","lab","stratum","time","survival","lower","upper"),
  km_summary=c("cutoff_scope","landmark_days","lab","status",
    "n_bottom","n_top","events_bottom","events_top","logrank_p"),
  trajectories=c("lab_name","scale","platinum_status","t_mid","n_patients","mean","ci_lower","ci_upper"),
  trajectory_cohort=c("lab_name","scale","platinum_status","n_patients"))
FEDERATED_FIGURE_LABS <- c("PSA","Testosterone")

# Schema v3 exports carry q_low/q_high and extreme_fraction; v2 exports were
# quintile-only (q20/q80), so their fraction is 0.2.
federated_km_summary_cutoffs <- function(d, fraction=NULL) {
  if(!all(c("q_low","q_high") %in% names(d))) {
    if(!all(c("q20","q80") %in% names(d)))
      stop("Federated KM summary needs q_low/q_high (or legacy q20/q80) cutoffs")
    d <- rename(d,q_low=q20,q_high=q80)
    fraction <- 0.2
  }
  if(!"extreme_fraction" %in% names(d)) d$extreme_fraction <- if(is.null(fraction)) NA_real_ else fraction
  d$extreme_fraction <- as.numeric(d$extreme_fraction)
  if(nrow(d) && anyNA(d$extreme_fraction)) stop("Federated KM summary has no extreme_fraction")
  d
}

load_federated_figure_data <- function(directory) {
  paths <- setNames(file.path(directory,FEDERATED_FIGURE_DATA_FILES),names(FEDERATED_FIGURE_DATA_FILES))
  if(!file.exists(paths[["manifest"]])) {
    warning("Federated KM/trajectory data unavailable; missing: ",paths[["manifest"]])
    return(NULL)
  }
  manifest <- jsonlite::read_json(paths[["manifest"]],simplifyVector=FALSE)
  fraction <- manifest$config$extreme_fraction
  read <- function(name) {
    kind <- sub("^within_","",name)
    needed <- c("scope","site_name",FEDERATED_FIGURE_DATA_COLUMNS[[kind]])
    if(!file.exists(paths[[name]])) {
      # An empty table with the expected columns: dependent panels are skipped.
      warning("Federated figure data unavailable; missing: ",paths[[name]])
      if(kind=="km_summary") needed <- c(needed,"q_low","q_high","extreme_fraction")
      return(as_tibble(setNames(rep(list(logical()),length(needed)),needed)))
    }
    d <- readr::read_csv(paths[[name]],show_col_types=FALSE,
      col_types=readr::cols(site_name=readr::col_character(),.default=readr::col_guess()))
    missing <- setdiff(needed,names(d))
    if(length(missing)) stop("Federated figure data ",basename(paths[[name]])," is missing: ",
      paste(missing,collapse=", "))
    if("analysis_label" %in% names(d)) d <- filter(d,tolower(analysis_label)=="adt")
    if("endpoint" %in% names(d)) d <- filter(d,tolower(endpoint)=="platinum")
    if(any(d$scope=="within_site" & is.na(d$site_name))) stop("Within-site figure data without a site name")
    if(kind=="km_summary") d <- federated_km_summary_cutoffs(d,fraction)
    d
  }
  tables <- lapply(setdiff(names(FEDERATED_FIGURE_DATA_FILES),"manifest"),read)
  names(tables) <- setdiff(names(FEDERATED_FIGURE_DATA_FILES),"manifest")
  join <- function(kind) bind_rows(tables[[kind]],tables[[paste0("within_",kind)]])
  config <- manifest$config
  list(config=list(pre_days=as.numeric(config$pre_days),post_days=as.numeric(config$post_days),
      bin_width=as.numeric(config$bin_width_days),min_bin_patients=as.numeric(config$min_bin_patients)),
    sites=as.character(unlist(manifest$sites)),site_stats=manifest$site_cohort_stats,
    cohort_km=tables$cohort_km,km=join("km"),km_summary=join("km_summary"),
    trajectories=join("trajectories"),trajectory_cohort=join("trajectory_cohort"))
}

# NULL site = the pooled (all-site) rows; never pool within-site rows here.
# The run-wide extreme percentage (one fraction per export).
federated_extreme_pct <- function(fig) {
  fraction <- unique(stats::na.omit(fig$km_summary$extreme_fraction))
  if(length(fraction)!=1L) fraction <- LAB_EXTREME_FRACTION
  round(100*fraction)
}

federated_figure_scope <- function(d, site=NULL) {
  if(is.null(site)) filter(d,scope=="pooled") else filter(d,scope=="within_site",site_name==site)
}
federated_figure_scope_label <- function(site=NULL)
  if(is.null(site)) "Federated (all sites)" else paste("Within site:",federated_site_label(site))

plot_federated_trajectory <- function(fig, lab, site=NULL, scale="log10p") {
  rows <- federated_figure_scope(fig$trajectories,site) %>%
    filter(lab_name==lab,.data$scale==.env$scale,n_patients>=fig$config$min_bin_patients,is.finite(mean))
  if(!nrow(rows)) return(NULL)
  binned <- transmute(rows,t_mid,mean,ci_lo=ci_lower,ci_hi=ci_upper,stratum=as.character(platinum_status))
  n <- federated_figure_scope(fig$trajectory_cohort,site) %>%
    filter(lab_name==lab,.data$scale==.env$scale) %>% pull(n_patients) %>% sum(na.rm=TRUE)
  plot_trajectory_ci(binned,lab,sprintf("%s trajectories by platinum status",lab),
    log_scale=scale=="log10p",log_label="log10(1 + ",pre_days=fig$config$pre_days,post_days=fig$config$post_days,
    bin_width=fig$config$bin_width,min_bin_patients=fig$config$min_bin_patients) +
    labs(subtitle=sprintf("%s · n=%s · %s scale",federated_figure_scope_label(site),
      scales::comma(n),scale))
}

# Within-site panels default to site-specific extreme cutoffs; the export also
# carries each site's patients split at the pooled cutoffs (cutoff_scope="pooled").
plot_federated_lab_km <- function(fig, lab, landmark, site=NULL,
                                  cutoff_scope=if(is.null(site)) "pooled" else "within_site") {
  pick <- function(d) federated_figure_scope(d,site) %>%
    filter(.data$lab==.env$lab,landmark_days==landmark,.data$cutoff_scope==.env$cutoff_scope)
  summary <- pick(fig$km_summary)
  curves <- pick(fig$km)
  if(nrow(summary)!=1L || !identical(summary$status,"ok") || !nrow(curves)) return(NULL)
  groups <- figure_extreme_labels(summary$extreme_fraction)
  pct <- round(100*summary$extreme_fraction)
  counts <- tibble(stratum=groups,n=c(summary$n_bottom,summary$n_top),
    events=c(summary$events_bottom,summary$events_top))
  note <- sprintf("%s. Pre-landmark mean; %s cutoffs: bottom %d%% at %.4g, top %d%% at %.4g (middle %d%% not shown). Shading: 95%% CI.",
    federated_figure_scope_label(site),if(cutoff_scope=="pooled") "pooled" else "site-specific",
    pct,summary$q_low,pct,summary$q_high,100-2L*pct)
  plot_km_curves(select(curves,stratum,time,survival,lower,upper),counts,summary$logrank_p,
    sprintf("%s bottom vs top %d%%: time to platinum",lab,pct),sprintf("the +%d-day treatment landmark",landmark),
    groups,note,zoom_y=TRUE)
}

plot_federated_cohort_km <- function(fig, site=NULL) {
  curves <- federated_figure_scope(fig$cohort_km,site)
  if(!nrow(curves)) return(NULL)
  curves <- mutate(curves,stratum=sprintf("Day %d landmark",as.integer(landmark_days)))
  counts <- curves %>% group_by(stratum) %>%
    summarise(n=n_risk[which.min(time)],events=sum(events),.groups="drop")
  plot_km_curves(select(curves,stratum,time,survival,lower,upper),counts,NA_real_,
    "Platinum-free survival by landmark","each treatment landmark",
    sprintf("Day %d landmark",c(0,180)),federated_figure_scope_label(site)) +
    labs(subtitle=NULL)
}

# Pooled univariable Cox results drawn as the local Figure 3 volcanoes, with the
# local display filters (finite estimates, |log HR| <= 4, CI ratio < 100).
federated_volcano_data <- function(federated_path) {
  d <- readr::read_csv(federated_path,show_col_types=FALSE)
  needed <- c("landmark_days","endpoint","lab_name","feature_stat","coef_feature",
    "ci_lower","ci_upper","p_value","q_value")
  missing <- setdiff(needed,names(d))
  if(length(missing)) stop("Federated univariable input is missing: ",paste(missing,collapse=", "))
  for(column in c("landmark_days","coef_feature","ci_lower","ci_upper","p_value","q_value"))
    d[[column]] <- suppressWarnings(as.numeric(d[[column]]))
  if("analysis_label" %in% names(d)) d <- filter(d,tolower(analysis_label)=="adt")
  d %>% filter(tolower(endpoint)=="platinum",landmark_days %in% c(0,180)) %>%
    mutate(raw_lab_name=lab_name,lab_name=federated_lab_label(lab_name)) %>%
    prepare_mean_univariable() %>%
    filter(is.finite(coef_feature),is.finite(p_value),is.finite(q_value),
      abs(coef_feature)<=4,is.finite(ci_upper/ci_lower),ci_upper/ci_lower<100)
}

render_federated_figure_data <- function(root, federated_path, figure_data_dir, dpi, overwrite) {
  manuscript <- getOption("compass.manuscript_capture")
  keep <- function(plot, stem) if(is.function(manuscript) && !is.null(plot)) manuscript(plot,stem)
  publish <- function(plot, stem, data, width, height) {
    if(is.null(plot)) return(invisible(FALSE))
    write_federated_transfer_table(root,data,stem)
    save_federated_panel(plot,federated_output_path(root,stem,".pdf"),width,height,dpi,overwrite)
  }
  volcano <- federated_volcano_data(federated_path)
  # Retain the delivered aggregate estimates, including rows excluded by the
  # volcano display filters, for downstream reporting of the analysis family.
  manuscript_capture_statistics("federated_03_univariable",list(
    univariable_source=readr::read_csv(federated_path,show_col_types=FALSE)))
  for(lm in c(0,180)) {
    sub <- filter(volcano,landmark_days==lm)
    if(!nrow(sub)) { warning("No federated univariable rows at landmark ",lm); next }
    p <- plot_volcano_panel(sub,if(lm>0) sprintf("+%d days",lm) else "0 days")
    publish(p,paste0("federated_volcano_landmark",lm),sub,9,7)
    keep(p,paste0("fed3_volcano_landmark",lm))
  }
  fig <- load_federated_figure_data(figure_data_dir)
  if(is.null(fig)) return(invisible(NULL))
  publish(plot_federated_cohort_km(fig),"federated_cohort_km",
    federated_figure_scope(fig$cohort_km),8,6.5)
  for(lab in FEDERATED_FIGURE_LABS) {
    slug <- figure_slug(lab)
    # Pooled panels only; site-specific (_by_site) figures are not rendered.
    rows <- filter(fig$trajectories,lab_name==lab,scale=="log10p")
    p <- plot_federated_trajectory(fig,lab)
    publish(p,paste0("federated_trajectory_",slug),filter(rows,scope=="pooled"),9.5,5.5)
    keep(p,paste0("fed3_trajectory_",slug))
    for(lm in c(0,180)) {
      stem <- sprintf("federated_km_quintile_%s_landmark%d",slug,lm)
      curves <- filter(fig$km,lab==.env$lab,landmark_days==lm)
      p <- plot_federated_lab_km(fig,lab,lm)
      publish(p,stem,filter(curves,scope=="pooled"),8,6.5)
      if(lm==manuscript_dfci_km_landmark) keep(p,sprintf("fed3_km_quintile_%s_landmark%d",slug,lm))
    }
  }
  if(nrow(fig$km_summary)) write_federated_transfer_table(root,fig$km_summary,"federated_km_quintile_summary")
  invisible(fig)
}

# Federated feature-set supplement: the adjust-only refits delivered under
# feature_set_models/, where missingness flags and observation counts are
# adjusters and cannot enter a score or checklist. Mirrors
# FEDERATED_FEATURE_SET_FILES in prepare_figure_data.py.
FEDERATED_FEATURE_SET_ROOT <- "feature_set_models"
FEDERATED_FEATURE_SET_PARTS <- c(elastic_net="federated_cox",xgboost="federated_xgboost",
  checklist="predictive_checklists")

# rhino_data_v3 delivers only the adjust-only checklist, directly under
# <variant>/predictive_checklists/; it is used when feature_set_models/ has none.
# Mirrors federated_feature_set_file() in prepare_figure_data.py.
federated_feature_set_file <- function(federated_path,part,file,variant="pooled") {
  marker <- FEDERATED_MULTIVARIABLE_VARIANTS[[variant]]$marker
  path <- file.path(dirname(federated_path),FEDERATED_FEATURE_SET_ROOT,marker,FEDERATED_FEATURE_SET_PARTS[[part]],file)
  if(part!="checklist") return(path)
  v3 <- file.path(dirname(federated_path),marker,FEDERATED_FEATURE_SET_PARTS[[part]],file)
  ifelse(!file.exists(path) & file.exists(v3),v3,path)
}

federated_feature_set_inputs <- function(federated_path) c(
  vapply(c("elastic_net","xgboost"),function(family) federated_feature_set_file(federated_path,family,
    FEDERATED_MULTIVARIABLE[[family]]$files[["metrics"]]),character(1),USE.NAMES=FALSE),
  unlist(lapply(c("pooled","no_dfci"),function(variant)
    federated_feature_set_file(federated_path,"checklist",unname(FEDERATED_CHECKLIST_FILES),variant))))

# Shaped like federated_regular_checklist_files, so an absent file reads as unavailable.
federated_feature_set_checklist_files <- function(federated_path,variant="pooled")
  lapply(FEDERATED_CHECKLIST_FILES,function(file) {
    path <- federated_feature_set_file(federated_path,"checklist",file,variant)
    path[file.exists(path)]
  })

render_federated_supplement <- function(data_root, fig_root, federated_path,
                                                dpi = 200, overwrite = FALSE,
                                                transfer_no_dfci_dir = NULL, figure_data_dir = NULL) {
  # Validates the pooled univariable export; the forests drawn from it are retired.
  d <- load_federated_forest(federated_path)
  # Arm root; each output is routed to its section by federated_output_path().
  root <- figure_arm_root(fig_root, "ADT")
  dir.create(root, recursive = TRUE, showWarnings = FALSE)
  for(variant in names(FEDERATED_MULTIVARIABLE_VARIANTS)) for(family in names(FEDERATED_MULTIVARIABLE))
    render_federated_multivariable(root,federated_path,family,dpi,overwrite,variant)
  # Supplementary Figure S5: the four-site models with adjustment terms (tables only).
  for(family in names(FEDERATED_MULTIVARIABLE))
    render_federated_multivariable(root,federated_path,family,dpi,overwrite,"pooled",adjustment="with")
  for(variant in names(FEDERATED_MULTIVARIABLE_VARIANTS))
    render_federated_deephit_performance(root,federated_path,dpi,overwrite,variant)
  # The four-site checklists; the no-DFCI refits appear in the transfer supplement.
  render_federated_checklist_cards(root,federated_path,dpi,overwrite)
  if (!is.null(figure_data_dir))
    render_federated_figure_data(root, federated_path, figure_data_dir, dpi, overwrite)
  if (!is.null(transfer_no_dfci_dir)) {
    no_dfci <- render_federated_transfer(root, transfer_no_dfci_dir, dpi, overwrite)
    if (!is.null(no_dfci)) {
      render_federated_transfer_clinical(root, transfer_no_dfci_dir, dpi, overwrite)
      render_federated_transfer_km(root, transfer_no_dfci_dir, dpi, overwrite)
      write_federated_checklist_tables(root, federated_path, transfer_no_dfci_dir)
      write_federated_checklist_grid_tables(root, federated_path, transfer_no_dfci_dir)
      write_federated_checklist_guideline_tables(root, federated_path, transfer_no_dfci_dir)
    }
  }
  invisible(d)
}

# ============================================================================
# ---- manuscript figures ----------------------------------------------------
# ============================================================================
# Manuscript exports are additional views of the original statistics/plots.
# Mean-feature q-values are prepared before display filtering; never refit
# models or serialize patient-bearing ggplot objects here.
manuscript_dfci_volcano_ylim <- c(-.2,36)
manuscript_dfci_landmark_headers <- c("+0 days","+180 days")
manuscript_dfci_km_landmark <- 180
manuscript_km_y_label <- "Platinum-free\nprobability"
manuscript_multivariable_legend_height <- .14
MANUSCRIPT_COHORT_MEMBERS <- c("figure1a_consort","figure1b_km","figure1c_span",
  "figure1c_dx_to_tx","figure1c_time_to_platinum")
MANUSCRIPT_COHORT_TITLES <- c("Cohort selection","Platinum-free survival","Lab record span",
  "Diagnosis to ADT","ADT to platinum")
manuscript_specs <- function() {
  spec <- function(key, members, height, layout, titles, row_heights=NULL,
                   shared_legend_panels=integer(),width=7.2) list(key=key, members=members,
    width=width, height=height, layout=layout, titles=titles,
    row_heights=row_heights, shared_legend_panels=shared_legend_panels)
  c(list(
    # Panels a-e only: the data-availability and federated site-count panels are not part of the figure.
    spec("01_cohort_overview", MANUSCRIPT_COHORT_MEMBERS, 9,
      rbind(c(1,1,2,2),c(1,1,3,3),c(4,4,5,5)),
      MANUSCRIPT_COHORT_TITLES, width=FIGURE_MANUSCRIPT_WIDTH)),
    # Figure 2 per cohort; cohort details remain in the sidecar legend.
    lapply(names(FIGURE2_COHORTS),function(variant) spec(paste0("02_llm_nepc_avpc__",variant),
      figure2v3_stems(variant), 8*1.05, rbind(1:2,3:4),
      c("Subtype: chart-review agreement","Subtype classification metrics","NEPC/AVPC proxy subtypes","Platinum enrichment"), width=FIGURE_MANUSCRIPT_WIDTH)),
    list(
    # Federated Figure 3: the local Figure 3 layout drawn from pooled federated results.
    spec("federated_03_univariable", c(paste0("fed3_volcano_landmark",c(0,180)),
      "fed3_trajectory_psa",paste0("fed3_km_quintile_psa_landmark",manuscript_dfci_km_landmark),
      "fed3_trajectory_testosterone",paste0("fed3_km_quintile_testosterone_landmark",manuscript_dfci_km_landmark)), 11.03*.95,
      rbind(c(1,1,1,2,2,2),rep(7,6),c(3,3,3,4,4,4),c(5,5,5,6,6,6)),
      c("Day 0","Day 180","PSA trajectory","PSA: extreme quintiles",
        "Testosterone trajectory","Testosterone: extreme quintiles"),
      # Volcano row (a, b) 10% taller than the trajectory/KM rows, which keep their 10.7-in-figure size.
      row_heights=c(1.65,.32,1.5,1.5), shared_legend_panels=1:2, width=FIGURE_MANUSCRIPT_WIDTH)))
}

# Keys sharing the Figure 3 layout and restyling (manuscript_univariable_restyle).
MANUSCRIPT_UNIVARIABLE_KEYS <- "federated_03_univariable"

# Reading guide for the mean-only, risk-oriented association panels.
hr_direction_grob <- function(fontsize=FIGURE_FONT_SIZES[["axis_title"]], col="#52514e") {
  gp <- figure_text_gpar("body", fontsize=fontsize,col=col)
  line <- grid::gpar(col=col,fill=col,lwd=.8)
  y <- grid::unit(.68,"npc"); tick <- grid::unit(3,"pt")
  grid::gTree(name="hr_direction",children=grid::gList(
    grid::segmentsGrob(.22,y,.78,y,arrow=grid::arrow(length=grid::unit(4,"pt"),type="closed"),gp=line),
    grid::segmentsGrob(.22,y-tick,.22,y+tick,gp=line),
    grid::textGrob("1",.22,y+tick+grid::unit(1,"pt"),vjust=0,gp=gp),
    grid::textGrob("Larger association with platinum hazard in the labeled direction",.5,
      y-tick-grid::unit(2,"pt"),hjust=.5,vjust=1,gp=gp)))
}

# Federated Figure 5 with (no_d=FALSE) or without the sequenced-with-Gleason
# panel; later panel letters shift by one without it.
manuscript_transfer_caption <- function(no_d=FALSE,km_panels=TRUE) {
  settings <- manuscript_transfer_settings()
  caption <- function(...) paste(c(...),collapse="\n\n")
  clinical <- if(no_d) "(b,c)" else "(b-d)"
  km <- if(no_d) c("d","e","f") else c("e","f","g")
  gradient <- if(no_d) "g" else "h"
  seq_panels <- if(no_d) paste0("c and ",gradient) else paste0("c, d, and ",gradient)
  caption(
    paste0(if(no_d) "Federated Figure 5 (without the sequenced-with-Gleason panel). " else "Federated Figure 5. ",
      "External validation at Dana-Farber of federated platinum models trained without Dana-Farber, alone and combined with Gleason score and TP53/RB1/PTEN status, and time-to-event risk separation by the transferred score."),
    paste0("Elastic-Net Cox and XGBoost survival models trained for platinum treatment on Fred Hutch, Johns Hopkins, and Memorial Sloan Kettering data were applied unchanged to the Dana-Farber ADT cohort and evaluated against three local endpoints: platinum treatment (the training endpoint), aggressive-variant prostate cancer (AVPC), and neuroendocrine prostate cancer (NEPC). (a) Mean time-dependent area under the receiver-operating-characteristic curve, AUC(t), of the full laboratory models at ",paste(settings$landmarks,collapse=", ")," days after ADT initiation. ",
      clinical," The same full laboratory models compared with unpenalized Cox models fitted locally at Dana-Farber on clinical covariates alone and on the transferred score plus the same covariates other than age (combined models), among patients with a Gleason score available before the landmark (b) and patients with tumor sequencing, with landmarks measured from the sequencing date (c)",
      if(no_d) "" else ", and sequenced patients who also had a Gleason score (d)",
      ". The clinical covariates were Gleason score and age (b) or any alteration (mutation, deletion, amplification, or structural variant) in TP53, RB1, and PTEN and age (c)",
      if(no_d) "" else ", or all of these (d)",
      "; because the transferred full models already include age, the combined models added only Gleason score (b) or the TP53, RB1, and PTEN indicators (c)",
      if(no_d) "" else ", or both (d)",
      if(settings$layout=="interval") ". Horizontal model comparisons are directly labeled; color identifies landmark. Clinical only includes age, while combined models add the clinical covariates without age. In " else ". Circles denote the transferred models, diamonds the local clinical Cox models, and triangles the combined models. In ",
      if(no_d) "a-c" else "a-d",", ",figure_mean_auc_note()," Dotted lines mark 0.5, and column strips give the day-",min(settings$landmarks)," patients and events for each endpoint. ",
      if(km_panels) sprintf("(%s-%s) Kaplan-Meier platinum-free (%s), AVPC-free (%s), and NEPC-free (%s) survival from the 180-day landmark after ADT initiation comparing the top and bottom 10%% of the transferred XGBoost score; the middle 80%% is omitted, shading denotes pointwise 95%% confidence intervals, P values are from log-rank tests, and the vertical axes are truncated below 1. ",
        km[1],km[3],km[1],km[2],km[3]) else "",
      if(km_panels) sprintf("(%s) Kaplan-Meier %s event-free probability (95%% confidence interval) from 180 days after the sequencing date in sequenced patients for each endpoint by transferred XGBoost score quartile, Gleason group (≤7 vs. ≥8), and six mutually exclusive TP53, PTEN, and RB1 alteration groups: none (WT), TP53 only (TP53), PTEN only (PTEN), RB1 only (RB1), any two (2 MT), or all three (3 MT).",gradient,federated_transfer_horizon_label()) else ""),
    paste0("No Dana-Farber patient contributed to federated model training, so every endpoint, including platinum, is out of sample. Mean AUC(t) is the inverse-probability-of-censoring-weighted cumulative/dynamic AUC averaged over 1, 2, 3, and 5 years after the landmark, with censoring estimated in the evaluated Dana-Farber patients; horizons without an observed event or later follow-up were omitted. ",
      if(km_panels) sprintf("Score groups in %s-%s use cutpoints computed among the Dana-Farber patients at risk for each endpoint at the landmark; they are not federated training cutoffs. Panels %s-%s use the ADT-initiation clock; all groups in %s use the sequencing-date clock from day 180 (sequenced patients). ",km[1],gradient,km[1],km[3],gradient) else "",
      if(km_panels) "Elastic-Net versions, the 0-day landmark, score × TP53/RB1/PTEN Kaplan-Meier curves, and head-to-head Kaplan-Meier grids are provided as supplementary figures. " else "",
      "The local and combined Cox models were fitted on the Dana-Farber patients they were evaluated on and were scored with stratified 5-fold cross-validated (out-of-fold) predictions; in the combined models, the transferred score was standardized within the evaluated patients. Gleason scores were used only if available before the landmark. ",
      sprintf("For %s, the transferred models were rescored on laboratory values before the sequencing date plus the landmark, outcomes were measured from that point, the sequencing date was the report date of the tumor sequencing test reported closest to ADT initiation, and age was age at sequencing. ",if(km_panels) seq_panels else "c"),
      "Patients/events in panel a were 2,267/182 at day 0 and 2,197/158 at day 180 for platinum; 2,237/197 and 2,165/171 for AVPC; and 2,231/50 and 2,172/41 for NEPC. ADT, androgen-deprivation therapy; AUC(t), time-dependent area under the receiver-operating-characteristic curve."),
    figure_adjustment_terms_note("Supplementary Figure 5"))
}

# Federated Figure 5 variant: XGBoost only, with the 5-year platinum panel.
manuscript_transfer_xgboost_caption <- function(extreme_percent=10L) {
  settings <- manuscript_transfer_settings()
  caption <- paste(c(
    "Federated Figure 5. External validation at Dana-Farber of a federated XGBoost platinum model trained without Dana-Farber, with time-to-event risk separation and 5-year platinum probability by the transferred score, Gleason score, and tumor suppressor gene status.",
    paste0("An XGBoost survival model trained for platinum treatment on Fred Hutch, Johns Hopkins, and Memorial Sloan Kettering data was applied unchanged to the Dana-Farber ADT cohort and evaluated against three local endpoints: platinum treatment (the training endpoint), aggressive-variant prostate cancer (AVPC), and neuroendocrine prostate cancer (NEPC). (a) Mean time-dependent area under the receiver-operating-characteristic curve, AUC(t), of the full laboratory model at ",paste(settings$landmarks,collapse=", ")," days after ADT initiation. Bars show AUC(t) at each landmark. ",figure_mean_auc_note()," Dotted lines mark 0.5, and column strips give the day-",min(settings$landmarks)," patients and events for each endpoint. ",
      "(b-d) Kaplan-Meier platinum-free (b), AVPC-free (c), and NEPC-free (d) survival from the 180-day landmark after ADT initiation comparing the top and bottom 10% of the transferred XGBoost score; the middle 80% is omitted, shading denotes pointwise 95% confidence intervals, P values are from log-rank tests, and the vertical axes are truncated below 1. ",
      "(e) Probability of platinum treatment within 5 years (1 minus the Kaplan-Meier platinum-free probability, with 95% confidence intervals) from 180 days after the sequencing date in sequenced patients, by the top and bottom 10% of the transferred XGBoost score, Gleason group (≤7 vs. ≥8), and tumor suppressor gene status (no alteration vs. any mutation, deletion, amplification, or structural variant in TP53, RB1, or PTEN). Groups without an estimable probability or patients are labeled accordingly."),
    paste0("No Dana-Farber patient contributed to federated model training, so every endpoint, including platinum, is out of sample. Mean AUC(t) is the inverse-probability-of-censoring-weighted cumulative/dynamic AUC averaged over 1, 2, 3, and 5 years after the landmark, with censoring estimated in the evaluated Dana-Farber patients; horizons without an observed event or later follow-up were omitted. ",
      "Score groups use cutpoints computed among the Dana-Farber patients at risk for each endpoint at the landmark, and among sequenced patients in e; they are not federated training cutoffs. Panels b-d use the ADT-initiation clock; all groups in e use the sequencing-date clock from day 180. ",
      "For e, the transferred model was rescored on laboratory values before the sequencing date plus the landmark, outcomes were measured from that point, the sequencing date was the report date of the tumor sequencing test reported closest to ADT initiation, Gleason scores were used only if available before the landmark, and competing risks were not modeled. ",
      "Elastic-Net versions, the 0-day landmark, score × TP53/RB1/PTEN Kaplan-Meier curves, and head-to-head Kaplan-Meier grids are provided as supplementary figures. ",
      figure_adjustment_terms_note("Supplementary Figure 5")," ",
      "Patients/events in panel a were 2,267/182 at day 0 and 2,197/158 at day 180 for platinum; 2,237/197 and 2,165/171 for AVPC; and 2,231/50 and 2,172/41 for NEPC. ADT, androgen-deprivation therapy; AUC(t), time-dependent area under the receiver-operating-characteristic curve.")),
    collapse="\n\n")
  if (extreme_percent == 20L) {
    caption <- gsub("middle 80%", "middle 60%", gsub("10%", "20%", caption, fixed=TRUE), fixed=TRUE)
    # The probability panels label the score extremes as quintiles and TSG status as WT vs >=1 MT.
    caption <- sub("by the top and bottom 20% of the transferred XGBoost score, Gleason group (≤7 vs. ≥8), and tumor suppressor gene status (no alteration vs. any",
      "by the first (Q1) and fifth (Q5) quintiles of the transferred XGBoost score, Gleason score (≤7 vs. ≥8), and tumor suppressor gene (TSG) status (WT, no alteration, vs. ≥1 MT, any",
      caption, fixed=TRUE)
  }
  caption
}

# Main Figure 5: the manuscript caption (v3 manuscript, 12-02-2026, tracked
# changes accepted); the manuscript is the source of truth. 2026-12-16: panel a
# shows XGBoost only (the three-model bars moved to Supplementary Figure 6) and
# prints each mean AUC(t) above its bar; mirror the first sentences in the manuscript.
manuscript_transfer_main_caption <- function() paste0(
  "Figure 5. Transfer of platinum-trained federated models to DFCI. (a) Mean AUC(t) with 95% CIs of the federated XGBoost model at ADT days 0 and 180 for platinum, NEPC tier 1, NEPC tiers 1–2, NEPC tiers 1–3, and AVPC. The dynamic DeepHit and Elastic-Net Cox models are compared in Supplementary Figure 6. (b–h) also use the XGBoost score. (b–d) Platinum-free, NEPC tiers 1–3-free, and AVPC-free Kaplan–Meier curves from ADT day 180 for the bottom and top score quintiles, with pointwise 95% CIs and log-rank tests. (e) Separate univariable Cox HRs with 95% Wald CIs and two-sided Wald P values for the score per SD in the full scored ADT risk set, Gleason score per point in the Gleason-available ADT cohort, and number of altered TP53/RB1/PTEN genes per gene in the sequencing cohort. The TSG clock starts at sequencing report date plus landmark, whereas score and Gleason use ADT landmarks. (f–h) Corresponding five-year event probabilities (1 − KM survival) from sequencing report date +180 days, stratified by the bottom and top score quintiles (Q1 vs Q5), Gleason ≤7/≥8, or no/any TSG alteration, with 95% CIs. The transferred score is recomputed from laboratory inputs available before each relevant landmark. ",
  figure_adjustment_terms_note("Supplementary Figure 5"))

# Supplementary Figure 6: Figure 5a for all three transferred federated models.
manuscript_transfer_model_comparison_caption <- function() paste(c(
  "Supplementary Figure 6. Transfer of the three platinum-trained federated models to DFCI.",
  paste("Mean AUC(t) with 95% CIs of the federated XGBoost, dynamic DeepHit and Elastic-Net Cox models, trained for platinum treatment on Fred Hutch, Johns Hopkins, and Memorial Sloan Kettering data and applied unchanged to Dana-Farber patients,",
    "at ADT days 0 and 180 for platinum, NEPC tier 1, NEPC tiers 1–2, NEPC tiers 1–3, and AVPC. The dotted line marks 0.5.",
    "The XGBoost bars repeat Figure 5a. Each score is recomputed from laboratory inputs available before each landmark.",
    figure_adjustment_terms_note("Supplementary Figure 5",deephit=TRUE)),
  "ADT, androgen-deprivation therapy; AUC(t), time-dependent area under the receiver-operating-characteristic curve; AVPC, aggressive-variant prostate cancer; CI, confidence interval; NEPC, neuroendocrine prostate cancer."),
  collapse="\n\n")

# Retired Cox hazard-ratio cohort supplement (was Supplementary Figure 9; not in the render plan).
# Its caption keeps the old number.
manuscript_transfer_cox_hr_cohorts_caption <- function() paste(c(
  "Supplementary Figure 9. Cox hazard ratios of the transferred federated XGBoost score, Gleason score, and the number of altered tumor suppressor genes across Dana-Farber landmark cohorts.",
  paste("An XGBoost survival model trained for platinum treatment on Fred Hutch, Johns Hopkins, and Memorial Sloan Kettering data was applied unchanged to Dana-Farber patients.",
    "Points and bars denote hazard ratios and 95% Wald confidence intervals on a logarithmic scale from unpenalized univariable Cox proportional-hazards models of time to platinum treatment, AVPC, and NEPC from the 0- and 180-day landmarks, one model per predictor; the dashed line marks a hazard ratio of 1, and labels give the hazard ratio (95% confidence interval) and the two-sided Wald P value; cohort counts remain in the source tables. Within each cohort, every predictor was fit in the same patients.",
    "(a) ADT landmark cohort: all patients at risk at each landmark after ADT initiation; transferred score.",
    "(b) ADT landmark cohort with Gleason score: patients with a Gleason score before the landmark; transferred score and Gleason score.",
    "(c) Sequencing cohort: sequenced patients with known TP53, RB1, and PTEN status, with landmarks measured from the sequencing date; transferred score and TSG count."),
  paste("The score is expressed per standard deviation, standardized among each cohort's Dana-Farber patients at risk for each endpoint at each landmark; Gleason score is a continuous covariate per 1-point increase; TSG count is the number of TP53, RB1, and PTEN genes with any mutation, deletion, amplification, or structural variant (0–3), per additional altered gene, in patients with known status for all three genes.",
    "On the sequencing clock, the transferred model was rescored on laboratory values before the sequencing date plus the landmark, outcomes were measured from that point, and the sequencing date was the report date of the tumor sequencing test reported closest to ADT initiation.",
    "Cells were estimated whenever at least one event was observed, so estimates with few events have wide confidence intervals; cells without events, without predictor variation, or whose model could not be fit are labeled not estimable, and competing risks were not modeled.",
    "ADT, androgen-deprivation therapy; AVPC, aggressive-variant prostate cancer; NEPC, neuroendocrine prostate cancer; TSG, tumor suppressor gene.")),
  collapse="\n\n")

manuscript_checklist_caption <- function(f=FEDERATED_CHECKLIST_FIGURE) {
  caption <- manuscript_checklist_caption_text()
  if(identical(as.integer(c(f$landmark_days,f$horizon_days)),as.integer(c(180,365)))) return(caption)
  years <- as.integer(round(f$horizon_days/365)); unit <- if(years==1L) "year" else "years"
  caption <- sub("Federated Figure 6. A federated 1-year platinum checklist from 180 days after ADT initiation,",
    sprintf("Federated checklist transfer supplement. A federated %d-year platinum checklist from %d days after ADT initiation,",
      years,as.integer(f$landmark_days)),caption,fixed=TRUE)
  caption <- gsub("within 1 year",sprintf("within %d %s",years,unit),caption,fixed=TRUE)
  caption <- gsub("at 1 year,",sprintf("at %d %s,",years,unit),caption,fixed=TRUE)
  caption <- gsub("1-year",sprintf("%d-year",years),caption,fixed=TRUE)
  caption <- gsub("180-day",sprintf("%d-day",as.integer(f$landmark_days)),caption,fixed=TRUE)
  gsub("180 days",sprintf("%d days",as.integer(f$landmark_days)),caption,fixed=TRUE)
}

# Guideline version of a grid caption: same text, with the rounded-threshold description in place of the metrics clause.
manuscript_guideline_caption <- function(f=FEDERATED_CHECKLIST_FIGURE) {
  caption <- manuscript_checklist_caption(f)
  caption <- sub("^Federated Figure 6\\.|^Federated checklist transfer supplement\\.",
    "Generalized federated checklist transfer supplement.",caption)
  caption <- sub("Items and threshold of a unit-weight","Items of a unit-weight",caption,fixed=TRUE)
  sub("items are checked. ",
    paste0("items are checked, with item thresholds rounded for use in practice (below 1 to the nearest quarter, single digits to the nearest ",
      "whole number, tens to the nearest 5, hundreds to the nearest 10, thousands to the nearest 100, and so on); item selection ",
      "and the M-of-N rule are those of the exact checklist. "),caption,fixed=TRUE)
}

manuscript_checklist_caption_text <- function() paste(c(
  "Federated Figure 6. A federated 1-year platinum checklist from 180 days after ADT initiation, trained without Dana-Farber and validated at Dana-Farber.",
  paste0("(a) Items and threshold of a unit-weight M-of-N predictive checklist (feature-set refit: missingness indicators and observation counts adjusted the fit but cannot be items) trained for 1-year platinum treatment from the 180-day landmark on Fred Hutch, Johns Hopkins, and Memorial Sloan Kettering data; patients are checklist positive when at least M of the N items are checked. ",
    "(b) Accuracy at Dana-Farber of three yes/no rules for platinum treatment, aggressive-variant prostate cancer (AVPC), and neuroendocrine prostate cancer (NEPC) within 1 year: checklist positive, Gleason ≥8, and any alteration in a tumor suppressor gene (TSG; mutation, deletion, amplification, or structural variant in TP53, RB1, or PTEN). Accuracy is the inverse-probability-of-censoring-weighted AUC at 1 year, which for a yes/no rule equals balanced accuracy. All three rules are evaluated on the same sequenced patients with a Gleason score, from 180 days after the sequencing date. Bars show accuracy grouped by predicted event, with the rule on the x axis; error bars denote 95% bootstrap confidence intervals over patients, resampled within event status (events and censored separately), dotted lines mark 0.5, and group labels give patients and events. ",
    "(c-e) Kaplan-Meier platinum-free (c), AVPC-free (d), and NEPC-free (e) survival at Dana-Farber from the 180-day landmark after ADT initiation by checklist status; shading denotes pointwise 95% confidence intervals, P values are from log-rank tests, and the vertical axes are truncated below 1."),
  paste0("No Dana-Farber patient contributed to checklist training, so every endpoint, including platinum, is out of sample. The checklist and its threshold were applied unchanged. Panels c-e use the ADT-initiation clock. ",
    "For b, the checklist was rescored on laboratory values before the sequencing date plus the landmark, outcomes were measured from that point, the sequencing date was the report date of the tumor sequencing test reported closest to ADT initiation, and Gleason scores were used only if available before the landmark. ",
    "ADT, androgen-deprivation therapy; AUC, area under the receiver-operating-characteristic curve.")),
  collapse="\n\n")

manuscript_figure2_caption <- function(variant) {
  cohort <- c(lm0="the DFCI analysis cohort (every patient in the longitudinal analysis dataset, the same patients evaluated in the federated transfer)")[[variant]]
  paste(c(
    paste0("Figure 2. Large language model classification of neuroendocrine and aggressive-variant prostate cancer proxies: ",
      FIGURE2_COHORTS[[variant]]," cohort."),
    paste0("The cohort is ",cohort,", restricted to patients with a large language model (LLM) subtype label; the header gives its size. ",
      "(a) Confusion matrix comparing LLM subtype labels (prostate adenocarcinoma [PRAD], aggressive-variant prostate cancer [AVPC], and neuroendocrine prostate cancer [NEPC]) on the x axis with manual chart-review annotations on the y axis, among chart-reviewed patients in this cohort. ",
      "(b) One-vs-rest accuracy, precision, recall, and specificity for each subtype in the chart-reviewed set. ",
      "(c) Distribution of PRAD, AVPC, and NEPC subtypes within platinum-positive and platinum-negative groups; platinum-positive means any dated platinum treatment in the record. ",
      "(d) Observed platinum-positive fraction for aggressive subtypes, defined as AVPC or NEPC, versus PRAD; error bars denote 95% Wilson confidence intervals. The displayed odds ratio and two-sided Fisher exact-test P value compare the aggressive and PRAD groups."),
    "Patients without a resolved subtype label were excluded from panels c and d; panel counts are given in each panel note. OR, odds ratio."),
    collapse="\n\n")
}

# Appended to Figure 2 and transfer captions in the w_avpc_adj subtype-label variant;
# the fixed caption text above describes the default label set.
MANUSCRIPT_AVPC_ADJ_NOTE <- paste(
  "Alternative label set (w_avpc_adj): large language model subtype predictions use primary_label_with_avpc_adjacent,",
  "so AVPC-adjacent is shown as its own predicted class between PRAD and AVPC and is counted as aggressive in the platinum-enrichment contrast;",
  "chart review has no adjacent class, so its precision and recall are not defined.",
  "Federated transfer panels add the AVPC + adjacent endpoint (AVPC or AVPC-adjacent) after AVPC.",
  "Panel letters follow the rendered panel order and may differ from the default lettering above.")
manuscript_captions <- function() {
  captions <- manuscript_captions_default()
  if (exists("subtype_with_adjacent", mode = "function") && subtype_with_adjacent()) {
    affected <- grepl("^(02_llm|federated_0[56])", names(captions))
    captions[affected] <- paste(captions[affected], MANUSCRIPT_AVPC_ADJ_NOTE, sep = "\n\n")
  }
  captions
}

manuscript_captions_default <- function() {
  caption <- function(...) paste(c(...),collapse="\n\n")
  cells <- lapply(seq_len(nrow(FEDERATED_CHECKLIST_GRID)),function(i) federated_checklist_cell(
    FEDERATED_CHECKLIST_GRID$landmark_days[i],FEDERATED_CHECKLIST_GRID$horizon_days[i]))
  grid_captions <- setNames(vapply(cells,function(f)
      manuscript_checklist_subset_caption(manuscript_checklist_caption(f),"Checklist grid"),character(1)),
    vapply(cells,federated_checklist_grid_key,character(1)))
  c(
    `01_cohort_overview`=caption(
      "Figure 1. Cohort assembly, follow-up, and platinum treatment after androgen-deprivation therapy.",
      "(a) Cumulative selection of the PROFILE prostate cancer cohort, from patients identified by International Classification of Diseases codes through the final DFCI analysis cohort. (b) Kaplan-Meier estimate of platinum-free survival from androgen-deprivation therapy (ADT) initiation among patients at risk at ADT initiation (follow-up beyond day 0; censored at death or last contact, whichever came first, and at 10 years); shading denotes the pointwise 95% confidence interval. (c) Distribution of each patient's laboratory-record span. (d) Distribution of time from prostate cancer diagnosis to ADT initiation, displayed through the 99th percentile. (e) Distribution of time from ADT initiation to platinum treatment among patients who received platinum.",
      "Each panel header gives the number of patients it displays: panel b shows the platinum risk set at ADT initiation, panels c and d the DFCI analysis cohort, and panel e the platinum-treated patients in panel b. ADT, androgen-deprivation therapy; PARPi, poly(ADP-ribose) polymerase inhibitor; PSA, prostate-specific antigen."),
    `02_llm_nepc_avpc__lm0`=manuscript_figure2_caption("lm0"),
    `03_cohort_sensitivity_supplement`=caption(
      "Figure 3. Supplementary cohort-size, endpoint-incidence, and laboratory-association sensitivity analyses within Dana-Farber.",
      "Patients eligible at the 180-day androgen-deprivation therapy (ADT) landmark are shown across the full ADT cohort, cohorts excluding prior castration, metastatic cohorts defined from ADT treatment intent, and metastatic cohorts defined by the large language model (LLM). (a) Observed platinum and neuroendocrine prostate cancer (NEPC) event fractions during follow-up with 95% Wilson confidence intervals. (b) Pale bars show eligible patients and solid bars show observed events; labels give events/patients. Blue denotes platinum and orange denotes NEPC in a and b; an asterisk denotes fewer than 25 events. (c) Hazard ratios per standard-deviation change, on a log scale, with 95% confidence intervals for the mean, minimum, maximum, and last value through the landmark of PSA (higher) and testosterone (lower, so that hazard ratios above 1 indicate greater platinum hazard with lower testosterone). The dashed line at 1 marks the null; filled points indicate Benjamini-Hochberg q < 0.05.",
      "Cohort definitions overlap. Event fractions are observed proportions rather than censoring-adjusted cumulative incidence estimates. Change-from-baseline and observation-count features are excluded from c. 'No prior castrate' denotes the source no-previous-castration restriction. CI, confidence interval; PSA, prostate-specific antigen; SD, standard deviation."),
    # The federated manuscript set is numbered separately (federated_figure<N>).
    federated_03_univariable=caption(
      "Federated Figure 3. Pooled univariable laboratory associations with platinum treatment and longitudinal PSA and testosterone patterns across four sites.",
      "Results pool the Dana-Farber, Fred Hutch, Johns Hopkins, and Memorial Sloan Kettering (MSK) ADT cohorts. (a,b) Federated univariable Cox associations at ADT initiation (a) and 180 days (b). Only pre-landmark mean laboratory features are shown. The horizontal axis gives the hazard ratio per standard deviation on a logarithmic scale in the observed risk-associated direction; labels specify higher or lower values. The solid vertical line marks HR = 1. For negative coefficients, hazard ratios and confidence limits are reciprocated (with limits reversed), corresponding to a one-SD decrease in the modeled feature, not a reciprocal transformation of the laboratory value. The vertical axis gives -log10(q), capped at 30 with triangles for larger values. The dotted line marks q = 0.05. Benjamini-Hochberg adjustment is recalculated separately at each landmark across all available valid mean-feature tests before height, effect-size or CI display exclusions. Original two-sided P values are unchanged, and original q values are retained in the data table. Colors identify laboratory categories. Direction is chosen from the observed coefficient and does not establish causality or a clinical cutpoint. Counts of displayed significant means and the testing-family size accompany each panel in the data legend. (c,e) Pooled mean log10(1 + x)-transformed PSA (c) and testosterone (e) trajectories by subsequent platinum status; points and shading denote the mean and 95% confidence interval, and only bins containing at least 10 patients per stratum are shown. The dotted vertical line denotes ADT initiation. (d,f) Pooled Kaplan-Meier platinum-free survival from the 180-day landmark comparing the bottom and top 20% of the pre-landmark mean PSA (d) or testosterone (f) distribution, with cutoffs computed across all four sites. The middle 60% is omitted, equal values remain together, shading denotes pointwise 95% confidence intervals, and P values are from log-rank tests. Because platinum treatment is rare, the vertical axis is truncated below 1 to show separation between curves.",
      "Panels a and b display features with finite estimates, absolute log hazard ratios of at most 4, and confidence-interval upper-to-lower ratios below 100; mean-feature q values were calculated before these display exclusions. Panels c-f were drawn from aggregate site exports (binned means and Kaplan-Meier curves) without patient-level data. Cohorts included 22,140 patients (665 platinum events) at day 0 and 21,215 (565) at day 180; by site at day 0, Dana-Farber contributed 5,855 (230 events), Fred Hutch 3,275 (90), Johns Hopkins 3,070 (35), and MSK 9,940 (310). The trajectory analyses include 22,035 patients for PSA and 17,935 for testosterone. Site counts are rounded to the nearest 5 for disclosure control, and Kaplan-Meier follow-up is grouped into 30-day intervals. Cutoffs, group sizes, events, and log-rank P values for d and f are reported in federated_km_quintile_summary.csv. ADT, androgen-deprivation therapy; CBC, complete blood count; CMP, comprehensive metabolic panel; LFT, liver-function test; PSA, prostate-specific antigen; SD, standard deviation."),
    federated_04_multivariable=caption(
      "Federated Figure 4. Federated multivariable laboratory models for prediction of platinum treatment.",
      figure_adjustment_terms_note("Supplementary Figure 5",deephit=TRUE),
      "Error bars on mean AUC(t) show 95% confidence intervals supplied with the federated held-out test metrics; bars without a supplied interval are marked CI unavailable.",
      "(a) Held-out test mean time-dependent area under the receiver-operating-characteristic curve, AUC(t), at 0 and 180 days after ADT initiation for Elastic-Net Cox and XGBoost survival models trained on all four sites and an age-only Cox baseline (hatched). When available, the dynamic DeepHit arm is also shown in a. Error bars denote 95% confidence intervals. The dotted horizontal line marks 0.5. (b) Nonzero Elastic-Net Cox coefficients of the four-site model at each landmark, with up to 15 coefficients of largest absolute value displayed. Coefficients are plotted as hazard ratios (exponentiated coefficients) on a logarithmic axis centered at 1: ratios above 1 indicate higher platinum hazard and ratios below 1 lower hazard, conditional on the other selected features. Androgen-axis features are in bold in b and c. (c) XGBoost split-gain feature importance of the four-site model at each landmark, with up to 15 positive-gain features displayed. Colors in b and c identify laboratory categories.",
      "Models were trained on pooled Dana-Farber, Fred Hutch, Johns Hopkins, and Memorial Sloan Kettering data; test-set sample sizes/events were 4,429/133 at day 0 and 4,245/113 at day 180. Performance values are from held-out test sets rather than training or tuning cross-validation. Age, body height, identifiers, observation counts and missingness indicators are excluded before ranking features in b and c. Elastic-Net coefficients are signed log hazard-ratio coefficients. XGBoost gains are unsigned measures of split improvement and are not signed effects or SHAP values. When shown, dynamic DeepHit has no age-only baseline or feature-level coefficients; its held-out metrics use the same horizon grid. ADT, androgen-deprivation therapy; AUC(t), time-dependent area under the receiver-operating-characteristic curve; SHAP, Shapley additive explanations."),
    federated_04_multivariable__full_features=caption(
      "Supplementary Figure 5. Federated elastic-net Cox and XGBoost models with adjustment terms at inference.",
      "The primary elastic-net Cox and XGBoost models (Figures 4–6) drop the adjustment terms (the number of observations of each laboratory value and the missing-value indicators) at inference, so predictions use the laboratory features and age alone. This figure shows the same four-site models with the adjustment terms kept at inference. The dynamic DeepHit model was not refit without adjustment terms; its bars repeat Figure 4.",
      "Error bars on mean AUC(t) show 95% confidence intervals supplied with the federated held-out test metrics; bars without a supplied interval are marked CI unavailable.",
      "(a) Held-out test mean AUC(t) for platinum at 0 and 180 days after ADT initiation for the models with adjustment terms, the age-only baselines (hatched) and dynamic DeepHit. The dotted line marks 0.5. (b) Up to 20 nonzero Elastic-Net Cox coefficients per landmark, ranked by absolute value. (c) Up to 20 positive XGBoost split gains per landmark. Panels b and c exclude age and include the observation-count (n obs.) and missing-value indicator terms. Colors identify feature categories.",
      "Models pool four sites (Dana-Farber, Fred Hutch, Johns Hopkins and MSK). Coefficients are signed log hazard ratios; gains measure split improvement and do not encode direction. Held-out test metrics, not training or tuning cross-validation. ADT, androgen-deprivation therapy; AUC(t), time-dependent area under the receiver-operating-characteristic curve."),
    federated_05_transfer_no_dfci__top_bottom_20_all_endpoints=manuscript_transfer_main_caption(),
    federated_05_transfer_no_dfci__clinical_alternate=caption(
      "Figure 5 (alternative). Transfer of COMPASS to Dana-Farber and incremental discrimination beyond clinical and genomic predictors.",
      "(a) Mean time-dependent AUC at ADT days 0 and 180 for platinum initiation, NEPC tiers 1, 1–2 and 1–3, and AVPC. XGBoost was trained to predict platinum initiation at three other sites and applied unchanged. (b–d) Kaplan–Meier curves from ADT day 180 for the bottom and top score quintiles with pointwise 95% confidence intervals and log-rank tests.",
      "(e, f) Mean AUC(t) for COMPASS, a baseline Cox model and that model plus COMPASS in the same patients within each endpoint and landmark. The baseline uses age and available Gleason score at ADT initiation or 180 days later (e), or age and the number of altered TP53, RB1 and PTEN genes at the sequencing report closest to ADT initiation or 180 days later (f). Scores use measurements before each landmark. Counts show events/patients. The local models were cross-validated at Dana-Farber separately for each endpoint.",
      "(g) Paired change in mean AUC(t) after adding COMPASS to each baseline. Positive values favour the combined model. Error bars show 95% confidence intervals. The same event-stratified bootstrap samples were used across models within each comparison. Cells below the event threshold are marked n/e.",
      figure_adjustment_terms_note("Supplementary Figure 5")),
    federated_05_transfer_no_dfci__clinical_companion=caption(
      "Supplementary Figure S9 (companion to alternative Figure 5). Risk stratification and paired comparisons at Dana-Farber.",
      "(a) Separate univariable Cox hazard ratios with 95% Wald intervals and two-sided P values for COMPASS per SD in the full scored cohort, Gleason score per point among patients with a recorded score and TP53/RB1/PTEN alteration count per gene in sequenced patients. Landmarks are relative to ADT initiation for COMPASS and Gleason score and to the sequencing report for gene count.",
      "(b–d) Five-year event probabilities (1 − Kaplan–Meier survival) from 180 days after the sequencing report by score quintile (Q1 vs Q5), Gleason score (≤7 vs ≥8) and tumour suppressor gene (TSG) status (none vs any altered), with 95% confidence intervals. COMPASS was recalculated at this landmark.",
      "(e, f) Paired differences in mean AUC(t) among patients with available Gleason scores (e) or sequencing (f). Baseline and combined Cox models were cross-validated by endpoint at Dana-Farber. Combined adds the frozen XGBoost score to the baseline. Positive differences favour the first model. Bars show paired 95% bootstrap intervals. Cells below the event threshold are marked n/e."),
    federated_05_transfer_no_dfci__cox_hr_cohorts=manuscript_transfer_cox_hr_cohorts_caption(),
    federated_05_transfer_no_dfci__model_comparison=manuscript_transfer_model_comparison_caption(),
    federated_05_transfer_no_dfci__no_d=manuscript_transfer_caption(no_d=TRUE,km_panels=FALSE),
    federated_06_checklist_no_dfci=manuscript_figure6_caption(),
    grid_captions
  )
}

# Checklist captions for the main Figure 5 endpoint subsets (accuracy for MANUSCRIPT_TRANSFER_AUC_ENDPOINTS,
# KM for MANUSCRIPT_TRANSFER_KM_ENDPOINTS), used by the unnumbered checklist alternatives.
manuscript_checklist_subset_caption <- function(caption, what="Checklist") {
  relabel <- c(
    "for platinum treatment, aggressive-variant prostate cancer (AVPC), and neuroendocrine prostate cancer (NEPC) within"=
      "for platinum treatment, neuroendocrine prostate cancer (NEPC) at three nested evidence tiers (t1; t1–t2; t1–t3), and aggressive-variant prostate cancer (AVPC) within",
    "(c-e) Kaplan-Meier platinum-free (c), AVPC-free (d), and NEPC-free (e) survival"=
      "(c-e) Kaplan-Meier platinum-free (c), NEPC (t1–t3)-free (d), and AVPC-free (e) survival")
  for(old in names(relabel)) {
    hits <- lengths(regmatches(caption,gregexpr(old,caption,fixed=TRUE)))
    if(hits!=1L) stop(what," caption: expected one '",old,"' in the checklist caption, found ",hits)
    caption <- sub(old,relabel[[old]],caption,fixed=TRUE)
  }
  caption
}

# Legacy checklist composite (no longer a numbered supplement): the generalized 180-day, 5-year checklist.
manuscript_figure6_caption <- function()
  manuscript_checklist_subset_caption(
    sub("^Generalized federated checklist transfer supplement\\.","Generalized federated checklist transfer.",
      manuscript_guideline_caption(federated_checklist_cell(180L,1825L))),
    "Checklist transfer")

# Captions go to captions/ inside each figure's manuscript folder under the arm root.
manuscript_write_captions <- function(root,keys=names(manuscript_captions()),capture=NULL) {
  captions <- manuscript_captions()
  unknown <- setdiff(keys,names(captions))
  if(length(unknown)) stop("No manuscript caption defined for: ",paste(unknown,collapse=", "))
  paths <- character()
  for(key in keys) {
    caption_root <- file.path(manuscript_folder(root,key),"captions")
    caption_root <- figure_arm_data_path(caption_root)
    dir.create(caption_root,recursive=TRUE,showWarnings=FALSE)
    # The cohort sensitivity supplement shares Figure 3's number in its own folder.
    # Other variants keep their existing numbered captions.
    name <- if(key=="03_cohort_sensitivity_supplement") "figure3_supplement" else
      paste0(if(startsWith(key,"federated_")) "federated_figure" else "figure",
        as.integer(sub("^(federated_)?0*([0-9]+)_.*$","\\2",key)),
        if(grepl("__",key,fixed=TRUE)) paste0("_",sub("^.*?__","",key,perl=TRUE)))
    for(extension in c("md","txt")) {
      path <- file.path(caption_root,paste0(name,".",extension))
      writeLines(captions[[key]],path,useBytes=TRUE)
      paths <- c(paths,path)
      if(is.function(capture)) capture(path)
    }
  }
  invisible(paths)
}

manuscript_theme <- function() ggplot2::theme(
  text=ggplot2::element_text(color="#222222"),
  plot.title=ggplot2::element_text(margin=ggplot2::margin(b=5)),
  plot.subtitle=ggplot2::element_text(margin=ggplot2::margin(b=4)),
  axis.text=ggplot2::element_text(color="#222222"),
  legend.text=ggplot2::element_text(margin=ggplot2::margin(l=2,r=4)),
  legend.position="bottom",
  legend.justification="center",legend.box.just="center",
  legend.key.size=grid::unit(9,"pt"),legend.spacing.x=grid::unit(3,"pt"),
  legend.key.width=grid::unit(9,"pt"),legend.key.height=grid::unit(9,"pt"),
  legend.margin=ggplot2::margin(0,0,0,0),legend.box.margin=ggplot2::margin(0,0,0,0),
  panel.spacing=grid::unit(6,"pt"),plot.title.position="plot",
  plot.margin=ggplot2::margin(5,12,5,5)) + figure_font_theme()

manuscript_style <- function(p, title=NULL, tag=NULL) {
  if(!inherits(p,"ggplot")) return(p)
  # Clone layers: ggproto layers are references also held by the individual plot.
  p$layers <- lapply(p$layers,function(layer) {
    copy <- ggplot2::ggproto(NULL,layer)
    if(inherits(layer$geom,"GeomPoint") && !is.null(layer$aes_params$size) &&
       !isTRUE(layer$figure_preserve_point_size))
      copy$aes_params$size <- min(1.8,layer$aes_params$size)
    copy
  })
  # Panel descriptions belong in the legend; only letter tags remain above panels.
  result <- p + ggplot2::labs(title=NULL,tag=if(is.null(tag)) NULL else tolower(tag),caption=NULL) + manuscript_theme()
  for(field in c("axis.text","axis.text.x","axis.text.y","axis.title.x","axis.title.y"))
    if(inherits(p$theme[[field]],"element_blank") ||
       (startsWith(field,"axis.text.") && inherits(p$theme$axis.text,"element_blank")))
      result$theme[[field]] <- ggplot2::element_blank()
  figure_style_plot(result)
}

manuscript_grob <- function(p,width,height,legend_size=NULL) {
  path <- tempfile(fileext=".png")
  figure_measure_device(path,width,height)
  on.exit({grDevices::dev.off();unlink(path)})
  if(inherits(p,"ggplot")) figure_plot_grob(p,legend_size=legend_size) else figure_style_grob(p)
}

manuscript_transfer_strip_label <- function(x) {
  x <- gsub("Platinum (training endpoint)","Platinum\n(training)",x,fixed=TRUE)
  gsub("AVPC + adjacent","AVPC +\nadjacent",x,fixed=TRUE)
}

manuscript_combine <- function(plots,spec,shared_legend=FALSE,tag_offset=0L) {
  legends <- list(); grobs <- list()
  inline_legend_panels <- if(is.null(spec$shared_legend_panels)) integer() else
    spec$shared_legend_panels
  for(i in seq_along(plots)) {
    p <- manuscript_style(plots[[i]],spec$titles[i],
      if(length(plots)>1) letters[i+tag_offset] else NULL)
    if(startsWith(spec$key,"federated_05_transfer") && inherits(p,"ggplot") &&
       !identical(spec$key,"federated_05_transfer_no_dfci__no_d") && !(i %in% spec$km_panels)) {
      for(scale in p$scales$scales) if(is.character(scale$labels) && any(grepl("(n=",scale$labels,fixed=TRUE))) {
        replacement <- scale$clone()
        replacement$labels <- sub(" \\(n=.*$","",scale$labels)
        p <- suppressMessages(p + replacement)
      }
    }
    if(startsWith(spec$key,"federated_05_transfer") && inherits(p,"ggplot"))
      p <- p + ggplot2::theme(plot.margin=if(i %in% spec$km_panels)
        ggplot2::margin(2,2,2,2) else ggplot2::margin(2,12,2,3),
        panel.spacing=grid::unit(3,"pt"),legend.box.spacing=grid::unit(2,"pt"))
    if(startsWith(spec$key,"federated_05_transfer") && inherits(p,"ggplot")) {
      # Wrap long headers without altering the endpoint labels in source data.
      facet <- p$facet
      p$facet <- ggplot2::ggproto(NULL,facet)
      p$facet$params$labeller <- ggplot2::labeller(endpoint_label=manuscript_transfer_strip_label)
    }
    if(identical(spec$key,"federated_05_transfer_no_dfci__no_d") && inherits(p,"ggplot"))
      p <- p + ggplot2::theme(strip.text.x=ggplot2::element_text(
        margin=ggplot2::margin(t=4,b=8)),strip.switch.pad.grid=grid::unit(4,"pt"),
        panel.spacing.x=grid::unit(14,"pt"))
    if(spec$key %in% MANUSCRIPT_UNIVARIABLE_KEYS && i<=2) p <- p + ggplot2::theme(
      plot.subtitle=ggplot2::element_text(size=FIGURE_FONT_SIZES[["subtitle"]],face="bold",hjust=.5,
        margin=ggplot2::margin(b=2)),
      plot.margin=ggplot2::margin(4,1,4,1))
    if(inherits(p,"ggplot")) {
      if(shared_legend || i %in% inline_legend_panels) {
        g <- manuscript_grob(p,spec$width,spec$height)
        boxes <- Filter(function(x) inherits(x,"gtable"),g$grobs[grepl("^guide-box",g$layout$name)])
        if(!length(legends) && length(boxes)) legends <- boxes[1]
        p <- p + ggplot2::theme(legend.position="none")
      }
      # Counts and long explanatory subtitles are retained in the sidecar legend.
      if(startsWith(spec$key,"04_"))
        p <- p + ggplot2::labs(subtitle=NULL)
    }
    cells <- which(spec$layout==i,arr.ind=TRUE)
    row_heights <- if(is.null(spec$row_heights)) rep(1,nrow(spec$layout)) else spec$row_heights
    grobs[[i]] <- manuscript_grob(p,spec$width*length(unique(cells[,2]))/ncol(spec$layout),
      spec$height*sum(row_heights[unique(cells[,1])])/sum(row_heights))
  }
  # Figure 3: the +0 and +180 day volcanoes share gtable widths, so panel b reserves the y-axis
  # space panel a uses and both plotting areas are the same size.
  if(spec$key %in% MANUSCRIPT_UNIVARIABLE_KEYS && length(grobs)>=2L &&
     all(vapply(grobs[1:2],function(g) inherits(g,"gtable"),logical(1))) &&
     length(grobs[[1]]$widths)==length(grobs[[2]]$widths)) {
    widths <- grid::unit.pmax(grobs[[1]]$widths,grobs[[2]]$widths)
    grobs[[1]]$widths <- grobs[[2]]$widths <- widths
    if(length(grobs[[1]]$heights)==length(grobs[[2]]$heights)) {
      heights <- grid::unit.pmax(grobs[[1]]$heights,grobs[[2]]$heights)
      grobs[[1]]$heights <- grobs[[2]]$heights <- heights
    }
  }
  if(length(inline_legend_panels)) {
    legend_cell <- setdiff(unique(as.vector(spec$layout)),seq_along(plots))
    if(length(legend_cell)!=1 || !length(legends))
      stop("Inline shared legend requires exactly one legend layout cell and one extractable legend")
    grobs[[legend_cell]] <- legends[[1]]
    if(spec$key %in% MANUSCRIPT_UNIVARIABLE_KEYS)
      grobs[[legend_cell]] <- gridExtra::arrangeGrob(legends[[1]],hr_direction_grob(),ncol=1,
        heights=grid::unit.c(sum(legends[[1]]$heights),grid::unit(1,"null")))
  }
  footer <- if(length(legends) && !length(inline_legend_panels)) legends[[1]] else NULL
  header <- if(length(spec$header)) grid::textGrob(spec$header,
    gp=figure_text_gpar("strip", fontface="bold",col="#222222")) else NULL
  gridExtra::arrangeGrob(grobs=grobs,layout_matrix=spec$layout,heights=row_heights,bottom=footer,
    top=header,padding=grid::unit(3,"pt"))
}

manuscript_legend <- function(p,width,height,legend_size=NULL) {
  g <- manuscript_grob(p,width,height,legend_size=legend_size)
  boxes <- Filter(function(x) inherits(x,"gtable"),g$grobs[grepl("^guide-box",g$layout$name)])
  if(length(boxes)) boxes[[1]] else NULL
}

manuscript_center_landmark_header <- function(p) p + ggplot2::theme(
  plot.subtitle=ggplot2::element_text(size=FIGURE_FONT_SIZES[["subtitle"]],face="bold",hjust=.5,
    margin=ggplot2::margin(b=3)))

# Discrimination panel(s) first, then one Elastic-Net and one XGBoost importance
# panel per landmark; the importance rows take the letters after them.
manuscript_multivariable_labs <- function(plots,spec) {
  landmarks <- c("0 days","+180 days")
  n_lm <- length(landmarks)
  n_perf <- length(plots)-2*n_lm
  stopifnot(n_perf>=1)
  performance <- vector("list",n_perf)
  model_legend <- NULL
  legend_size <- FIGURE_FONT_SIZES[["legend"]]
  compact <- ggplot2::theme(plot.margin=ggplot2::margin(2,4,2,4),
    legend.box.spacing=grid::unit(2,"pt"))
  for(i in seq_len(n_perf)) {
    p <- manuscript_style(plots[[i]] + ggplot2::labs(subtitle=NULL),spec$titles[i],letters[i]) + compact +
      ggplot2::guides(fill=ggplot2::guide_legend(nrow=1,byrow=TRUE))
    if(is.null(model_legend)) model_legend <- manuscript_legend(p,spec$width,spec$height,legend_size=legend_size)
    performance[[i]] <- manuscript_grob(p + ggplot2::theme(legend.position="none"),
      spec$width,spec$height*.18)
  }
  importance <- vector("list",2*n_lm)
  category_legend <- NULL
  for(i in seq_len(2*n_lm)) {
    panel <- plots[[i+n_perf]] + ggplot2::labs(subtitle=landmarks[(i-1)%%n_lm+1])
    # The focused Figure 4 draws Elastic-Net coefficients as hazard ratios: a log axis centered at HR = 1.
    if(identical(spec$key,"federated_04_multivariable") && i<=n_lm && inherits(panel,"ggplot") && nrow(panel$data))
      panel <- panel + ggplot2::scale_x_continuous(name="Hazard ratio (log scale)",
        breaks=function(limits) {
          candidates <- log(c(.25,.5,.67,1,1.5,2,3,4,6))
          keep <- candidates[candidates>=limits[1] & candidates<=limits[2]]
          if(length(keep)>=3) keep else pretty(limits,n=4)
        },
        labels=function(x) format(signif(exp(x),2),trim=TRUE,drop0trailing=TRUE))
    p <- manuscript_style(panel,NULL,NULL) + compact +
      ggplot2::guides(color="none",fill=ggplot2::guide_legend(nrow=1,byrow=TRUE,
        override.aes=list(alpha=1)))
    # Androgen-axis features are bold. A vector-valued theme face is unreliable, so draw the y labels as
    # plotmath: bold for androgen-axis features, plain otherwise.
    if(inherits(panel,"ggplot") && all(c("label","category") %in% names(panel$data)) && nrow(panel$data)) {
      androgen <- unique(as.character(panel$data$label[panel$data$category %in% "Androgen axis"]))
      p <- p + ggplot2::scale_y_discrete(labels=function(x) {
        text <- manuscript_federated_feature_label(x)
        as.expression(lapply(seq_along(x),function(j) if(x[j] %in% androgen)
          bquote(bold(.(text[j]))) else bquote(plain(.(text[j])))))
      })
    }
    p <- manuscript_center_landmark_header(p)
    if(is.null(category_legend)) category_legend <- manuscript_legend(p,spec$width,spec$height,legend_size=legend_size)
    importance[[i]] <- manuscript_grob(p + ggplot2::theme(legend.position="none"),
      spec$width/n_lm,spec$height*.24)
  }
  tag <- function(letter) grid::textGrob(tolower(letter),x=grid::unit(0,"npc"),hjust=0,
    gp=figure_text_gpar("tag", fontface="bold",col="#222222"))
  coefficient_row <- gridExtra::arrangeGrob(grobs=importance[seq_len(n_lm)],ncol=n_lm,top=tag(letters[n_perf+1]),
    padding=grid::unit(1,"pt"))
  xgboost_row <- gridExtra::arrangeGrob(grobs=importance[n_lm+seq_len(n_lm)],ncol=n_lm,top=tag(letters[n_perf+2]),
    padding=grid::unit(1,"pt"))
  grobs <- performance
  heights <- grid::unit(spec$row_heights[seq_len(n_perf)],"null")
  if(!is.null(model_legend)) {
    grobs <- c(grobs,list(model_legend))
    heights <- grid::unit.c(heights,sum(model_legend$heights)+grid::unit(2,"pt"))
  }
  grobs <- c(grobs,list(coefficient_row,xgboost_row))
  heights <- grid::unit.c(heights,grid::unit(spec$row_heights[n_perf+1:2],"null"))
  # The lab-category legend sits under the XGBoost row, at the bottom of the figure.
  if(!is.null(category_legend)) {
    grobs <- c(grobs,list(category_legend))
    heights <- grid::unit.c(heights,sum(category_legend$heights)+grid::unit(2,"pt"))
  }
  gridExtra::arrangeGrob(grobs=grobs,ncol=1,heights=heights,
    padding=grid::unit(3,"pt"))
}

manuscript_cohort_labels <- c(adt="All ADT",adt_noprecastrate="All ADT; no prior castrate",
  adt_metastatic_adt="Metastatic (ADT intent)",
  adt_metastatic_adt_noprecastrate="Metastatic (ADT intent);\nno prior castrate",
  adt_metastatic_llm="Metastatic (LLM)",
  adt_metastatic_llm_noprecastrate="Metastatic (LLM);\nno prior castrate")

manuscript_incidence <- function(d) {
  d <- d[tolower(d$endpoint) %in% c("platinum","nepc"),,drop=FALSE]
  d$endpoint <- tolower(d$endpoint)
  stopifnot(nrow(d)>0,!anyDuplicated(d[c("cohort","endpoint")]))
  cohort_order <- c(intersect(names(manuscript_cohort_labels),unique(d$cohort)),
    setdiff(unique(d$cohort),names(manuscript_cohort_labels)))
  d$label <- unname(manuscript_cohort_labels[d$cohort])
  d$label[is.na(d$label)] <- d$cohort[is.na(d$label)]
  d$available <- d$status=="ok" & !is.na(d$n_patients) & d$n_patients>0
  stopifnot(all(d$n_events[d$available]>=0),all(d$n_events[d$available]<=d$n_patients[d$available]))
  good <- d[d$available,,drop=FALSE]
  z <- 1.96; p <- good$n_events/good$n_patients; den <- 1+z^2/good$n_patients
  centre <- (p+z^2/(2*good$n_patients))/den
  half <- z*sqrt(p*(1-p)/good$n_patients+z^2/(4*good$n_patients^2))/den
  good$rate <- 100*p; good$lo <- 100*pmax(0,centre-half);good$hi <- 100*pmin(1,centre+half)
  good$endpoint_label <- factor(good$endpoint,levels=c("platinum","nepc"),labels=c("Platinum","NEPC"))
  good$y <- length(cohort_order)+1-match(good$cohort,cohort_order)+
    ifelse(good$endpoint=="platinum",.18,-.18)
  colors <- c(Platinum="#2a78d6",NEPC="#eb6834")
  labels <- unname(manuscript_cohort_labels[cohort_order])
  labels[is.na(labels)] <- cohort_order[is.na(labels)]
  yscale <- function(show=TRUE) ggplot2::scale_y_continuous(
    breaks=rev(seq_along(cohort_order)),labels=if(show) labels else NULL,
    limits=c(.45,length(cohort_order)+.55),expand=ggplot2::expansion(mult=0))
  a <- ggplot2::ggplot(good,ggplot2::aes(y=y,fill=endpoint_label)) +
    ggplot2::geom_rect(ggplot2::aes(xmin=0,xmax=rate,ymin=y-.14,ymax=y+.14),color="white",linewidth=.2) +
    ggplot2::geom_errorbar(ggplot2::aes(xmin=lo,xmax=hi),orientation="y",width=.09,linewidth=.4,color="#454545") +
    ggplot2::geom_text(ggplot2::aes(x=hi,label=sprintf("%.1f%%%s",rate,ifelse(n_events<25,"*",""))),
      hjust=-.18,size=2.5,color="#52514e") +
    ggplot2::scale_fill_manual(values=colors,drop=FALSE) + yscale(TRUE) +
    ggplot2::scale_x_continuous(limits=c(0,max(good$hi)*1.40),expand=ggplot2::expansion(mult=c(0,.01))) +
    ggplot2::labs(x="Observed events (%)",y=NULL,fill=NULL) + ggplot2::theme_classic() +
    ggplot2::theme(panel.grid.major.x=ggplot2::element_line(color="grey92",linewidth=.3),
      axis.ticks.y=ggplot2::element_blank(),axis.line.y=ggplot2::element_blank())
  b <- ggplot2::ggplot(good,ggplot2::aes(y=y,fill=endpoint_label)) +
    ggplot2::geom_rect(ggplot2::aes(xmin=0,xmax=n_patients,ymin=y-.14,ymax=y+.14),alpha=.28) +
    ggplot2::geom_rect(ggplot2::aes(xmin=0,xmax=n_events,ymin=y-.14,ymax=y+.14)) +
    ggplot2::geom_text(ggplot2::aes(x=n_patients,label=paste0(scales::comma(n_events),"/",scales::comma(n_patients))),
      hjust=-.1,size=2.5,color="#52514e") +
    ggplot2::scale_fill_manual(values=colors,drop=FALSE) + yscale(FALSE) +
    ggplot2::scale_x_continuous(limits=c(0,max(good$n_patients)*1.27),expand=ggplot2::expansion(mult=c(0,.01)),labels=scales::comma) +
    ggplot2::labs(x="Patients (events overlaid)",y=NULL,fill=NULL) + ggplot2::theme_classic() +
    ggplot2::theme(panel.grid.major.x=ggplot2::element_line(color="grey92",linewidth=.3),
      axis.text.y=ggplot2::element_blank(),axis.ticks.y=ggplot2::element_blank(),axis.line.y=ggplot2::element_blank())
  # Explicit missing rows, never substituted with zero events.
  missing <- d[!d$available,,drop=FALSE]
  missing$y <- length(cohort_order)+1-match(missing$cohort,cohort_order)+
    ifelse(missing$endpoint=="platinum",.18,-.18)
  if(nrow(missing)) for(which in c("a","b")) {
    p <- get(which)+ggplot2::geom_text(data=missing,ggplot2::aes(x=0,y=y,label="Unavailable"),
      inherit.aes=FALSE,hjust=0,size=2.5)
    assign(which,p)
  }
  spec <- list(key="03_cohort_sensitivity_supplement",width=FIGURE_MANUSCRIPT_WIDTH,height=3.6,
    layout=matrix(1:2,1),titles=c("Endpoint incidence","Cohort size and event count"))
  list(plot=manuscript_combine(list(a,b),spec,shared_legend=TRUE),panels=list(a,b),spec=spec,data=d,
    legend=paste("Landmark day",paste(unique(d$landmark_days),collapse=", "),
      ". a: observed platinum and NEPC event fractions during follow-up with 95% Wilson confidence intervals.",
      "b: pale bars show eligible patients; solid bars show observed events; labels are events/patients.",
      "Blue denotes platinum and orange denotes NEPC; * marks fewer than 25 events.",
      "These are not censoring-adjusted cumulative incidences or risks by the landmark day. Cohorts overlap.",
      "'No prior castrate' denotes the source noprecastrate cohort restriction."))
}

# Hazard ratios on a log10 scale (null at 1), labeled with the ratios themselves rather than their logarithms.
manuscript_log_hazard_axis <- function(p,outer_breaks=FALSE) {
  stopifnot(inherits(p,"ggplot"),all(c("hazard_ratio_per_sd","ci_lower","ci_upper") %in% names(p$data)))
  values <- unlist(p$data[c("hazard_ratio_per_sd","ci_lower","ci_upper")],use.names=FALSE)
  values <- values[is.finite(values) & values>0]
  stopifnot(length(values)>0)
  log_limits <- range(c(0,log(values)))
  log_limits <- log_limits+c(-1,1)*max(.04,diff(log_limits)*.04)
  limits <- exp(log_limits)
  candidates <- c(.1,.2,.25,.33,.5,.67,.8,1,1.25,1.5,2,3,4,6,8,10)
  ticks <- candidates[candidates>=limits[1] & candidates<=limits[2]]
  if(length(ticks)<3) ticks <- sort(unique(c(1,signif(exp(pretty(log_limits,n=4)),2))))
  if(isTRUE(outer_breaks)) ticks <- sort(unique(c(range(ticks),1)))
  p + ggplot2::scale_x_log10(limits=limits,breaks=ticks,
    labels=function(x) format(signif(x,2),trim=TRUE,drop0trailing=TRUE)) +
    ggplot2::labs(x="Hazard ratio per SD (95% CI; log scale)")
}

manuscript_dfci_cohort_sensitivity <- function(incidence,association) {
  stopifnot(is.list(incidence),inherits(association,"ggplot"))
  # Label and orient the features like the univariable volcano panels: higher PSA and lower testosterone,
  # so a hazard ratio above 1 always means greater platinum hazard in the labeled direction.
  if("analyte" %in% names(association$data)) {
    d <- association$data
    low <- as.character(d$analyte) %in% "Testosterone"
    lower <- 1/d$ci_upper[low]; upper <- 1/d$ci_lower[low]
    d$hazard_ratio_per_sd[low] <- 1/d$hazard_ratio_per_sd[low]
    d$ci_lower[low] <- lower; d$ci_upper[low] <- upper
    d$analyte <- factor(as.character(d$analyte),levels=c("PSA","Testosterone"),
      labels=c("Higher PSA","Lower Testosterone"))
    association$data <- d
    association <- association + ggplot2::scale_color_manual(
      values=c(`Higher PSA`="#0072B2",`Lower Testosterone`="#D55E00"),guide="none")
  }
  association <- manuscript_log_hazard_axis(association) +
    ggplot2::scale_y_discrete(labels=function(x) unname(manuscript_cohort_labels[x]))
  association_grob <- manuscript_grob(manuscript_style(association,NULL,"c"),FIGURE_MANUSCRIPT_WIDTH,5)
  spec <- list(key="03_cohort_sensitivity_supplement",width=FIGURE_MANUSCRIPT_WIDTH,height=8.7,
    layout=rbind(c(1,2),c(3,3)),titles=c("Endpoint incidence","Cohort size and event count",
      "PSA and testosterone associations"),row_heights=c(3.6,5.1))
  combined <- gridExtra::arrangeGrob(grobs=list(incidence$plot,association_grob),ncol=1,
    heights=spec$row_heights,padding=grid::unit(3,"pt"))
  incidence_data <- incidence$data;incidence_data$figure_section <- "incidence_and_counts"
  association_data <- association$data;association_data$figure_section <- "laboratory_associations"
  list(plot=combined,spec=spec,data=dplyr::bind_rows(incidence_data,association_data),
    panels=c(incidence$panels,list(association)),
    legend=paste(incidence$legend,
      "c: hazard ratios per SD (log scale) and 95% CIs for higher PSA and lower testosterone at day 180 (testosterone estimates inverted so that ratios above 1 mean greater platinum hazard with lower values); dashed lines at 1 mark the null. Filled points: q < 0.05; open points: q >= 0.05 or unavailable.",
      sep="\n"))
}

# Pale bars are analyzed patients, solid bars platinum events; labels read
# events/patients, with a dagger when a site has fewer than 25 events.
federated_site_counts_plot <- function(out,site_labels=TRUE) {
  thin <- if("thin" %in% names(out)) out$thin %in% TRUE else rep(FALSE,nrow(out))
  out$count_label <- paste0(scales::comma(out$n_events),"/",scales::comma(out$n_patients),
    ifelse(thin,"\u2020",""))
  p <- ggplot2::ggplot(out,ggplot2::aes(y=y)) +
    ggplot2::geom_rect(ggplot2::aes(xmin=0,xmax=n_patients,ymin=y-.22,ymax=y+.22),fill="#2a78d6",alpha=.28) +
    ggplot2::geom_rect(ggplot2::aes(xmin=0,xmax=n_events,ymin=y-.22,ymax=y+.22),fill="#2a78d6") +
    ggplot2::geom_text(ggplot2::aes(x=n_patients,label=count_label),hjust=-.1,size=2.5,color="#52514e") +
    ggplot2::scale_y_continuous(breaks=out$y,labels=if(site_labels) out$site else NULL,
      limits=c(.5,nrow(out)+.5),expand=ggplot2::expansion(mult=0)) +
    ggplot2::scale_x_continuous(limits=c(0,max(out$n_patients)*1.28),
      expand=ggplot2::expansion(mult=c(0,.01)),labels=scales::comma) +
    ggplot2::labs(x="Patients (events overlaid)",y=NULL) + ggplot2::theme_classic() +
    ggplot2::theme(panel.grid.major.x=ggplot2::element_line(color="grey92",linewidth=.3),
      axis.ticks.y=ggplot2::element_blank(),axis.line.y=ggplot2::element_blank())
  if(!site_labels) p <- p + ggplot2::theme(axis.text.y=ggplot2::element_blank())
  p
}

# Figure 1 site panel: day-0 ADT platinum counts for every site with a result.
figure1_site_counts_plot <- function(sites) {
  out <- prepare_federated_site_incidence(sites) %>% filter(available) %>%
    mutate(y=rev(seq_len(n())))
  if(!nrow(out)) stop("No federated sites with day-0 platinum counts")
  federated_site_counts_plot(out) + ggplot2::labs(title="Federated sites: platinum events/patients",
    subtitle=if(any(out$thin)) "ADT cohort at day 0; \u2020 fewer than 25 events" else "ADT cohort at day 0") +
    ggplot2::theme(plot.title=ggplot2::element_text(face="bold",size=12.5))
}

manuscript_federated_feature_label <- function(x) {
  x <- gsub("Alkaline phosphatase","ALP",x,fixed=TRUE)
  x <- gsub("Diastolic blood pressure","DBP",x,fixed=TRUE)
  x <- gsub("Systolic blood pressure","SBP",x,fixed=TRUE)
  x <- gsub(" absolute"," abs.",x,fixed=TRUE)
  gsub("n_observations","n obs.",x,fixed=TRUE)
}

# Select after excluding observation-count and missingness features so the
# main figure fills each landmark with the strongest eligible measurements.
MANUSCRIPT_FULL_FEATURE_CAP <- 20L
federated_manuscript_features <- function(features, kind, landmark, full=FALSE) {
  d <- features[features$landmark_days==landmark,,drop=FALSE]
  if (full) {
    # Supplementary Figure S5 (models with adjustment terms, 2026-12-16): the strongest 20 nonzero features,
    # observation counts and missing-value indicators included, age excluded.
    d <- d[tolower(d$feature)!="age",,drop=FALSE]
    value <- if(kind=="cox") abs(d$coef) else d$gain
    keep <- is.finite(value) & value!=0
    d <- d[keep,,drop=FALSE]; value <- value[keep]
    return(d[head(order(-value,as.character(d$feature)),MANUSCRIPT_FULL_FEATURE_CAP),,drop=FALSE])
  }
  eligible <- !grepl("n_observations|missing",d$feature,ignore.case=TRUE) &
    !grepl("n_observations|missing",d$feature_stat,ignore.case=TRUE) &
    !tolower(d$feature) %in% c("age","person_id","patient_id","dfci_mrn","mrn") &
    !d$lab_name %in% DROP
  value <- if(kind=="cox") abs(d$coef) else d$gain
  d <- d[eligible & is.finite(value) & value!=0,,drop=FALSE]
  value <- if(kind=="cox") abs(d$coef) else d$gain
  d[head(order(-value,as.character(d$feature)),15),,drop=FALSE]
}

# The separately numbered federated figure has a focused main view and an
# exhaustive supplement.
manuscript_federated_multivariable <- function(performance,coefficients,importance,
                                               key="federated_04_multivariable", full=FALSE, mean_auc_display=figure_mean_auc_display()) {
  focused <- identical(key,"federated_04_multivariable") && !full
  if(focused) performance <- performance[as.character(performance$name)!="XGBoost baseline (age)",,drop=FALSE]
  colors <- FEDERATED_MODEL_COLORS[names(FEDERATED_MODEL_COLORS) %in% unique(as.character(performance$name))]
  d <- performance %>% mutate(name=factor(name,levels=names(colors)))
  stopifnot(!anyNA(d$name),!anyDuplicated(d[c("name","landmark")]))
  # No mean AUC(t) values are printed above the bars (removed from every AUC plot 2026-12-16).
  plots <- list(plot_model_discrimination(d,"auc","Test mean AUC(t)",colors,show_legend=TRUE,
    mean_auc_display=mean_auc_display))
  counts_by_kind <- numeric(2)
  for(kind in c("cox","xgb")) for(lm in c(0,180)) {
    features <- if(kind=="cox") coefficients else importance
    selected <- if(focused || full) federated_manuscript_features(features,kind,lm,full) else
      features[features$landmark_days==lm & features$displayed %in% TRUE,,drop=FALSE]
    counts_by_kind[if(kind=="cox") 1 else 2] <- max(counts_by_kind[if(kind=="cox") 1 else 2],nrow(selected))
    plots[[length(plots)+1L]] <- plot_model_importance(selected,kind,NULL,
      top_n=if(full) MANUSCRIPT_FULL_FEATURE_CAP else 15,exclude_drop=!full) +
      ggplot2::scale_y_discrete(labels=manuscript_federated_feature_label)
  }
  rows <- if(full) c(2.5,pmax(3,counts_by_kind*.2)) else c(.9,1,1)
  spec <- list(key=key,width=FIGURE_MANUSCRIPT_WIDTH,height=if(full) min(190,sum(rows)+.8) else 10.5,
    layout=matrix(1:3,3),row_heights=rows,
    titles=c("Test mean AUC(t)","Elastic-Net coefficients","XGBoost feature importance"))
  p <- manuscript_multivariable_labs(plots,spec)
  audit <- unique(as.character(c(performance$input_audit_note,coefficients$input_audit_note,
    importance$input_audit_note)))
  audit <- audit[!is.na(audit)&nzchar(audit)]
  d <- arrange(d,name,landmark)
  counts <- paste(sprintf("Day %s, %s: test n=%s; events=%s",d$landmark,as.character(d$name),
    d$n_test,d$n_events_test),collapse="\n")
  feature_note <- if(full) "Models with adjustment terms kept at inference. Up to 20 nonzero features per landmark and model, ranked by absolute coefficient or gain, chosen from all supplied features except age, including observation counts and missing-value indicators." else if(focused)
    "Up to 15 nonzero coefficients by absolute value or positive-gain features per landmark, selected after excluding age, body height, identifiers, observation counts and missingness indicators." else
    "Up to 15 nonzero coefficients (by absolute value) or positive-gain features per landmark, using the local display exclusions (age, body height)."
  list(plot=p,spec=spec,data=d,panels=plots,legend=paste(
    "a: test mean AUC(t). b: Elastic-Net coefficients at days 0 and 180. c: XGBoost feature importance at days 0 and 180.",
    if(mean_auc_display=="unlabelled") "Mean AUC(t) bars are unlabelled; estimates and any supplied CIs remain in the source tables." else
      figure_mean_auc_note(),
    "Held-out test metrics, not training or tuning CV. Local Figure 4 model colors (hatched age baselines) and lab-category colors.",
    feature_note,
    "Coefficients are signed log hazard ratios; gains are supplied split gains, not signed effects or SHAP values.",
    counts,paste(audit,collapse="\n"),sep="\n"))
}

# Federated Figure 5: platinum models trained without Dana-Farber, scored on the
# local Dana-Farber platinum, AVPC and NEPC endpoints (04). All endpoints are
# out of sample. a: discrimination in the full ADT cohort; then, for each
# subpopulation in `include`, the transferred full models vs local clinical Cox
# and combined (score + clinical) Cox models in patients with a Gleason score
# (ADT clock), sequenced patients and sequenced patients with a Gleason score
# (both on the sequencing-date clock). Facet strips give day-0 patients/events.
# Per-horizon AUC(t) stays on the standalone transfer page. With the KM tables
# (`km`), a row of top- vs bottom-10% score KM panels (one per endpoint) and the
# event-free gradient follow (manuscript_federated_transfer_km).
# cox_hr (the FEDERATED_TRANSFER_COX_HR_TABLE capture) inserts the hazard-ratio
# forest as panel b below the c-e KM row; panel letters are preserved.
MANUSCRIPT_TRANSFER_ROW_HEIGHTS <- c(first=2.6,single=3.2,hr=3.2,clinical=2.6,km=2.7,gradient=2.6)
# Supplementary Figure 6: Figure 5a's bars for every transferred model (Figure 5a shows XGBoost only).
FEDERATED_TRANSFER_MODEL_COMPARISON_KEY <- "federated_05_transfer_no_dfci__model_comparison"
FEDERATED_TRANSFER_MODEL_COMPARISON_FAMILIES <- c("xgboost_cox","dynamic_deephit","elastic_net_cox")
# At most three panels per six-column row. This also handles endpoints whose
# KM curves are suppressed, so four or five surviving panels are not recycled.
manuscript_transfer_panel_rows <- function(indices) {
  if(!length(indices)) return(list())
  lapply(split(indices,ceiling(seq_along(indices)/3)),function(row) rep(row,each=6L%/%length(row)))
}

manuscript_federated_transfer_no_dfci <- function(metrics,clinical=NULL,km=NULL,
    include=names(FEDERATED_TRANSFER_CLINICAL),key="federated_05_transfer_no_dfci",
    settings=manuscript_transfer_settings(),model_families=NULL,probability=FALSE, extreme_percent=10L,
    probability_endpoints=FALSE,probability_tertile=FALSE,probability_half=FALSE,cox_hr=NULL,
    endpoints=NULL,km_endpoints=NULL,discrimination_families=model_families,
    discrimination_bars=length(discrimination_families)==1L) {
  # discrimination_families limits panel a; model_families the Cox HR / KM / probability panels.
  # discrimination_bars draws panel a as bars (dodged by model when there are several).
  if(is.null(endpoints) && identical(key,"federated_05_transfer_no_dfci__no_d"))
    endpoints <- manuscript_transfer_supplement_endpoints()
  # endpoints limits panel a (and the clinical panels); km_endpoints limits the HR, KM and probability panels.
  if(!is.null(endpoints)) {
    metrics <- filter(metrics,endpoint %in% endpoints)
    if(!is.null(clinical)) clinical <- filter(clinical,endpoint %in% endpoints)
  }
  if(!is.null(km_endpoints) && !is.null(cox_hr)) cox_hr <- filter(cox_hr,endpoint %in% km_endpoints)
  metrics <- filter(metrics,landmark_days %in% settings$landmarks)
  if (!is.null(discrimination_families)) metrics <- filter(metrics,model_family %in% discrimination_families)
  if (!is.null(clinical)) clinical <- filter(clinical,landmark_days %in% settings$landmarks)
  if (!nrow(metrics)) stop("No transfer metrics at the requested manuscript landmarks")
  count_landmark <- min(metrics$landmark_days)
  # Panel a shows the full models only; the age-only rows stay on the standalone transfer page.
  metrics <- metrics[metrics$config!="baseline",,drop=FALSE]
  show_counts <- identical(key,"federated_05_transfer_no_dfci__no_d")
  d <- prepare_federated_transfer(metrics,if(show_counts) federated_transfer_strip_counts(metrics,count_landmark) else NULL)
  shown_clinical <- if(is.null(clinical)) NULL else filter(clinical,
    subpopulation %in% include,model %in% c("transferred_labs","clinical_cox","combined_cox"))
  limits <- range(c(.5,metrics$mean_auc,shown_clinical$mean_auc,
    if(figure_mean_auc_ci()) c(metrics$mean_auc_lo,metrics$mean_auc_hi,
      shown_clinical$mean_auc_lo,shown_clinical$mean_auc_hi)),na.rm=TRUE)
  limits <- c(max(0,floor(limits[1]*20)/20),min(1,ceiling(limits[2]*20)/20))
  bars <- isTRUE(discrimination_bars)
  discrimination <- if(bars) plot_federated_transfer_bars(d) else if(settings$layout=="interval") plot_federated_transfer_intervals(d,limits=limits) +
    labs(subtitle="Landmarks after ADT initiation") else
    plot_federated_transfer(d,NULL,NULL,NULL) +
      ggplot2::guides(shape="none") + ggplot2::labs(x="Landmark after ADT initiation")
  plots <- list(discrimination); titles <- "Discrimination"
  legend <- c(
    sprintf("a: mean AUC(t) of the full %s by endpoint and landmark. %s Cohort counts are retained in the source tables and sidecar legend.",
      if(is.null(discrimination_families)) "models" else paste(figure_and_list(federated_transfer_model_label(
        intersect(discrimination_families,unique(metrics$model_family)))),
        if(length(intersect(discrimination_families,unique(metrics$model_family)))>1L) "models" else "model"),
      figure_mean_auc_note()),
    paste0("Display: ",if(bars) "bars by landmark" else settings$layout,
      "; mean AUC(t) annotation: ",figure_mean_auc_display(),
      "; landmarks: ",paste(settings$landmarks,collapse=", ")," days."),
    paste0("Patients/events by landmark — ",federated_transfer_count_note(metrics),"."))
  hr_family <- if(length(model_families)==1L) model_families else FEDERATED_TRANSFER_KM_FIGURE$model_family
  hr_panel <- if(is.null(cox_hr)) NULL else plot_federated_transfer_cox_hr(
    filter(cox_hr,landmark_days %in% settings$landmarks),hr_family,show_counts=FALSE,compact=TRUE)
  if(!is.null(cox_hr) && is.null(hr_panel)) message("Federated Figure 5: no Cox hazard ratios for ",hr_family,"; omitting the Cox HR panel (e)")
  if(!is.null(hr_panel)) {
    plots[[2L]] <- hr_panel; titles <- c(titles,"Cox hazard ratio")
    legend <- c(legend,paste0("b: hazard ratios from unpenalized univariable Cox models of time to each endpoint from each landmark",
      " using three analysis sets: the full scored ADT cohort for",
      " the transferred ",federated_transfer_model_label(hr_family)," score per SD (standardized within each endpoint and ADT landmark),",
      " using the matching landmark model and laboratory values before that ADT landmark;",
      " the full cohort with valid Gleason available before the ADT landmark for Gleason score per 1-point increase;",
      " and the sequenced cohort with known TP53/RB1/PTEN status for TSG count (0–3),",
      " per additional altered gene, with follow-up from sequencing report + landmark.",
      " Score and Gleason do not require sequencing. Missing Gleason does not exclude patients from the score",
      " or gene analyses; the continuous score uses all quintiles.",
      " 95% Wald CIs, log scale. Labels give HR (95% CI) and the two-sided Wald P; cohort counts remain in the source tables."))
  }
  n_hr <- length(plots)-1L
  panel_titles <- c(gleason="Patients with Gleason score",trio="Sequenced patients",
    trio_gleason="Sequenced patients with Gleason score")
  panel_text <- c(
    gleason="patients with a Gleason score before the landmark. Transferred full models vs. an unpenalized local Cox of Gleason score + age, and a combined Cox of the transferred score + Gleason score",
    trio="sequenced patients, landmarks measured from the sequencing date (labs before and outcomes after sequencing + landmark). Transferred full models vs. an unpenalized local Cox of TP53, RB1 and PTEN any-alteration indicators (anchoring specimen) + age at sequencing, and a combined Cox of the transferred score + the three indicators",
    trio_gleason="sequenced patients with a Gleason score before sequencing + landmark, on the sequencing-date clock. Transferred full models vs. an unpenalized local Cox of Gleason score + TP53, RB1 and PTEN any-alteration indicators + age at sequencing, and a combined Cox of the transferred score + Gleason score + the three indicators")
  available <- if(is.null(clinical)) character() else
    intersect(intersect(names(FEDERATED_TRANSFER_CLINICAL),include),unique(clinical$subpopulation))
  if(!length(available) && length(include))
    message("Federated Figure 5: clinical comparison unavailable; drawing panel a only")
  for(sub in available) {
    transferred <- clinical[clinical$subpopulation==sub & clinical$model=="transferred_labs",,drop=FALSE]
    comparison <- prepare_federated_transfer_clinical(clinical,sub,
      federated_transfer_strip_counts(transferred,count_landmark))
    plots[[length(plots)+1]] <- if(settings$layout=="interval")
      plot_federated_transfer_intervals(comparison,clinical=TRUE,limits=limits) +
        labs(subtitle=paste("Clinical:",FEDERATED_TRANSFER_CLINICAL[[sub]],
          "| Landmarks after",FEDERATED_TRANSFER_CLINICAL_ORIGIN[[sub]])) +
        guides(color="none") else
      plot_federated_transfer_clinical(comparison,NULL) +
        ggplot2::labs(x=paste("Landmark after",FEDERATED_TRANSFER_CLINICAL_ORIGIN[[sub]]))
    titles <- c(titles,panel_titles[[sub]])
    legend <- c(legend,paste0(letters[length(plots)],": ",panel_text[[sub]],
      "; mean AUC(t). Local and combined Cox scores are out-of-fold."),
      paste0("Patients/events by landmark — ",federated_transfer_clinical_count_note(clinical,sub),"."))
  }
  n <- length(plots)
  # Six columns: discrimination and gradient span the width; endpoint panels
  # occupy at most three cells per row.
  rows <- lapply(seq_len(n),function(i) rep(i,6L))
  row_heights <- MANUSCRIPT_TRANSFER_ROW_HEIGHTS[c(if(bars) "single" else "first",
    rep("hr",n_hr),rep("clinical",n-1L-n_hr))]
  extra <- if(is.null(km)) NULL else manuscript_federated_transfer_km(km,first=n+1L,
    probability=probability,extreme_percent=extreme_percent,probability_endpoints=probability_endpoints,
    probability_tertile=probability_tertile,probability_half=probability_half,endpoints=km_endpoints)
  if(!is.null(km) && !length(extra$plots)) message("Federated Figure 5: no KM panels estimable; omitting them")
  k <- length(extra$km)
  main_figure <- identical(key,"federated_05_transfer_no_dfci__top_bottom_20_all_endpoints")
  # A single-line rotated label and tighter side margins widen the KM panels (b-d since 2026-12-16).
  if(main_figure) for(i in seq_len(k)) extra$plots[[i]] <- extra$plots[[i]] +
    ggplot2::labs(y=gsub("\n"," ",extra$plots[[i]]$labels$y,fixed=TRUE))
  km_rows <- manuscript_transfer_panel_rows(n+seq_len(k))
  if(k) {
    rows <- c(rows,km_rows)
    row_heights <- c(row_heights,rep(MANUSCRIPT_TRANSFER_ROW_HEIGHTS["km"],length(km_rows)))
  }
  # Probability panels (f-h) are shorter and the discrimination/KM rows (a, b-d) taller, so the rows are similar in height.
  if(length(extra$probability_panels) && probability_endpoints) {
    row_heights[1L] <- 3.4
    if(k) row_heights[n+seq_along(km_rows)] <- 3.45
  }
  if(length(extra$probability_panels)) {
    probability_rows <- manuscript_transfer_panel_rows(n+k+seq_along(extra$probability_panels))
    rows <- c(rows,probability_rows)
    row_heights <- c(row_heights,rep(if(probability_endpoints) 4.2 else 7.0,length(probability_rows)))
  } else if(!is.null(extra$gradient)) {
    rows <- c(rows,list(rep(n+k+1L,6L)))
    row_heights <- c(row_heights,MANUSCRIPT_TRANSFER_ROW_HEIGHTS["gradient"])
  }
  plots <- c(plots,extra$plots); titles <- c(titles,extra$titles); legend <- c(legend,extra$legend)
  row_heights <- unname(row_heights)
  km_panels <- if(main_figure) n+seq_len(k) else integer()
  # Main Figure 5 (2026-12-16): the KM row moves up to b-d and the Cox HR forest down to e, above the
  # probabilities (f-h). Letters follow plot order, so the plots, their layout rows, heights, titles and
  # legend letters are permuted together.
  # Layout rows: a (1), the HR row (2), the KM row(s), then the probability row(s); n == 2 (no clinical panels).
  if(main_figure && n_hr==1L && n==2L && k) {
    order <- c(1L,n+seq_len(k),2L,setdiff(seq_along(plots),c(1L,2L,n+seq_len(k))))
    position <- match(seq_along(plots),order)
    row_order <- c(1L,2L+seq_along(km_rows),2L,setdiff(seq_along(rows),c(1L,2L,2L+seq_along(km_rows))))
    rows <- lapply(rows[row_order],function(r) position[r])
    row_heights <- row_heights[row_order]
    plots <- plots[order]; titles <- titles[order]
    relabel <- grepl("^[a-z]: ",legend)
    old <- match(substr(legend[relabel],1,1),letters)
    legend[relabel] <- paste0(letters[position[old]],substring(legend[relabel],2))
    km_panels <- 1L+seq_len(k)
  }
  # S6 is 10% taller than its previous 1.25-scaled layout.
  if(identical(key,"federated_05_transfer_no_dfci__no_d")) row_heights <- row_heights*1.25*1.10
  # Main Figure 05 gets 32% more horizontal space at the existing point sizes
  # (1.20, then +10% on 2026-12-13 when elastic-net joined panel a). The S6 model comparison (S9 before 2026-12-16)
  # keeps that width, and 30% more height, for its 30 labelled bars.
  comparison <- identical(key,FEDERATED_TRANSFER_MODEL_COMPARISON_KEY)
  if(comparison) row_heights <- row_heights*1.3
  width <- FIGURE_MANUSCRIPT_WIDTH *
    if(main_figure || comparison) 1.20*1.10 else 1
  spec <- list(key=key,width=width,
    height=sum(row_heights),layout=do.call(rbind,rows),titles=titles,
    row_heights=row_heights,shared_legend_panels=integer(),
    km_panels=km_panels)
  list(plot=manuscript_combine(plots,spec),spec=spec,data=metrics,panels=plots,legend=paste(
    c(legend,FEDERATED_TRANSFER_SPEC$source),collapse="\n"))
}

# Restyles one KM panel for a manuscript row, moving the log-rank P into the panel.
manuscript_transfer_km_panel <- function(p, endpoint, landmark) {
  if(is.null(p)) return(NULL)
  logrank <- p$labels$subtitle
  p + ggplot2::labs(subtitle=NULL,y=sub(" probability$","\nprobability",FEDERATED_TRANSFER_KM_YLAB[[endpoint]]),
      x=sprintf("Days from day-%d landmark",as.integer(landmark))) +
    ggplot2::annotate("text",x=Inf,y=-Inf,label=logrank,hjust=1.08,vjust=-.6,size=2.3,color="#52514e")
}

# Federated Figure 5 time-to-event panels from the captured KM tables
# (render_federated_transfer_km), for one bundle and landmark: event-free
# survival by the top vs bottom 10% of the transferred score for platinum and
# each transfer endpoint (ADT clock; `km`), then the event-free probability at
# FEDERATED_TRANSFER_KM_HORIZON by score quartile, Gleason group and mutually
# exclusive TP53/PTEN/RB1 alteration groups (all on the sequencing clock,
# sequenced patients; `gradient`). With probability=TRUE the last panel is instead
# the platinum probability by score decile, Gleason and any TP53/RB1/PTEN
# alteration. Panels that are not estimable are dropped.
manuscript_federated_transfer_km <- function(km, first=1L, figure=FEDERATED_TRANSFER_KM_FIGURE,
                                              probability=FALSE, extreme_percent=10L, probability_endpoints=FALSE,
                                              probability_tertile=FALSE, probability_half=FALSE, endpoints=NULL) {
  stopifnot(extreme_percent %in% c(10L, 20L), !(isTRUE(probability_tertile) && isTRUE(probability_half)))
  shown <- names(FEDERATED_TRANSFER_ENDPOINTS)
  if(!is.null(endpoints)) shown <- intersect(shown,endpoints)
  view <- if(extreme_percent == 20L) "score" else "score_decile"
  stratifier <- if(extreme_percent == 20L) "score_extreme" else "score_decile"
  family <- figure$model_family; landmark <- figure$landmark_days
  model <- c(elastic_net_cox="Elastic-Net",xgboost_cox="XGBoost")[family]
  if(is.na(model)) model <- federated_transfer_model_label(family)
  horizon <- federated_transfer_horizon_label()
  plots <- list(); titles <- character(); legend <- character()
  add <- function(p, title, text) {
    if(is.null(p)) return(FALSE)
    plots[[length(plots)+1]] <<- p; titles <<- c(titles,title)
    legend <<- c(legend,paste0(letters[first+length(plots)-1L],": ",text))
    TRUE
  }
  counts <- function(endpoint) {
    d <- federated_transfer_km_pick(km$summary,endpoint,family,landmark,view)
    paste0(paste(sprintf("%s %s/%s",d$stratum,scales::comma(d$n),scales::comma(d$events)),collapse="; "),
      sprintf("; log-rank P = %.2g",d$logrank_p[[1]]))
  }
  short <- FEDERATED_TRANSFER_ENDPOINTS_SHORT
  for(endpoint in shown) {
    p <- manuscript_transfer_km_panel(plot_federated_transfer_km(km,view,endpoint,family,landmark,title=NULL),
      endpoint,landmark)
    add(p,paste0(short[[endpoint]],": score extremes"),paste0(
      sprintf("Kaplan-Meier %s survival from the %d-day landmark after ADT initiation, ",
        federated_transfer_free_phrase(endpoint),as.integer(landmark)),
      sprintf("top vs bottom %d%% of the transferred %s score. Patients/events: ",extreme_percent,model),
      if(is.null(p)) "" else counts(endpoint),"."))
  }
  n_km <- length(plots)
  if(probability_endpoints) {
    # Only endpoints with KM rows for this family and landmark; others would be "No data" panels.
    shown_endpoints <- intersect(shown,unique(c(
      federated_transfer_km_pick(km$summary,NULL,family,landmark)$endpoint,
      federated_transfer_km_pick(km$gradient,NULL,family,landmark)$endpoint)))
    for(endpoint in shown_endpoints) {
      p <- plot_federated_transfer_horizon_risk(km,family,landmark,endpoint,
        score_stratifier=if(probability_tertile) "score_tertile" else if(probability_half) "score_half" else stratifier)
      if(is.null(p)) p <- ggplot2::ggplot() + ggplot2::annotate("text",x=0,y=0,label="No data") + ggplot2::theme_void()
      else levels(p$data$stratifier_label) <- c(model, "Gleason", "TSG")
      p <- p + ggplot2::labs(y=paste0(horizon," ",short[[endpoint]],"\nprobability")) +
        ggplot2::theme(axis.text.x=ggplot2::element_text(angle=0,hjust=.5,size=6),
          axis.text.y=ggplot2::element_text(angle=0),
          strip.text=ggplot2::element_text(size=7))
      add(p,paste(horizon,short[[endpoint]],"probability"),sprintf(
        "Kaplan-Meier %s %s probability (1 - event-free; 95%% CI) from %d days after sequencing, by %s of the transferred %s score, Gleason score, and TSG status (WT vs ≥1 MT in TP53/RB1/PTEN); sequenced patients.",
        horizon,short[[endpoint]],as.integer(landmark),
        if(probability_tertile) "top and bottom tertile" else
          if(probability_half) "the top and bottom halves (above vs at or below the median)" else if(extreme_percent==20L) "the first (Q1) and fifth (Q5) quintiles" else
          sprintf("top and bottom %d%%",extreme_percent),model))
    }
    legend <- c(legend,"Score cutpoints were computed in the Dana-Farber patients at risk for each endpoint at each landmark.")
    return(list(plots=plots,titles=titles,legend=legend,km=plots[seq_len(n_km)],
      gradient=NULL,probability_panels=plots[n_km+seq_along(shown_endpoints)]))
  }
  gradient <- if(probability) plot_federated_transfer_horizon_risk(km,family,landmark,score_stratifier=stratifier) else
    plot_federated_transfer_gradient(km,family,landmark)
  if(!is.null(gradient)) gradient <- gradient + ggplot2::labs(y=paste0(horizon,
    if(probability) " platinum\nprobability" else " event-free\nprobability"))
  has_gradient <- if(probability) add(gradient,paste(horizon,"platinum probability"),paste0(
    sprintf("Kaplan-Meier %s platinum probability (1 - event-free; 95%% CI) from %d days after the sequencing date, ",horizon,as.integer(landmark)),
    sprintf("by top vs bottom %d%% of the transferred %s score, Gleason group, and number of TP53/RB1/PTEN genes altered. ",extreme_percent,model),
    "All use the sequencing clock in sequenced patients. Patients/events: ",
    paste(ifelse(is.na(gradient$data$n),paste(as.character(gradient$data$group),"no patients"),
      sprintf("%s %s/%s",as.character(gradient$data$group),scales::comma(gradient$data$n),
        scales::comma(gradient$data$events))),collapse="; "),
    ". Unavailable horizon estimates are labeled in the panel.")) else
    add(gradient,paste(horizon,"event-free probability"),paste0(
    sprintf("Kaplan-Meier %s event-free probability (95%% CI) from %d days after the sequencing date for each endpoint, ",horizon,as.integer(landmark)),
    sprintf("by transferred %s score quartile and Gleason group, then WT (no alteration), TP53, PTEN, or RB1 only, 2 MT (any two), or 3 MT (all three). All use the sequencing clock (sequenced patients).",model)))
  if(length(plots)) legend <- c(legend,
    "Score cutpoints were computed in the Dana-Farber patients at risk for each endpoint at each landmark.")
  list(plots=plots,titles=titles,legend=legend,km=plots[seq_len(n_km)],
    gradient=if(has_gradient) plots[[length(plots)]] else NULL,probability_panels=list())
}

# Federated checklist figure (Supplementary Figure S7 and the checklist grid): the checklist and its
# accuracy against Gleason and TSG status above KM curves by checklist status.
manuscript_federated_checklist <- function(tables,key="federated_06_checklist_no_dfci",f=FEDERATED_CHECKLIST_FIGURE,
                                           guideline=FALSE,km_view="checklist",endpoints=NULL,km_endpoints=NULL) {
  seq_clock <- identical(FEDERATED_TRANSFER_KM_VIEWS[[km_view]]$clock,"sequencing")
  # endpoints limits the accuracy panel; km_endpoints limits the KM panels.
  if(!is.null(endpoints)) tables$comparison <- filter(tables$comparison,endpoint %in% endpoints)
  km_shown <- names(FEDERATED_TRANSFER_ENDPOINTS)
  if(!is.null(km_endpoints)) km_shown <- intersect(km_shown,km_endpoints)
  landmark <- as.integer(f$landmark_days)
  if(guideline && is.null(tables$metrics)) tables$metrics <- tibble::tibble(model=character())
  lines <- federated_checklist_card_lines(tables$items,tables$metrics,f)
  # Keep the larger checklist type through manuscript styling and size its
  # row from the text, rather than leaving full-height blank separator lines.
  card_font <- FIGURE_FONT_SIZES[["body"]]
  rule_row <- grep("^Flag when",lines$text)
  if(length(rule_row)) {
    wrapped <- lapply(seq_len(nrow(lines)),function(i) {
      pieces <- if(i %in% rule_row) strwrap(lines$text[i],width=45) else lines$text[i]
      row <- lines[rep(i,length(pieces)),,drop=FALSE]; row$text <- pieces; row
    })
    lines <- dplyr::bind_rows(wrapped)
  }
  card_in <- max(2.05,checklist_card_layout(lines,card_font)$height)
  lines <- checklist_card_layout(lines,card_font,card_in)$lines
  rule <- sprintf("%d of %d items",tables$items$M[1L],tables$items$N[1L])
  # One card, so no facet; manuscript_style would restore its strip and axis text.
  card <- plot_checklist_cards(lines,NULL,caption=NULL,font_size=card_font) + ggplot2::facet_null() +
    ggplot2::labs(x=NULL,y=NULL) + ggplot2::theme(axis.text=ggplot2::element_blank())
  plots <- list(card,plot_federated_checklist_comparison(tables$comparison,f))
  titles <- c("Checklist","Accuracy")
  rows <- tables$comparison %>% arrange(match(endpoint,names(FEDERATED_TRANSFER_ENDPOINTS)),
    match(rule,names(FEDERATED_CHECKLIST_RULES)))
  legend <- c(
    sprintf("a: unit-weight federated checklist for %s platinum from the %d-day ADT landmark, trained without Dana-Farber; positive at %s.%s",federated_transfer_horizon_label(f$horizon_days),landmark,rule,
      if(guideline) " Item thresholds are rounded to guideline values; item selection and the rule are unchanged." else ""),
    paste0("b: ",federated_transfer_horizon_label(f$horizon_days)," IPCW AUC (equal to balanced accuracy for a yes/no rule) at Dana-Farber in the same sequenced patients with a Gleason score, on the sequencing clock. Rule, n positive, AUC (95% CI), and difference from the checklist (95% CI): ",
      paste0(sprintf("%s %s %s, %.2f (%.2f-%.2f)",FEDERATED_TRANSFER_ENDPOINTS_SHORT[rows$endpoint],
        FEDERATED_CHECKLIST_RULES[rows$rule],scales::comma(rows$n_positive),rows$auc,rows$auc_lo,rows$auc_hi),
        if_else(rows$rule==FEDERATED_CHECKLIST_RULE,"",sprintf(", %+.2f (%.2f to %.2f)",
          rows$delta_auc_vs_checklist,rows$delta_auc_lo,rows$delta_auc_hi)),collapse="; "),"."))
  for(endpoint in km_shown) {
    p <- manuscript_transfer_km_panel(plot_federated_transfer_km(tables,km_view,endpoint,f$model_family,landmark,title=NULL),
      endpoint,landmark)
    if(is.null(p)) next
    plots[[length(plots)+1L]] <- p
    titles <- c(titles,paste0(FEDERATED_TRANSFER_ENDPOINTS_SHORT[[endpoint]],": checklist status"))
    counts <- federated_transfer_km_pick(tables$summary,endpoint,f$model_family,landmark,km_view)
    legend <- c(legend,sprintf("%s: Kaplan-Meier %s survival at Dana-Farber from the %d-day landmark after %s by checklist status. Patients/events: %s; log-rank P = %.2g.",
      letters[length(plots)],federated_transfer_free_phrase(endpoint),landmark,
      if(seq_clock) "the sequencing date, in the panel b patients (sequenced, with a Gleason score)" else "ADT initiation",
      paste(sprintf("%s %s/%s",counts$stratum,scales::comma(counts$n),scales::comma(counts$events)),collapse="; "),
      counts$logrank_p[[1]]))
  }
  n_top <- 2L
  k <- length(plots)-n_top
  # Give the checklist and accuracy panels half the width each for historical
  # exports; with more endpoints the accuracy panel needs its own full row.
  top <- rbind(c(1,1,1,2,2,2))
  top_heights <- card_in+.35
  if(length(unique(tables$comparison$endpoint))>3L) {
    top <- rbind(rep(1L,6L),rep(2L,6L))
    top_heights <- c(card_in+.35,3.2)
  }
  km_rows <- manuscript_transfer_panel_rows(n_top+seq_len(k))
  row_heights <- c(top_heights,rep(MANUSCRIPT_TRANSFER_ROW_HEIGHTS[["km"]],length(km_rows)))
  spec <- list(key=key,width=max(12.5,3*length(unique(tables$comparison$endpoint))),height=sum(row_heights),
    layout=rbind(top,if(k) do.call(rbind,km_rows)),titles=titles,
    row_heights=row_heights,shared_legend_panels=integer())
  list(plot=manuscript_combine(plots,spec),spec=spec,data=tables$comparison,panels=plots,legend=paste(legend,collapse="\n"))
}

# Figure 3 manuscript styling, shared by the local (DFCI) and federated versions:
# common volcano axes, centered landmark headers, trajectory/KM axis labels and
# an in-panel log-rank annotation. The local volcanoes are displayed through
# -log10(p) = 20; pooled federated p values are far smaller, so the federated
# panels share the range their own (capped) data need.
manuscript_univariable_restyle <- function(plots, federated=FALSE) {
  # Volcano panels come first (one per landmark), then PSA and testosterone trajectory/KM pairs.
  volcano <- seq_along(manuscript_dfci_landmark_headers)
  trajectory <- length(volcano)+c(1L,3L); km <- length(volcano)+c(2L,4L)
  axes <- lapply(plots[volcano],function(p) p$coordinates$limits)
  if(all(vapply(axes,function(x) length(x$x)==2 && length(x$y)==2,logical(1)))) {
    ylim <- if(federated) range(unlist(lapply(axes,`[[`,"y"))) else manuscript_dfci_volcano_ylim
    for(i in volcano) plots[[i]] <- plots[[i]] + ggplot2::coord_cartesian(
      xlim=range(unlist(lapply(axes,`[[`,"x"))),ylim=ylim)
  }
  for(i in volcano) {
    # Drop the HR=2 reference while retaining the solid HR=1 line.
    plots[[i]]$layers <- Filter(function(layer) !(inherits(layer$geom,"GeomVline") &&
      identical(layer$aes_params$linetype,"dashed")), plots[[i]]$layers)
    plots[[i]]$layers <- lapply(plots[[i]]$layers,function(layer) {
      copy <- ggplot2::ggproto(NULL,layer)
      if(inherits(layer$geom,"GeomTextRepel")) {
        copy$aes_params$size <- 2.2
        copy$aes_params$point.size <- 1
        copy$geom_params$box.padding <- grid::unit(.55,"lines")
        copy$geom_params$point.padding <- grid::unit(.3,"lines")
        copy$geom_params$force <- 3
        copy$geom_params$force_pull <- .6
        copy$geom_params$max.iter <- 30000
      }
      if(inherits(layer$geom,"GeomPoint")) {
        copy$aes_params$stroke <- .3
        # Capped significant results use fixed-size triangles; preserve their
        # larger size through manuscript_style's general point-size cap.
        if(identical(layer$aes_params$shape,24)) {
          copy$aes_params$size <- 2.8
          copy$figure_preserve_point_size <- TRUE
        }
      }
      copy
    })
    plots[[i]] <- plots[[i]] + ggplot2::scale_size_manual(
      values=c(`TRUE`=2.7,`FALSE`=2.2),guide="none")
  }
  for(i in volcano) {
    plots[[i]] <- plots[[i]] + ggplot2::labs(
      subtitle=manuscript_dfci_landmark_headers[i],y=if(i==1) "−log10(q)" else NULL) +
      ggplot2::guides(color="none",fill=ggplot2::guide_legend(nrow=1,byrow=TRUE,
        override.aes=list(shape=21,size=1.8,alpha=1)))
    if(i>1) plots[[i]] <- plots[[i]] + ggplot2::theme(
      axis.text.y=ggplot2::element_blank(),axis.ticks.y=ggplot2::element_blank())
  }
  # Federated trajectories are exported on the log10(1 + x) scale; local ones are log1p.
  for(i in trajectory) plots[[i]] <- plots[[i]] + ggplot2::labs(subtitle=NULL,
    x="Years from ADT initiation",y=paste0(if(federated) "Mean log10(" else "Mean log(",
      if(i==trajectory[1]) "PSA" else "Testosterone", " + 1)\n(95% CI)"))
  for(i in km) {
    logrank <- plots[[i]]$labels$subtitle
    # The panel title is not drawn, so name the laboratory in a subtitle.
    plots[[i]] <- plots[[i]] + ggplot2::labs(subtitle=if(i==km[1]) "PSA" else "Testosterone",
      x=paste0("Days from day-",manuscript_dfci_km_landmark," landmark"),y=manuscript_km_y_label) +
      # Bold black (2026-12-16); the inherited subtitle colour is grey.
      ggplot2::theme(plot.subtitle=ggplot2::element_text(face="bold",color="black",hjust=.5,margin=ggplot2::margin(b=2)))
    if(is.character(logrank) && length(logrank)==1 && nzchar(logrank))
      plots[[i]] <- plots[[i]] + ggplot2::annotate("text",x=Inf,y=-Inf,label=logrank,
        hjust=1.08,vjust=-.6,size=2.3,color="#52514e")
  }
  list(plots=plots,legend=if(federated)
    "Panels a and b share one -log10(q) display range (values above 30 drawn as triangles at 30) and centered landmark headers." else
    "Panels a and b share a -log10(q) display range (values above 30 drawn as triangles at 30) and centered landmark headers.")
}

# "Cohort: <cohort> with LLM label (n = <labeled>)", the count read from the
# panel caption written by render_figure2v3().
manuscript_figure2_header <- function(variant,caption) {
  caption <- gsub("\\s+"," ",paste(caption,collapse=" "))
  n <- regmatches(caption,regexec("([0-9][0-9,]*) with an LLM label",caption))[[1]]
  paste0("Cohort: ",FIGURE2_COHORTS[[variant]]," with LLM label",
    if(length(n)==2) paste0(" (n = ",n[2],")") else "")
}

manuscript_build <- function(items,tables,root) {
  result <- list()
  for(spec in manuscript_specs()) {
    # Specs sharing a key are fallbacks, tried in order.
    if(spec$key %in% names(result) || !all(spec$members %in% names(items))) next
    plots <- lapply(items[spec$members],`[[`,"plot")
    legend <- unlist(lapply(seq_along(plots),function(i) {
      p <- plots[[i]]
      paste0(letters[i],". ",paste(c(p$labels$title,p$labels$subtitle,p$labels$caption),collapse="\n"))
    }))
    if(manuscript_base_key(spec$key)=="02_llm_nepc_avpc") {
      plots[[3]] <- plots[[3]] + ggplot2::labs(y="Fraction within\nplatinum group")
      plots[[4]] <- plots[[4]] + ggplot2::labs(y="Platinum-positive fraction")
    }
    if(spec$key %in% MANUSCRIPT_UNIVARIABLE_KEYS) {
      restyled <- manuscript_univariable_restyle(plots,federated=TRUE)
      plots <- restyled$plots
      legend <- c(legend,restyled$legend)
    }
    if(spec$key=="01_cohort_overview") {
      # Patient counts and notes stay in the external legend; omit panel subtitles.
      for(i in seq_along(plots)[-1]) plots[[i]] <- plots[[i]] + ggplot2::labs(subtitle=NULL)
      plots[[1]] <- plots[[1]] + ggplot2::labs(x=NULL,y=NULL) + ggplot2::theme(axis.text=ggplot2::element_blank())
      if(all(c("ycen","ymin","ymax") %in% names(plots[[1]]$data))) {
        plots[[1]]$data$ymin <- plots[[1]]$data$ycen-.4
        plots[[1]]$data$ymax <- plots[[1]]$data$ycen+.4
        # Give the final prediction-cohort box extra vertical padding for its
        # multiline label; reconnect arrows to the updated box boundaries.
        last <- which.min(plots[[1]]$data$ycen)
        plots[[1]]$data$ymin[last] <- plots[[1]]$data$ycen[last]-.49
        plots[[1]]$data$ymax[last] <- plots[[1]]$data$ycen[last]+.49
        plots[[1]]$layers <- lapply(plots[[1]]$layers,function(layer) {
          copy <- ggplot2::ggproto(NULL,layer)
          if(inherits(copy$geom,"GeomSegment") && is.data.frame(copy$data)) {
            boxes <- plots[[1]]$data
            copy$data$y <- boxes$ymin[match(copy$data$i,boxes$i)]
            copy$data$yend <- boxes$ymax[match(copy$data$i+1,boxes$i)]
          }
          copy
        })
      }
      plots[[2]] <- plots[[2]] + ggplot2::labs(y="Platinum-free probability") + ggplot2::guides(color="none",fill="none")
      plots[[4]] <- plots[[4]] + ggplot2::labs(x="Days from diagnosis to ADT")
      plots[[5]] <- plots[[5]] + ggplot2::labs(x="Days from ADT to platinum")
    }
    result[[spec$key]] <- list(plot=manuscript_combine(plots,spec,
      shared_legend=startsWith(spec$key,"04_")),spec=spec,
      legend=paste(legend,collapse="\n\n"),
      data=NULL,panels=plots)
  }
  read <- function(pattern) {
    paths <- tables[grepl(pattern,basename(tables))]
    if(length(paths)!=1) return(NULL)
    readr::read_csv(paths,show_col_types=FALSE)
  }
  incidence <- read("^event_incidence_lm180__platinum__all__incl[.]csv$")
  association_key <- "cohort_forest_platinum_landmark180"
  if(!is.null(incidence)) {
    if(association_key %in% names(items)) result[["03_supplement"]] <- manuscript_dfci_cohort_sensitivity(
      manuscript_incidence(incidence),items[[association_key]]$plot)
    else message("Skipping Figure 3 cohort-sensitivity supplement: missing captured ",association_key)
  }
  federated <- lapply(c(elasticnet_performance="elasticnet_performance",xgboost_performance="xgboost_performance",
    coefficients="elasticnet_coefficients",importance="xgboost_importance"),
    function(stem) read(paste0("^",stem,"__platinum[.]csv$")))
  available <- !vapply(federated,is.null,logical(1))
  if(all(available)) {
    # An all-empty audit column reads back as logical; align before binding.
    performance <- dplyr::bind_rows(lapply(federated[1:2],function(d)
      mutate(d,input_audit_note=as.character(input_audit_note))))
    deephit <- read("^deephit_performance__platinum[.]csv$")
    if(!is.null(deephit) && nrow(deephit))
      performance <- dplyr::bind_rows(performance,deephit)
    result[["federated_04"]] <- manuscript_federated_multivariable(performance,federated$coefficients,
      federated$importance,key="federated_04_multivariable")
    # Supplementary Figure S5 (2026-12-16): the same four-site models with adjustment terms kept at inference
    # (regular rhino_data_v3 folders; formerly S10's comparator). Dynamic DeepHit has no refit, so its
    # delivered held-out metrics are the same in both figures.
    with_terms <- lapply(c(elasticnet_performance="elasticnet_performance",xgboost_performance="xgboost_performance",
      coefficients="elasticnet_coefficients",importance="xgboost_importance"),
      function(stem) read(paste0("^",stem,FEDERATED_WITH_ADJUSTMENT_STEM,"__platinum[.]csv$")))
    if(all(!vapply(with_terms,is.null,logical(1)))) {
      with_performance <- dplyr::bind_rows(lapply(with_terms[1:2],function(d)
        mutate(d,input_audit_note=as.character(input_audit_note))))
      if(!is.null(deephit) && nrow(deephit)) with_performance <- dplyr::bind_rows(with_performance,deephit)
      result[["federated_04__full_features"]] <- manuscript_federated_multivariable(with_performance,
        with_terms$coefficients,with_terms$importance,key="federated_04_multivariable__full_features",full=TRUE)
    } else message("Skipping Supplementary Figure S5: missing captured federated tables of the models with",
      " adjustment terms (regular w_DFCI elastic_net/ and xgboost/ folders)")
  } else if(any(available))
    message("Skipping federated manuscript Figure 4: missing captured federated ",
      paste(names(federated)[!available],collapse=", "))
  transfer <- read("^transfer_discrimination_no_dfci__platinum[.]csv$")
  if(!is.null(transfer) && nrow(transfer)) {
    km <- lapply(FEDERATED_TRANSFER_KM_TABLES,function(stem) read(paste0("^",stem,"__platinum[.]csv$")))
    km <- if(all(!vapply(km,is.null,logical(1)))) km else NULL
    clinical <- read("^transfer_clinical_comparison_no_dfci__platinum[.]csv$")
    # Supplementary Figure 6 (2026-12-16): the three transferred models' mean AUC(t) bars, moved out of Figure 5a.
    result[["federated_05__model_comparison"]] <- manuscript_federated_transfer_no_dfci(
      transfer,NULL,NULL,include=character(),key=FEDERATED_TRANSFER_MODEL_COMPARISON_KEY,
      model_families=FEDERATED_TRANSFER_MODEL_COMPARISON_FAMILIES,discrimination_bars=TRUE,
      endpoints=manuscript_transfer_endpoints())
    # XGBoost main figure: mean AUC(t) for MANUSCRIPT_TRANSFER_AUC_ENDPOINTS; Cox HR (b), KM and
    # 5-year probability panels for MANUSCRIPT_TRANSFER_KM_ENDPOINTS. KM curves (c-e) compare score
    # quintiles Q1/Q5, as do the 5-year probabilities (f-h) (score halves 2026-12-11, back to Q1/Q5 2026-12-16).
    cox_hr <- read(paste0("^",FEDERATED_TRANSFER_COX_HR_TABLE,"__platinum[.]csv$"))
    if (!is.null(km)) {
      if (is.null(cox_hr) || !nrow(cox_hr)) message("Federated Figure 5: missing captured ",
        FEDERATED_TRANSFER_COX_HR_TABLE,"; omitting the Cox HR panel")
      result[["federated_05__top_bottom_20_all_endpoints"]] <- manuscript_federated_transfer_no_dfci(
        transfer,NULL,km,include=character(),key="federated_05_transfer_no_dfci__top_bottom_20_all_endpoints",
        model_families="xgboost_cox",discrimination_families="xgboost_cox",discrimination_bars=TRUE,
        probability=TRUE,extreme_percent=20L,probability_endpoints=TRUE,
        probability_tertile=FALSE,probability_half=FALSE,cox_hr=if(is.null(cox_hr) || !nrow(cox_hr)) NULL else cox_hr,
        endpoints=manuscript_transfer_endpoints(),km_endpoints=manuscript_transfer_endpoints(km=TRUE))
    }
    # Supplement: the Cox hazard ratios in every landmark cohort.
    hr_cohorts <- manuscript_federated_transfer_cox_hr_cohorts(cox_hr)
    if (!is.null(hr_cohorts)) result[["federated_05__cox_hr_cohorts"]] <- hr_cohorts
    else if (!is.null(cox_hr)) message("Skipping Cox hazard-ratio cohort supplement: captured ",
      FEDERATED_TRANSFER_COX_HR_TABLE," has no cohort column (rerun the transfer KM render)")
    # Former S6 clinical-comparator figure retired from the manuscript.
    # Underlying aggregate tables and comparison functions remain available.
    checklist <- lapply(FEDERATED_CHECKLIST_TABLES,function(stem) read(paste0("^",stem,"__platinum[.]csv$")))
    if(all(!vapply(checklist,is.null,logical(1)))) {
      # Optional full-cohort accuracy table (absent in older exports: three-panel layout).
      checklist$full <- read(paste0("^",FEDERATED_CHECKLIST_FULL_STEM,"__platinum[.]csv$"))
      result[["federated_06"]] <- manuscript_federated_checklist(checklist,
        endpoints=manuscript_transfer_endpoints(),km_endpoints=manuscript_transfer_endpoints(km=TRUE))
    }
    else message("Skipping federated checklist Supplementary Figure S7: missing checklist tables")
    for(i in seq_len(nrow(FEDERATED_CHECKLIST_GRID))) {
      f <- federated_checklist_cell(FEDERATED_CHECKLIST_GRID$landmark_days[i],FEDERATED_CHECKLIST_GRID$horizon_days[i])
      grid <- lapply(FEDERATED_CHECKLIST_TABLES,function(stem)
        read(paste0("^",stem,federated_checklist_cell_suffix(f),"__platinum[.]csv$")))
      if(all(!vapply(grid,is.null,logical(1)))) {
        grid$full <- read(paste0("^",FEDERATED_CHECKLIST_FULL_STEM,federated_checklist_cell_suffix(f),"__platinum[.]csv$"))
        result[[paste0("federated_06",sub("^_","__",
          federated_checklist_cell_suffix(f)))]] <- manuscript_federated_checklist(grid,federated_checklist_grid_key(f),f,
          endpoints=manuscript_transfer_endpoints(),km_endpoints=manuscript_transfer_endpoints(km=TRUE))
      } else message("Skipping federated checklist transfer landmark ",f$landmark_days,", horizon ",f$horizon_days,
        ": missing tables")
      # Supplementary Figure S7 is the generalized (rounded-threshold) checklist at the 180-day landmark, 5-year horizon.
      if(!identical(as.integer(c(f$landmark_days,f$horizon_days)),as.integer(c(180,1825)))) next
      guideline <- lapply(FEDERATED_GUIDELINE_TABLES,function(stem)
        read(paste0("^",stem,federated_checklist_cell_suffix(f),"__platinum[.]csv$")))
      if(all(!vapply(guideline,is.null,logical(1)))) {
        guideline$full <- read(paste0("^",FEDERATED_GUIDELINE_FULL_STEM,federated_checklist_cell_suffix(f),"__platinum[.]csv$"))
        result[["federated_06"]] <- manuscript_federated_checklist(guideline,"federated_06_checklist_no_dfci",f,
          guideline=TRUE,endpoints=manuscript_transfer_endpoints(),km_endpoints=manuscript_transfer_endpoints(km=TRUE))
      } else message("Skipping generalized federated checklist (Supplementary Figure S7): missing tables")
    }
  }
  result
}

# ============================================================================
# ---- cached prepare/render workflow ----------------------------------------
# ============================================================================
# Persistent bridge: Polars tables -> R statistics/graphics objects -> PDF.
# Preparation serializes gtable objects, not ggplot environments (which can
# otherwise retain the entire patient data frame in every saved RDS).
figure_read_parquet <- function(path) {
  if (requireNamespace("arrow", quietly = TRUE)) return(as_tibble(arrow::read_parquet(path)))
  if (requireNamespace("nanoparquet", quietly = TRUE)) return(as_tibble(nanoparquet::read_parquet(path)))
  stop('Prepared figure data require R package "nanoparquet" or "arrow".')
}

figure_prepared_table <- function(source, table) {
  manifest <- getOption("compass.figure_data_manifest")
  if (is.null(manifest)) return(NULL) # direct legacy helper/test compatibility
  resolved <- normalizePath(source, mustWork = FALSE)
  arms <- Filter(function(arm) identical(arm$source, resolved), manifest$arms)
  if (length(arms) != 1L) stop("No prepared figure data for ", source)
  path <- file.path(arms[[1]]$directory, paste0(table, ".parquet"))
  key <- paste0("polars:", path)
  if (!exists(key, envir = .processed_read_cache, inherits = FALSE))
    .processed_read_cache[[key]] <- figure_read_parquet(path)
  .processed_read_cache[[key]]
}

figure_atomic_rds <- function(value, path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  temporary <- tempfile(".figure-", tmpdir = dirname(path))
  on.exit(unlink(temporary))
  saveRDS(value, temporary, compress = FALSE)
  if (!file.rename(temporary, path)) stop("Cannot publish ", path)
}

figure_file_identity <- function(paths) {
  info <- file.info(paths)
  data.frame(path = paths, size = info$size, mtime = as.numeric(info$mtime), stringsAsFactors = FALSE)
}

figure_scene_manifest <- function(directory, signature) {
  path <- file.path(directory, "complete.rds")
  if (!file.exists(path)) return(NULL)
  tryCatch({
    m <- readRDS(path)
    if (!identical(m$signature, signature) || !length(m$scenes)) return(NULL)
    paths <- vapply(m$scenes, `[[`, character(1), "path")
    if (!identical(m$files, figure_file_identity(paths)) || anyNA(m$files$size)) return(NULL)
    if (length(m$tables) && !identical(m$table_files, figure_file_identity(m$tables))) return(NULL)
    if(length(m$manuscript_files$path) &&
       !identical(m$manuscript_files,figure_file_identity(m$manuscript_files$path))) return(NULL)
    m
  }, error = function(e) NULL)
}

figure_selected_export <- function(destination, manuscript_root, selected_exports) {
  if (is.null(selected_exports)) return(TRUE)
  destination <- figure_public_path(destination)
  !is.null(manuscript_root) && startsWith(destination,paste0(manuscript_root,"/")) &&
    paste0(substring(destination,nchar(manuscript_root)+2L),".pdf") %in% selected_exports
}

prepare_figure_scenes <- function(directory, signature, build, force = FALSE, manuscript_root = NULL,
                                  include_internal = TRUE, selected_exports = NULL, transfer_alternates = NULL) {
  m <- if (!force) figure_scene_manifest(directory, signature) else NULL
  if (!is.null(m)) { message("Reused prepared figures: ", basename(dirname(directory))); return(m) }
  dir.create(directory, recursive = TRUE, showWarnings = FALSE)
  generation <- tempfile("generation-", tmpdir = directory)
  dir.create(generation)
  scenes <- list(); tables <- character(); bundles <- list(); manuscript_items <- list()
  statistics <- list(); components <- list()
  figure_selected <- function(destination) figure_selected_export(destination,manuscript_root,selected_exports)
  publish <- function(plot, destination, width, height, stem, title = NULL, landmarks = "", manuscript = FALSE,
                      panels=NULL,legend=NULL,caption=NULL) {
    if (!include_internal && figure_internal_path(figure_public_path(destination))) return(invisible(NULL))
    if (!figure_selected(destination)) return(invisible(NULL))
    path <- file.path(generation, sprintf("panel-%04d.rds", length(scenes) + 1L))
    if(is.null(title)) title <- if(inherits(plot,"ggplot") && length(plot$labels$title))
      paste(plot$labels$title,collapse=" ") else gsub("_"," ",stem)
    grob <- tryCatch(figure_grob(plot,width,height,generation),error=function(e)
      stop("Preparing panel ",stem,": ",conditionMessage(e),call.=FALSE))
    if(!nzchar(landmarks) && inherits(plot,"ggplot")) {
      for(column in c("landmark_days","landmark")) if(column %in% names(plot$data)) {
        values <- unique(gsub("[^0-9]","",as.character(plot$data[[column]])))
        landmarks <- paste(values[nzchar(values)],collapse=",")
        break
      }
    }
    if(!nzchar(landmarks) && grepl("lm[0-9]+",stem)) landmarks <- sub("^.*lm([0-9]+).*$","\\1",stem)
    figure_atomic_rds(grob, path)
    scenes[[length(scenes) + 1L]] <<- list(path = path, destination = figure_public_path(destination),
      width = width, height = height, stem = stem, title = title, landmark = landmarks)
    scenes[[length(scenes)]]$manuscript <<- manuscript
    if(!is.null(manuscript_root)) {
      relative <- paste0(substring(figure_public_path(destination),nchar(manuscript_root)+2L),".pdf")
      if(relative %in% manuscript_renders_plan()$source) {
        data_dir <- file.path(generation,sprintf("manuscript-data-%04d",length(scenes)))
        if(is.null(panels)) panels <- components[[stem]]
        scenes[[length(scenes)]]$manuscript_data <<- manuscript_snapshot_data(data_dir,
          if(is.null(panels)) list(plot) else panels,statistics[[stem]],legend,caption)
      }
    }
  }
  capture <- function(plot, destination, width, height, stem) {
    # Resolve all aesthetics/stats now; renderer needs neither raw data nor fits.
    if (is.null(plot)) return(invisible(NULL))
    if(!is.null(manuscript_root) && inherits(plot,"ggplot") &&
       basename(destination)=="platinum__all__incl")
      manuscript_items[[stem]] <<- list(plot=plot)
    if (!include_internal && figure_internal_path(figure_public_path(destination))) return(invisible(NULL))
    specs <- figure_compilation_specs(stem)
    specs <- Filter(function(spec) is.null(spec$endpoint) ||
      startsWith(basename(destination),paste0(spec$endpoint,"__")),specs)
    for(spec in specs) {
      # Lab artifacts have an extra landmark directory; bundle by arm/identity
      # and logical key instead of their legacy folder depth.
      key <- paste(sub("/by_figure/.*$","",destination),basename(destination),spec$key,sep="|")
      bundles[[key]] <<- c(bundles[[key]],list(list(plot=plot,destination=destination,stem=stem,spec=spec)))
    }
    if(!length(specs) || any(vapply(specs,function(spec) isTRUE(spec$keep_individuals),logical(1))))
      publish(plot,destination,width,height,stem,landmarks=if(grepl("landmark[0-9]+",stem))
      sub("^.*landmark([0-9]+).*$","\\1",stem) else "")
    invisible(NULL)
  }
  manuscript_capture <- function(plot,stem) {
    if(!is.null(manuscript_root) && inherits(plot,"ggplot"))
      manuscript_items[[stem]] <<- list(plot=plot)
    invisible(NULL)
  }
  table_capture <- function(paths) {
    for(path in paths) {
      target <- figure_public_path(path)
      if (!include_internal && figure_internal_path(target)) next
      if(!identical(path,target)) {
        target <- figure_sidecar_path(target)
        dir.create(dirname(target),recursive=TRUE,showWarnings=FALSE)
        if(!file.copy(path,target,overwrite=TRUE) ||
           !identical(unname(tools::md5sum(path)),unname(tools::md5sum(target)))) stop("Cannot publish figure table: ",path)
        # The old path is archived after a successful render, not removed here.
      }
      tables <<- unique(c(tables,target))
    }
  }
  old <- options(compass.figure_capture = capture,
                 compass.manuscript_capture = manuscript_capture,
                 compass.figure_table_capture = table_capture,
                 compass.manuscript_components = function(key,value) { components[[key]] <<- value },
                 compass.manuscript_statistics = function(key,value) {
                   for(name in names(value)) manuscript_aggregate_table(value[[name]],paste(key,name))
                   statistics[[key]] <<- c(statistics[[key]],value)
                 },
                 device = function(...) grDevices::pdf(file = NULL, ...))
  on.exit(options(old), add = TRUE)
  # Build all nested gtables on the raster renderer too; PDF-metric sizing caused
  # the clipped labels and touching legend keys in the downloaded cluster PNGs.
  measure <- tempfile(".build-device-",tmpdir=generation,fileext=".png")
  figure_measure_device(measure,16,10)
  measure_device <- grDevices::dev.cur()
  on.exit({
    if(measure_device %in% grDevices::dev.list()) grDevices::dev.off(measure_device)
    unlink(measure)
  },add=TRUE)
  build()
  # A compiled figure whose panels all appear in a built manuscript figure is a
  # duplicate; only the manuscript version is exported for that identity.
  manuscript_members <- if(is.null(manuscript_root)) character() else unique(unlist(lapply(
    Filter(function(spec) all(spec$members %in% names(manuscript_items)),manuscript_specs()),`[[`,"members")))
  for(items in bundles) {
    spec <- items[[1]]$spec
    if(length(spec$members)) {
      stems <- vapply(items,`[[`,character(1),"stem")
      missing <- setdiff(spec$members,stems)
      if(length(missing)) {
        message("Skipping incomplete combined figure ",spec$key,": missing ",paste(missing,collapse=", "))
        next
      }
      items <- items[match(spec$members,stems)]
    }
    page_size <- if(is.null(spec$page_size)) length(items) else spec$page_size
    pages <- split(seq_along(items),ceiling(seq_along(items)/page_size))
    for(page in seq_along(pages)) {
      selected <- items[pages[[page]]]
      if(basename(selected[[1]]$destination)=="platinum__all__incl" &&
         all(vapply(selected,`[[`,character(1),"stem") %in% manuscript_members)) next
      # Variable-length bundles size their height to the rows actually used.
      if(!is.null(spec[["page_row_height"]])) spec$height <- spec[["page_row_height"]]*ceiling(length(selected)/spec$cols)
      destination <- figure_public_path(selected[[1]]$destination)
      identity <- basename(selected[[1]]$destination)
      key <- paste0(spec$key,if(length(pages)>1) paste0("_page",page))
      # Lab name is already the folder; omit it from the compiled filename.
      if(startsWith(key,"km_quintile_")) key <- "km_extremes"
      folder <- dirname(destination)
      # Multi-lab pages sit beside, not inside, the per-lab km/ and trajectories/ folders.
      if(isTRUE(spec$multi_lab)) folder <- sub("/(km|trajectories)/[^/]+$","",folder)
      destination <- file.path(folder,paste0(key,"__",identity))
      if (!figure_selected(destination)) next
      compiled <- figure_combine(selected,spec,generation)
      landmarks <- unique(unlist(lapply(selected,function(x) if(grepl("landmark[0-9]+",x$stem))
        sub("^.*landmark([0-9]+).*$","\\1",x$stem) else character())))
      if(!length(landmarks)) landmarks <- unique(unlist(lapply(selected,function(x) {
        if(inherits(x$plot,"ggplot") && "landmark" %in% names(x$plot$data))
          gsub("[^0-9]","",as.character(x$plot$data$landmark)) else character()
      })))
      title <- spec$title
      if(startsWith(spec$key,"km_quintile_")) title <- paste(if(grepl("_psa$",spec$key)) "PSA" else
        tools::toTitleCase(gsub("_"," ",sub("^km_quintile_","",spec$key))),"extremes: time to platinum")
      publish(compiled,destination,spec$width,spec$height,key,title,paste(landmarks[nzchar(landmarks)],collapse=","))
    }
  }
  if(!is.null(manuscript_root)) {
    manuscripts <- manuscript_build(manuscript_items,tables,manuscript_root)
    if(!is.null(transfer_alternates)) {
      extra <- transfer_alternates(manuscripts[["federated_05__top_bottom_20_all_endpoints"]])
      manuscripts <- c(manuscripts,extra)
    }
    if (!include_internal) manuscripts <- Filter(function(item)
      !figure_internal_path(manuscript_folder(manuscript_root,item$spec$key)), manuscripts)
    manuscripts <- Filter(function(item) figure_selected(file.path(manuscript_folder(manuscript_root,item$spec$key),
      item$spec$key)), manuscripts)
    for(item in manuscripts) {
      destination <- file.path(manuscript_folder(manuscript_root,item$spec$key),item$spec$key)
      legend_path <- figure_sidecar_path(paste0(destination,".md"))
      dir.create(dirname(legend_path),recursive=TRUE,showWarnings=FALSE)
      writeLines(c(paste0("# ",gsub("_"," ",item$spec$key)),"",
        sprintf("Source-rendered manuscript figure: %.1f-inch width; vector PDF.",
          item$spec$width),"",item$legend),legend_path)
      table_capture(legend_path)
      if(is.data.frame(item$data)) {
        data_path <- figure_sidecar_path(paste0(destination,".csv"))
        readr::write_csv(item$data,data_path); table_capture(data_path)
      }
      publish(item$plot,destination,item$spec$width,item$spec$height,item$spec$key,manuscript=TRUE,
        panels=item$panels,legend=item$legend,caption=manuscript_captions()[[item$spec$key]])
    }
    manuscript_write_captions(manuscript_root,
      vapply(manuscripts,function(item) item$spec$key,character(1)),table_capture)
  }
  paths <- vapply(scenes, `[[`, character(1), "path")
  m <- list(signature = signature, scenes = scenes, files = figure_file_identity(paths),
            tables = tables, table_files = figure_file_identity(tables),
            manuscript_files=figure_file_identity(as.character(unlist(lapply(scenes,`[[`,"manuscript_data")))))
  figure_atomic_rds(m, file.path(directory, "complete.rds"))
  m
}

figure_receipt_path <- function(scene, format) {
  # Scene objects live under COMPASS_FIGURE_DATA_ROOT, never beside exports.
  paste0(scene$path, ".", format, ".receipt.rds")
}

figure_flatten_export_layout <- function(fig_root) {
  moves <- list(); roots <- character()
  for (arm in c("ADT", "ARPI")) {
    base <- file.path(figure_arm_root(fig_root, arm), "by_figure")
    for (tier in c("main", "supplements")) {
      old <- file.path(base, tier)
      if (!dir.exists(old)) next
      roots <- c(roots, old)
      paths <- list.files(old, recursive = TRUE, full.names = TRUE, all.files = TRUE, no.. = TRUE)
      for (path in paths) moves[[length(moves)+1L]] <- c(from = path,
        to = file.path(base, substring(path, nchar(old)+2L)))
    }
    # Notebook 02a previously wrote standalone cohort-comparison panels here.
    old <- file.path(figure_arm_root(fig_root, arm), "supplements")
    if (dir.exists(old)) {
      roots <- c(roots, old)
      paths <- list.files(old, recursive = TRUE, full.names = TRUE, all.files = TRUE, no.. = TRUE)
      for (path in paths) moves[[length(moves)+1L]] <- c(from = path,
        to = file.path(base, "cohort_comparison", substring(path, nchar(old)+2L)))
    }
  }
  if (!length(roots)) return(invisible(0L))
  # Preflight all collisions before moving anything. Different images/tables
  # with the same destination need an explicit choice, not a silent overwrite.
  if (length(moves)) {
    from <- vapply(moves, `[[`, character(1), "from")
    to <- vapply(moves, `[[`, character(1), "to")
    if (any(grepl("\\.rds$", from, ignore.case = TRUE)))
      stop("Unrecognized RDS files remain in the old figure layout; move them to data before flattening.")
    for (destination in unique(to)) {
      candidates <- c(from[to == destination], if (file.exists(destination)) destination)
      hashes <- unname(tools::md5sum(candidates))
      if (anyNA(hashes) || length(unique(hashes)) != 1L)
        stop("Figure layout collision; no files moved. Resolve differing copies for: ", destination)
    }
    for (i in seq_along(from)) {
      dir.create(dirname(to[i]), recursive = TRUE, showWarnings = FALSE)
      if (file.exists(to[i])) {
        if (unlink(from[i]) != 0L) stop("Could not remove identical legacy copy: ", from[i])
      } else if (!file.rename(from[i], to[i])) stop("Could not move figure: ", from[i])
    }
  }
  for (root in roots) {
    directories <- list.dirs(root, recursive = TRUE, full.names = TRUE)
    for (directory in directories[order(nchar(directories), decreasing = TRUE)])
      if (!length(list.files(directory, all.files = TRUE, no.. = TRUE))) unlink(directory, recursive = TRUE)
  }
  if (length(moves)) message("Flattened ", length(moves),
    " figure/table files into by_figure families; removed empty main/supplements directories. Identical duplicate copies were consolidated.")
  invisible(length(moves))
}

figure_archive_legacy_receipts <- function(fig_root, cache_root) {
  if (!dir.exists(fig_root)) return(invisible(0L))
  paths <- list.files(fig_root, pattern = "\\.cache\\.rds$", recursive = TRUE, full.names = TRUE)
  moved <- 0L
  for (path in paths) {
    # Only migrate this pipeline's known receipt schema, not arbitrary user RDS.
    receipt <- tryCatch(readRDS(path), error = function(e) NULL)
    if (!is.list(receipt) || !is.list(receipt$identity) || is.null(receipt$identity$signature) ||
        !is.data.frame(receipt$file) || !all(c("path", "size", "mtime") %in% names(receipt$file))) next
    archive <- file.path(cache_root, "legacy_render_receipts",
      paste0(figure_object_hash(list(figure_absolute_path(path), unname(tools::md5sum(path)))), ".rds"))
    dir.create(dirname(archive), recursive = TRUE, showWarnings = FALSE)
    # Copy/verify before removal: figure and data roots can be different filesystems.
    if (!file.exists(archive) && !file.copy(path, archive, copy.date = TRUE))
      stop("Could not move legacy render receipt into data cache: ", path)
    if (!identical(unname(tools::md5sum(path)), unname(tools::md5sum(archive))))
      stop("Legacy receipt copy failed verification; original retained: ", path)
    if (unlink(path) != 0L) stop("Receipt copied to data cache but could not remove original: ", path)
    moved <- moved + 1L
  }
  if (moved) message("Moved ", moved, " legacy render receipts from figure exports into ",
                     file.path(cache_root, "legacy_render_receipts"), " (recoverable there).")
  invisible(moved)
}

# PDF is the only figure export format.
figure_render_complete <- function(path) endsWith(path, ".pdf") && figure_file_complete(path)

figure_scene_format_complete <- function(scene, signature, format) {
  path <- paste0(scene$destination, ".", format)
  receipt <- figure_receipt_path(scene, format)
  if (!file.exists(receipt) || !figure_render_complete(path)) return(FALSE)
  identity <- list(signature = signature, destination = path, width = scene$width, height = scene$height)
  tryCatch({
    r <- readRDS(receipt)
    identical(r$identity, identity) && identical(r$file, figure_file_identity(path))
  }, error = function(e) FALSE)
}

render_figure_scene <- function(scene, signature, dpi, pdf = FALSE, overwrite = FALSE) {
  formats <- "pdf"
  pending <- formats[overwrite | !vapply(formats, function(format)
    figure_scene_format_complete(scene, signature, format), logical(1))]
  if (!length(pending)) return(list(stem = scene$stem, rendered = 0L))
  figure_require_font()
  grob <- figure_style_grob(readRDS(scene$path))
  for (format in pending) {
    path <- paste0(scene$destination, ".", format)
    receipt <- figure_receipt_path(scene, format)
    identity <- list(signature = signature, destination = path, width = scene$width, height = scene$height)
    dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
    temporary <- tempfile(".figure-render-", tmpdir = dirname(path), fileext = paste0(".", format))
    tryCatch({
      ggplot2::ggsave(temporary, grob, width = scene$width, height = scene$height,
                      dpi = dpi, bg = "white", device = figure_pdf_device, limitsize = FALSE)
      if (!figure_render_complete(temporary) || !file.rename(temporary, path)) stop("Cannot publish ", path)
      figure_atomic_rds(list(identity = identity, file = figure_file_identity(path)), receipt)
    }, finally = unlink(temporary))
  }
  list(stem = scene$stem, rendered = 1L)
}

figure_scene_complete <- function(scene, signature, dpi, pdf = FALSE) {
  figure_scene_format_complete(scene, signature, "pdf")
}

figure_object_hash <- function(value) {
  path <- tempfile()
  on.exit(unlink(path))
  saveRDS(value, path, compress = FALSE, version = 2)
  unname(tools::md5sum(path))
}

figure_absolute_path <- function(path) {
  # normalizePath leaves missing destinations unresolved; their identity would
  # otherwise change after the first render creates them (notably /var -> /private/var).
  if (file.exists(path)) return(normalizePath(path, mustWork = TRUE))
  file.path(figure_absolute_path(dirname(path)), basename(path))
}

figure_retained_exports <- function(pipeline_path) {
  path <- file.path(dirname(pipeline_path), "retained_exports.txt")
  if (!file.exists(path)) stop("Missing curated figure export list: ", path)
  exports <- trimws(readLines(path, warn = FALSE))
  exports <- exports[nzchar(exports) & !startsWith(exports, "#")]
  if (!length(exports) || anyDuplicated(exports) ||
      any(startsWith(exports, "/") | grepl("(^|/)\\.\\.(/|$)", exports)) ||
      any(!grepl("\\.pdf$", exports)))
    stop("Invalid curated figure export list: ", path)
  exports
}

figure_retained_image <- function(destination, fig_root, extension, exports) {
  adt_root <- paste0(figure_arm_root(fig_root, "ADT"), "/")
  if (!startsWith(destination, adt_root)) return(FALSE)
  relative <- substring(destination, nchar(adt_root) + 1L)
  paste0(relative, extension) %in% exports
}

figure_parallel <- function(items, fun, workers) {
  if (!length(items)) return(list())
  safe <- function(item) tryCatch(fun(item), error = function(e) list(error = conditionMessage(e)))
  # macOS graphics/font libraries are not fork-safe after gtable preparation.
  # Keep Mac/Windows sequential; Linux cluster workers retain shared caches.
  result <- if (workers > 1L && .Platform$OS.type != "windows" && Sys.info()[["sysname"]] != "Darwin") {
    parallel::mclapply(items, safe, mc.cores = min(workers, length(items)), mc.preschedule = FALSE)
  } else lapply(items, safe)
  lapply(result, figure_worker_result)
}

figure_worker_result <- function(x) {
  if (inherits(x,"try-error")) return(list(error=paste("Worker failed:",as.character(x))))
  if (is.null(x)) return(list(error=paste(
    "worker exited without a result; no R error was returned.",
    "Possible memory-limit termination or process crash: check scheduler/stderr logs.",
    "Rerun preparation with COMPASS_PREPARE_WORKERS=1 (rendering: COMPASS_RENDER_WORKERS=1).")))
  x
}

figure_notebook_manifest <- function(config, check_sources = TRUE) {
  guidance <- "Run 06_prep_figure_data.ipynb with the requested settings, then rerun COMPASS/figures/figure_run.R."
  fail <- function(detail) stop(detail, "\n", guidance, call. = FALSE)
  path <- file.path(config$cache_root, "manifest.json")
  if (!file.exists(path)) fail(paste("Missing notebook-prepared manifest:", path))
  manifest <- tryCatch(jsonlite::read_json(path, simplifyVector = FALSE),
    error = function(e) fail(paste("Cannot read prepared manifest:", conditionMessage(e))))
  if (!identical(manifest$schema_version, 2L)) fail("Prepared manifest has an unsupported schema.")
  prepared <- manifest$config
  values <- function(x) as.character(unlist(x, use.names = FALSE))
  same <- function(a, b) identical(sort(values(a)), sort(values(b)))
  same_path <- function(a, b) length(a) == 1L && length(b) == 1L &&
    identical(figure_absolute_path(a), figure_absolute_path(b))
  for (key in c("data_root", "cache_root"))
    if (!same_path(prepared[[key]], config[[key]])) fail(paste("Prepared path does not match:", key))
  federated_only <- identical(config$scope, "federated")
  if (!federated_only) {
    if (identical(prepared$scope, "federated")) fail("Only federated data were prepared.")
    for (key in c("cohorts", "endpoints"))
      if (!all(values(config[[key]]) %in% values(prepared[[key]])))
        fail(paste("Notebook did not prepare requested", key))
    for (key in c("metastatic", "forest_cohorts", "forest_landmark"))
      if (!same(prepared[[key]], config[[key]])) fail(paste("Prepared setting does not match:", key))
    if (!same_path(prepared$classifier_path, config$classifier_path))
      fail("Prepared classifier path does not match.")
    if (isTRUE(config$metastatic)) for (key in c("intent", "stage", "llm", "icd"))
      if (!same_path(prepared$metastatic_sources[[key]], config$metastatic_sources[[key]]))
        fail(paste("Prepared metastatic source does not match:", key))
  }
  if (isTRUE(config$federated)) {
    if (!isTRUE(prepared$federated) || !same_path(prepared$federated_path, config$federated_path))
      fail("Requested federated results were not prepared.")
    registered_inputs <- c(federated_within_site_file(config$federated_path, "cox_within_site_all_sites_cohort.csv"),
      unlist(lapply(names(FEDERATED_MULTIVARIABLE_VARIANTS), function(variant)
        lapply(names(FEDERATED_MULTIVARIABLE), function(family)
          federated_multivariable_files(config$federated_path, family, variant))), use.names = FALSE),
      # Supplementary Figure S5: the four-site models with adjustment terms (regular w_DFCI folders).
      unlist(lapply(names(FEDERATED_MULTIVARIABLE), function(family)
        federated_multivariable_files(config$federated_path, family, "pooled", adjustment = "with")), use.names = FALSE))
    registered_inputs <- c(registered_inputs,
      unlist(lapply(names(FEDERATED_MULTIVARIABLE_VARIANTS),function(variant)
        federated_deephit_metric_paths(config$federated_path,variant)),use.names=FALSE),
      unlist(lapply(names(FEDERATED_MULTIVARIABLE_VARIANTS),function(variant)
        federated_regular_checklist_files(config$federated_path,variant)),use.names=FALSE),
      federated_feature_set_inputs(config$federated_path),
      file.path(federated_transfer_no_dfci_dir(config), FEDERATED_TRANSFER_NO_DFCI_FILES),
      file.path(federated_figure_data_dir(config), FEDERATED_FIGURE_DATA_FILES))
    if (!same_path(federated_transfer_no_dfci_dir(prepared), federated_transfer_no_dfci_dir(config)))
      fail("Prepared no-Dana-Farber federated transfer path does not match.")
    if (!same_path(federated_figure_data_dir(prepared), federated_figure_data_dir(config)))
      fail("Prepared federated KM/trajectory data path does not match.")
    for (site_path in registered_inputs) {
      filename <- basename(site_path)
      if (!any(vapply(manifest$federated_sources, function(item)
        identical(figure_absolute_path(item$path), figure_absolute_path(site_path)), logical(1))))
        fail(paste("Federated input was not registered by the notebook:", filename))
    }
  }
  # R only checks metadata. It never launches Python or reconstructs its tables.
  # Render-only deliberately uses the prepared snapshot with sources offline.
  fingerprints <- if (federated_only) {
    if (check_sources) manifest$federated_sources else list()
  } else c(manifest$outputs, if (check_sources) manifest$source_fingerprints)
  for (item in fingerprints) {
    exists <- file.exists(item$path)
    if (isTRUE(item$missing)) {
      if (exists) fail(paste("A previously missing source is now present:", item$path))
    } else {
      info <- file.info(item$path)
      if (!exists || is.na(info$size) || info$size != item$bytes ||
          abs(as.numeric(info$mtime) - item$mtime_ns / 1e9) > 1e-6)
        fail(paste("Prepared data/source is missing or changed:", item$path))
    }
  }
  manifest
}

# Figure groups toggled from figure_run.R: the prepared jobs each group needs,
# and the export folder (relative to <fig_root>/ADT_figures) its PDFs are written to.
# Manuscript composites are built from member panels, so a group prepares every
# job contributing a member even when only the composite PDF is retained.
FIGURE_GROUPS <- list(
  cohort = list(jobs = c("adt__platinum", "cohort_overview", "federated"), prefix = "01_cohort/"),
  llm = list(jobs = "adt__platinum", prefix = "02_llm/"),
  cohort_sensitivity = list(jobs = c("adt__platinum", "cohort_overview"),
    prefix = "03_univariate/cohort_sensitivity/"),
  federated_univariable = list(jobs = "federated", prefix = "03_univariate/federated/"),
  federated_multivariable = list(jobs = "federated", prefix = "04_multivariate/federated/"),
  transfer_survival = list(jobs = "federated", prefix = "05_transfer_survival/"),
  transfer_checklists = list(jobs = "federated", prefix = "06_transfer_checklists/"),
  nepc_tier_specificity = list(jobs = "nepc_tier_specificity", prefix = "supplement/nepc_tier_specificity/"),
  # Supplementary Figure S7: aggregate export of testing notebook section 04 (reviewer_supplements.R).
  metastatic_transfer = list(jobs = "metastatic_transfer", prefix = "supplement/metastatic_transfer/"),
  # Supplementary Figure S9: notebook 04's XGBoost score vs Gleason / TP53-RB1-PTEN baselines (reviewer_supplements.R).
  clinical_baselines = list(jobs = "clinical_baselines", prefix = "supplement/clinical_baselines/"),
  # Main Figure 6 (formerly "6 v2"): notebook manuscript/05_IHC_v2 compiled panels (reviewer_supplements.R).
  # Retired 2026-12-16: ihc_validation (original Figure 6), avpc_criteria (S8), adjustment_terms (S10).
  ihc_validation_v2 = list(jobs = "ihc_validation_v2", prefix = "main/ihc_validation_v2/"),
  # Alternate Figure 6 restricted to patients with documented staining (same notebook, tested_subset/ exports).
  ihc_validation_tested = list(jobs = "ihc_validation_tested", prefix = "main/ihc_validation_tested/"))
# Groups with their own aggregate-only renderer, outside notebook 06's prepared manifest.
STANDALONE_FIGURE_GROUPS <- c("nepc_tier_specificity","metastatic_transfer","clinical_baselines","ihc_validation_v2",
  "ihc_validation_tested")

run_cached_figure_workflow <- function(config, pipeline_path, stage = "all",
    prepare_workers = 1L, render_workers = 2L, dpi = 200, pdf = FALSE,
    prepare_overwrite = FALSE, render_overwrite = FALSE,
    metastatic_config = NULL, forest_config = NULL, federated_config = NULL,
    groups = names(FIGURE_GROUPS), manuscript_only = TRUE) {
  stage <- match.arg(stage, c("all", "prepare", "render"))
  unknown <- setdiff(groups, names(FIGURE_GROUPS))
  if (length(unknown)) stop("Unknown figure group(s): ", paste(unknown, collapse = ", "))
  if (!length(groups)) stop("No figure groups are enabled.")
  tiers <- NULL
  if("nepc_tier_specificity" %in% groups) {
    source(file.path(dirname(pipeline_path),"nepc_tier_specificity.R"),local=TRUE)
    tiers <- run_nepc_tier_workflow(config,stage,dirname(pipeline_path),
      prepare_overwrite=prepare_overwrite,render_overwrite=render_overwrite,dpi=dpi)
    groups <- setdiff(groups,"nepc_tier_specificity")
    if(!length(groups)) return(invisible(list(tiers=tiers)))
  }
  reviewer <- list()
  for(key in intersect(c("metastatic_transfer","clinical_baselines","ihc_validation_v2","ihc_validation_tested"),groups)) {
    source(file.path(dirname(pipeline_path),"reviewer_supplements.R"),local=TRUE)
    reviewer[[key]] <- run_reviewer_supplement_workflow(config,key,stage,dirname(pipeline_path),
      prepare_overwrite=prepare_overwrite,render_overwrite=render_overwrite,dpi=dpi)
    groups <- setdiff(groups,key)
  }
  if(!length(groups)) return(invisible(list(tiers=tiers,reviewer=reviewer)))
  # Archiving/flattening sweeps the whole export tree, so only a full run does it.
  all_groups <- setequal(groups, setdiff(names(FIGURE_GROUPS),STANDALONE_FIGURE_GROUPS))
  started <- proc.time()[["elapsed"]]
  for (name in c("data_root", "cache_root", "fig_root"))
    config[[name]] <- figure_absolute_path(config[[name]])
  retained_exports <- figure_retained_exports(pipeline_path)
  selected_exports <- if (isTRUE(manuscript_only)) manuscript_renders_plan()$source else retained_exports
  if (identical(config$cache_root, config$fig_root) ||
      startsWith(config$cache_root, paste0(config$fig_root, "/")) ||
      startsWith(config$fig_root, paste0(config$cache_root, "/")))
    stop("COMPASS_FIGURE_DATA_ROOT and COMPASS_FIG_ROOT must be separate, non-nested directories; keep caches in data.")
  dir.create(config$cache_root, recursive = TRUE, showWarnings = FALSE)
  manifest <- figure_notebook_manifest(config, check_sources = stage != "render")
  if (all_groups && !isTRUE(manuscript_only)) {
    figure_archive_legacy_receipts(config$fig_root, config$cache_root)
    figure_flatten_export_layout(config$fig_root)
  }
  old <- options(compass.figure_data_manifest = manifest)
  on.exit(options(old), add = TRUE)
  runtime <- list(R = as.character(getRversion()), packages = vapply(
    c("ggplot2", "survival", "survminer", "mgcv", "dplyr", "tidyr", "readr", "ggrepel", "scales", "stringr"),
    function(x) as.character(utils::packageVersion(x)), character(1)),
    code = unname(tools::md5sum(list.files(dirname(pipeline_path), pattern = "\\.R$", full.names = TRUE))),
    fig_root = config$fig_root, manuscript_only = manuscript_only, selected_exports = selected_exports,
    combined_km_landmark = figure_overview_km_landmark(),
    transfer_display = manuscript_transfer_settings(), mean_auc_display = figure_mean_auc_display(),
    typography = FIGURE_TYPOGRAPHY,
    subtype_label_variant = if (exists("subtype_label_variant", mode = "function")) subtype_label_variant() else "default",
    resolved_font = FIGURE_FONT)
  # Only a joint run depends on both snapshots. Transfer-only runs still work without S9.
  transfer_alternates <- NULL
  if(isTRUE(manuscript_only) && "transfer_survival" %in% groups && !is.null(reviewer$clinical_baselines)) {
    clinical <- readRDS(reviewer$clinical_baselines$snapshot)
    transfer_alternates <- function(main) clinical_transfer_alternates(main,clinical)
  }
  jobs <- list()
  if (!identical(config$scope, "federated")) {
    for (cohort in config$cohorts) for (endpoint in config$endpoints) {
      name <- paste(cohort, endpoint, sep = "__")
      signature <- figure_object_hash(list(manifest$cells[[name]], runtime))
      jobs[[name]] <- list(name = name, cohort = cohort, endpoint = endpoint, signature = signature,
        directory = file.path(config$cache_root, "scenes", name, signature))
    }
  }
  federated_enabled <- isTRUE(config$federated) && (identical(config$scope, "federated") ||
    ("adt" %in% config$cohorts && "platinum" %in% config$endpoints))
  if (federated_enabled) {
    signature <- figure_object_hash(list(manifest$federated, runtime,
      if(!is.null(transfer_alternates)) clinical$signature))
    jobs$federated <- list(name = "federated", signature = signature,
      directory = file.path(config$cache_root, "scenes", "federated", signature))
  }
  if (!identical(config$scope, "federated") && "adt" %in% config$cohorts && "platinum" %in% config$endpoints) {
    # Figure 3 cohort sensitivity also consumes the canonical ADT/platinum cohort-forest inputs,
    # so changes to either the overview tables or those model results must
    # invalidate this job's prepared manuscript scene.
    signature <- figure_object_hash(list(manifest$cohort_overview$key,
      manifest$cells[["adt__platinum"]],runtime))
    jobs$cohort_overview <- list(name = "cohort_overview", signature = signature,
      directory = file.path(config$cache_root, "scenes", "cohort_overview", signature))
  }
  wanted_jobs <- unique(unlist(lapply(FIGURE_GROUPS[groups], `[[`, "jobs")))
  jobs <- jobs[intersect(names(jobs), wanted_jobs)]
  if (!length(jobs)) stop("No prepared figure jobs are available for groups: ", paste(groups, collapse = ", "))
  build_job <- function(job) {
    if (!is.null(manifest$errors[[job$name]])) stop(manifest$errors[[job$name]])
    # Optional missing federation inputs produce a reported skip, not an empty
    # completion marker. A later delivery is picked up by source fingerprints.
    if (job$name == "cohort_overview") {
      source(file.path(dirname(pipeline_path), "figure_supplements.R"), local = TRUE)
      build <- function() render_cohort_overview(manifest, config, forest_config)
    } else if (job$name == "federated") {
      inputs <- federated_config$results
      if (stage != "render" && any(!file.exists(inputs))) {
        warning("Federated supplement skipped; missing: ", paste(inputs[!file.exists(inputs)], collapse = ", "))
        return(list(skipped = TRUE))
      }
      build <- function() render_federated_supplement(config$data_root, config$fig_root,
        federated_config$results, dpi = dpi, overwrite = TRUE,
        transfer_no_dfci_dir = federated_transfer_no_dfci_dir(config),
        figure_data_dir = federated_figure_data_dir(config))
    } else {
      build <- function() {
        message("Preparing figure set: ", job$name)
        generate_figures(job$cohort, config$data_root, config$fig_root,
          endpoint = job$endpoint, llm_annotations_path = config$classifier_path,
          overwrite = TRUE, save_pdf = FALSE, show = FALSE,
          metastatic_supplement = if (config$metastatic) metastatic_config else NULL,
          cohort_forest_config = forest_config,
          federated_path = if (job$name == "adt__platinum") config$federated_path else NULL,
          progress = function(event, detail) {
            if (event %in% c("stage", "panel_done")) message(job$name, ": ", detail)
          })
      }
    }
    if (stage == "render") {
      m <- figure_scene_manifest(job$directory, job$signature)
      if (is.null(m)) stop("Missing/stale prepared figures for ", job$name, "; run all or prepare.")
      return(m)
    }
    prepare_figure_scenes(job$directory, job$signature, build, force = prepare_overwrite,
      manuscript_root=if(job$name %in% c("adt__platinum","cohort_overview","federated"))
        figure_arm_root(config$fig_root,"ADT") else NULL, include_internal=FALSE,
      selected_exports=if (isTRUE(manuscript_only)) selected_exports else NULL,
      transfer_alternates=if(job$name=="federated") transfer_alternates else NULL)
  }
  # Only pending jobs warm tables. A resumed all-mode run reads no patient
  # Parquet at all when every scene snapshot is current.
  if (stage != "render") {
    pending <- Filter(function(job) !job$name %in% c("federated", "cohort_overview") &&
      is.null(manifest$errors[[job$name]]) &&
      (prepare_overwrite || is.null(figure_scene_manifest(job$directory, job$signature))), jobs)
    for (arm in unique(vapply(pending, function(job) cohort_arm(job$cohort), character(1)))) {
      source_path <- manifest$arms[[arm]]$source
      invisible(figure_prepared_table(source_path, "patients"))
    }
    invisible(gc())
  }
  prepared <- figure_parallel(jobs, build_job, prepare_workers)
  names(prepared) <- names(jobs)
  failures <- unlist(lapply(names(prepared), function(name) {
    if (!is.null(prepared[[name]]$error)) paste(name, prepared[[name]]$error, sep = ": ")
  }))
  clear_read_cache()
  invisible(gc())
  render_results <- list()
  if (stage != "prepare") {
    tasks <- unlist(lapply(prepared, function(m) {
      if (is.null(m$scenes)) return(list())
      lapply(m$scenes, function(scene) list(scene = scene, signature = m$signature))
    }), recursive = FALSE)
    prefixes <- vapply(FIGURE_GROUPS[groups], `[[`, character(1), "prefix")
    adt_root <- paste0(figure_arm_root(config$fig_root, "ADT"), "/")
    tasks <- Filter(function(task) {
      destination <- task$scene$destination
      figure_retained_image(destination, config$fig_root, ".pdf", selected_exports) &&
        any(startsWith(substring(destination, nchar(adt_root) + 1L), prefixes))
    }, tasks)
    if (isTRUE(manuscript_only)) {
      tasks <- lapply(tasks, function(task) {
        task$scene$source_destination <- task$scene$destination
        task$scene$destination <- figure_manuscript_destination(task$scene$destination, config$fig_root)
        task
      })
      destinations <- vapply(tasks, function(task) task$scene$destination, character(1))
      if (anyDuplicated(destinations)) stop("Duplicate manuscript output destination: ", destinations[anyDuplicated(destinations)])
    }
    tasks <- lapply(tasks, function(task) { task$pdf <- FALSE; task })
    message("Rendering/checking ", length(tasks), " panels with ", render_workers, " workers ...")
    completed <- if (render_overwrite) rep(FALSE, length(tasks)) else
      vapply(tasks, function(task) figure_scene_complete(task$scene, task$signature, dpi, task$pdf), logical(1))
    render_results <- lapply(tasks, function(task) list(stem = task$scene$stem, rendered = 0L))
    message(sum(completed), " panels already current; ", sum(!completed), " need rendering.")
    render_results[!completed] <- figure_parallel(tasks[!completed], function(task) {
      result <- tryCatch(render_figure_scene(task$scene, task$signature, dpi, task$pdf, render_overwrite),
        error = function(e) stop(task$scene$stem, " (", task$scene$width, " x ",
          task$scene$height, " in): ", conditionMessage(e), call. = FALSE))
      message(if (result$rendered) "Saved " else "Reused ", result$stem)
      result
    }, render_workers)
    failures <- c(failures, unlist(lapply(render_results, `[[`, "error")))
  }
  message(sprintf("Figure workflow finished in %.1fs (%s).", proc.time()[["elapsed"]] - started, stage))
  if (length(failures)) stop("Figure workflow failures:\n", paste(failures, collapse = "\n"))
  if(stage != "prepare") {
    manuscript_publish_scenes(config,prepared,tasks)
    figure_archive_removed_supplements(config,groups)
    if (!isTRUE(manuscript_only)) figure_archive_retired_transfer_checklists(config,prepared)
    if (all_groups && !isTRUE(manuscript_only)) figure_archive_old_exports(config,prepared)
    if (!isTRUE(manuscript_only)) figure_write_catalog(config,prepared)
  }
  invisible(list(prepared = prepared, rendered = render_results, tiers=tiers, reviewer=reviewer))
}
