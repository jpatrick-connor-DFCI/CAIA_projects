# Notebook 04: raw-score validation of union and exclusive NEPC tiers (Supplementary Figure S8; S6 until the
# 2026-12-16 reorder, before that S7/S8).
# Notebook 04 exports six contrasts; S8 drops tiers from the top (tier 1 first), so the remaining contrasts test
# whether the score detects edge-case NEPC once the clearest cases are removed. The mirror (tiers 1–2 excluding
# tier 3; tier 1 excluding tiers 2–3; S6a, briefly S8a) was retired 2026-12-16; its PDFs and data folder are
# archived on the next render.
NEPC_TIER_CONTRASTS <- c(t1_t2_t3="Tiers 1–3", t2_t3_no_t1="Tiers 2+3; no tier 1",
  t1_only="Tier 1 only", t2_only="Tier 2 only", t3_no_t1_t2="Tier 3 only",
  t1_t2_no_t3="Tiers 1+2; no tier 3")
NEPC_TIER_SHOWN <- c(t1_t2_t3="Tiers 1–3", t2_t3_no_t1="Tiers 2–3; excluding tier 1",
  t3_no_t1_t2="Tier 3; excluding tiers 1–2")
NEPC_TIER_FILENAME <- "S8_nepc_tier_specificity.pdf"
NEPC_TIER_RETIRED_A <- c(pdf="S6a_nepc_tier_specificity_excluding_tier3.pdf",
  pdf_s8a="S8a_nepc_tier_specificity_excluding_tier3.pdf",data="nepc_tier_specificity_excluding_tier3")
NEPC_TIER_FIGURES <- list(
  S8=list(shown=NEPC_TIER_SHOWN,filename=NEPC_TIER_FILENAME,data="nepc_tier_specificity",
    title="Supplementary Figure S8. NEPC tier specificity of the frozen no-DFCI XGBoost NEPC tiers 1–3 risk score, excluding the more specific tiers.",
    contrasts=paste("Three contrasts versus non-NEPC at ADT days 0 and 180: tiers 1–3; tiers 2–3 excluding anyone ever tier 1;",
      "tier 3 excluding anyone ever tier 1 or 2. Excluding the more specific tiers leaves edge-case NEPC, a harder task than the",
      "widening tier 1, tiers 1–2 and tiers 1–3 endpoints shown in Figure 5a.",
      "Notebook 04 also exports tier 2 only, tiers 1–2 excluding tier 3 and tier 1 excluding tiers 2–3 (not shown).")))
NEPC_TIER_ALL_SHOWN <- unique(unlist(lapply(NEPC_TIER_FIGURES,function(f) names(f$shown))))

nepc_tier_tables <- function(tables) {
  columns <- list(summary=c("n","events","hr_per_sd","hr_lo","hr_hi","p_wald","cox_note"),
    auc=c("n","events","mean_auc","mean_auc_lo","mean_auc_hi","auc_bootstrap_valid",
      "n_auc_horizons_requested","n_auc_horizons_valid","auc_start_days","auc_end_days","note"),
    counts=c("n_scored","n","events","n_case_history","n_non_nepc_controls","excluded_other_tier",
      "excluded_missing_labels","excluded_untiered_nepc"))
  for(name in names(columns)) {
    d <- tables[[name]]
    keys <- c("cohort","landmark_days","outcome")
    if(!all(c(keys,columns[[name]]) %in% names(d))) stop("Missing columns in tier-specificity ",name)
    if(anyNA(d[keys]) || anyDuplicated(d[keys])) stop("Invalid tier-specificity analysis keys: ",name)
    if(any(d$cohort!="all") || any(!d$landmark_days %in% c(0,180)) ||
       any(!d$outcome %in% names(NEPC_TIER_CONTRASTS))) stop("Unexpected tier-specificity population")
    if(nrow(d)!=2L*length(NEPC_TIER_CONTRASTS)) stop("Incomplete tier-specificity exports; rerun notebook 04")
    if(any(!is.finite(d$n) | d$n<0)) stop("Invalid tier-specificity counts")
  }
  keys <- c("cohort","landmark_days","outcome")
  m <- merge(tables$summary,tables$counts,by=keys)
  if(any(m$n.x!=m$n.y | m$events.x!=m$events.y | m$n_case_history+m$n_non_nepc_controls!=m$n.x))
    stop("Tier-specificity counts disagree")
  m <- merge(tables$summary,tables$auc,by=keys)
  if(any(m$n.x!=m$n.y | m$events.x!=m$events.y)) stop("Tier-specificity AUC population disagrees")
  d <- tables$summary
  if(any(!is.finite(d$events) | d$events<0 | d$events>d$n) ||
     any(d$p_wald<0 | d$p_wald>1,na.rm=TRUE)) stop("Invalid event counts or p-values")
  for(spec in list(list(d=tables$auc,lo="mean_auc_lo",hi="mean_auc_hi"),
                  list(d=tables$summary,lo="hr_lo",hi="hr_hi"))) {
    lo <- spec$d[[spec$lo]]; hi <- spec$d[[spec$hi]]
    if(any(is.finite(lo)!=is.finite(hi)) || any(lo>hi,na.rm=TRUE)) stop("Invalid confidence interval")
  }
  for(col in c("mean_auc","mean_auc_lo","mean_auc_hi"))
    if(any(tables$auc[[col]]<0 | tables$auc[[col]]>1,na.rm=TRUE)) stop("AUC outside [0,1]")
  for(col in c("hr_per_sd","hr_lo","hr_hi"))
    if(any(!is.na(tables$summary[[col]]) & (!is.finite(tables$summary[[col]]) | tables$summary[[col]]<=0)))
      stop("Invalid Cox hazard ratio")
  lapply(tables,function(d) d[d$outcome %in% NEPC_TIER_ALL_SHOWN,,drop=FALSE])
}

nepc_tier_shown_tables <- function(tables,shown) lapply(tables,function(d) d[d$outcome %in% names(shown),,drop=FALSE])

# Panel letters sit at the top left of each panel; no panel titles. Decluttered 2026-12-16 like main Figure 6a:
# one y label per tier contrast, headed table columns (estimate (95% CI), P (Wald), Events/N), the Day 0 / Day 180
# key in panel a's header row and no footer.
nepc_tier_panels <- function(tables,shown=NEPC_TIER_SHOWN) {
  tables <- nepc_tier_shown_tables(tables,shown)
  list(
    figure_validation_table_panel(tables$summary,shown,"hr_per_sd","hr_lo","hr_hi",
      "HR per SD (log scale)","HR (95% CI)",log_scale=TRUE,p_column="p_wald",tag="a",key=TRUE,
      positions=c(0,.69,1)),
    figure_validation_table_panel(tables$auc,shown,"mean_auc","mean_auc_lo","mean_auc_hi",
      "Mean AUC(t)","AUC (95% CI)",show_outcomes=FALSE,tag="b",positions=c(0,1)))
}

# Inches on the 10 in canvas: forest a (incl. contrast labels), table a, forest b, table b. The tables are sized
# so the bold headers clear each other (estimate left-aligned; P and Events/N right-aligned).
NEPC_TIER_WIDTHS <- c(3.5,2.75,1.75,2.0)
NEPC_TIER_HEIGHT <- 4.4
nepc_tier_scene <- function(tables,shown=NEPC_TIER_SHOWN) figure_validation_scene(nepc_tier_panels(tables,shown),
  widths=NEPC_TIER_WIDTHS,footer=FALSE)

nepc_tier_caption <- function(figure) c(figure$title,figure$contrasts,figure_adjustment_terms_note(),
  "Excluded-tier status uses original individual flags, checked against Stage-2 cumulative unions, over the entire recorded history including after the target event. These are retrospective conditional analyses, not deployable risk groups.",
  "Controls have no recorded broad NEPC or pathology-tier NEPC. Missing labels and untiered broad NEPC are excluded; absence of a recorded diagnosis does not prove biological absence.",
  "Raw frozen union-NEPC endpoint scores are reused for patients at risk at ADT days 0/180. No score training, LR, train/validation split or cutoff optimization.",
  "Event date is the first dated pathology-tier NEPC union event after excluding unwanted tiers. Prior/undated target events are excluded.",
  "Follow-up follows Figure 5b: patients are censored at death or last contact, whichever came first, and 3,650 days after the landmark; target events after the cap remain censored, not diagnosed negatives. For tiers 1–3 the only difference from Figure 5b is the control group.",
  "a. Full-population score-only Cox HR per population SD, 95% Wald CI and nominal two-sided Wald P without multiplicity correction. HR and mean AUC(t) panels share aligned contrast/landmark rows: within each contrast, ADT day 0 (gold circles) above day 180 (blue triangles). The table beside each panel gives the estimate (95% CI), in a the Wald P, and events/patients (Events/N).",
  "b. Raw-score survival-weighted IPCW mean AUC(t), using the existing federated week-grid estimator: event-time quartiles, at most 25 grid points, at least two supported horizons and >=50% grid coverage. This is not the arithmetic mean of four fixed-horizon AUCs.",
  figure_mean_auc_note(),
  "Patient-bootstrap 95% CIs use a fixed full-cohort grid, with censoring and support re-estimated per resample; at least ten valid draws required. Each cohort may have a different integration window; start/end times, valid horizons and bootstrap counts are exported.",
  "The contrasts share controls and overlap in cases; they are not independent. Horizon controls include patients still event-free at that horizon, including later target cases.",
  "Missing estimates/CIs are labeled. Source tables give exclusion counts, events/patients, integration windows and fit/bootstrap diagnostics. No C-index is plotted.")

run_nepc_tier_workflow <- function(config,stage,script_dir,prepare_overwrite=FALSE,render_overwrite=FALSE,dpi=200) {
  stage <- match.arg(stage,c("all","prepare","render"))
  input <- config$nepc_tier_specificity_path
  if(is.null(input)) input <- file.path(config$data_root,"rhino_data_v3","federated_transfer_adt_no_DFCI","nepc_tier_specificity")
  cache <- file.path(config$cache_root,"nepc_tier_specificity")
  output_root <- config$manuscript_fig_root
  if(is.null(output_root)) output_root <- file.path(config$fig_root,"ADT_figures")
  # Supplementary Figure S8; aggregate tables go to <data root>/supplement/nepc_tier_specificity/.
  output <- file.path(output_root,"supplement","nepc_tier_specificity")
  data_root <- figure_manuscript_data_root(config)
  nested <- function(x,y) identical(figure_absolute_path(x),figure_absolute_path(y)) ||
    startsWith(figure_absolute_path(x),paste0(figure_absolute_path(y),"/"))
  if(nested(input,output_root) || nested(output_root,input) || nested(cache,output_root) || nested(output_root,cache) ||
     nested(data_root,output_root))
    stop("NEPC tier inputs/cache, figure exports and figure data must be separate, non-nested directories")
  dir.create(cache,recursive=TRUE,showWarnings=FALSE)
  snapshot <- file.path(cache,"prepared.rds")
  if(stage!="render") {
    path <- file.path(input,"figure_manifest.json")
    if(!file.exists(path)) stop("Run the NEPC tier-specificity section of 04_federated_transfer.ipynb first: ",path)
    manifest <- jsonlite::fromJSON(path)
    if(manifest$schema_version!=2L || !identical(manifest$status,"complete") ||
       !setequal(manifest$landmarks,c(0,180)) || !setequal(names(manifest$contrasts),names(NEPC_TIER_CONTRASTS)))
      stop("Invalid NEPC tier manifest")
    if(!identical(manifest$model_family,"xgboost_cox") || !identical(manifest$config,"both") ||
       !identical(manifest$score_endpoint,"nepc_t1_t2_t3")) stop("Unexpected tier-specificity score model or endpoint")
    expected <- c("summary.csv","auc.csv","counts.csv")
    if(!setequal(manifest$files$name,expected) || anyDuplicated(manifest$files$name)) stop("Invalid aggregate-file manifest")
    paths <- file.path(input,manifest$files$name)
    if(any(!file.exists(paths)) || !identical(unname(tools::md5sum(paths)),manifest$files$md5))
      stop("NEPC tier exports changed; rerun the notebook 04 tier-specificity section")
    signature <- list(manifest=unname(tools::md5sum(path)),
      code=unname(tools::md5sum(file.path(script_dir,c("nepc_tier_specificity.R","figure_typography.R","manuscript_data.R")))),
      font=FIGURE_FONT,typography=FIGURE_TYPOGRAPHY,mean_auc_display=figure_mean_auc_display())
    old <- if(file.exists(snapshot)) readRDS(snapshot) else NULL
    if(prepare_overwrite || is.null(old) || !identical(old$signature,signature)) {
      tables <- stats::setNames(lapply(paths,function(p) utils::read.csv(p,stringsAsFactors=FALSE)),
        tools::file_path_sans_ext(manifest$files$name))
      source_tables <- tables
      tables <- nepc_tier_tables(tables)
      prepared <- list(signature=signature,manifest=manifest,tables=tables,source_tables=source_tables,
        plots=lapply(NEPC_TIER_FIGURES,function(f) nepc_tier_scene(tables,f$shown)))
      figure_atomic_rds(prepared,snapshot)
    }
  }
  if(!file.exists(snapshot)) stop("No prepared NEPC tier figure; run final_figure_data_prep.R first")
  prepared <- readRDS(snapshot)
  if(is.null(prepared$source_tables)) stop("Missing manuscript statistics; rerun final_figure_data_prep.R")
  if(!identical(prepared$signature$mean_auc_display,figure_mean_auc_display()))
    stop("Mean AUC(t) display changed; rerun final_figure_data_prep.R with COMPASS_MEAN_AUC_DISPLAY=",figure_mean_auc_display())
  if(prepared$manifest$schema_version!=2L || is.null(prepared$plots) || !setequal(names(prepared$plots),names(NEPC_TIER_FIGURES)) ||
     !setequal(prepared$tables$summary$outcome,NEPC_TIER_ALL_SHOWN))
    stop("Stale tier figure; rerun notebook 04 and figure preparation")
  if(stage!="prepare") {
    dir.create(file.path(output_root,"supplement"),recursive=TRUE,showWarnings=FALSE)
    for(key in names(NEPC_TIER_FIGURES)) {
      figure <- NEPC_TIER_FIGURES[[key]]
      path <- file.path(output_root,"supplement",figure$filename)
      # The single figure keeps the original receipt name (its PDF path is part of the check, so a rename redraws).
      receipt <- file.path(cache,if(key=="S8") "rendered.rds" else paste0("rendered_",key,".rds"))
      signature <- list(prepared=prepared$signature,output=figure_absolute_path(output),
        data=figure_absolute_path(data_root),dpi=dpi,figure=key)
      if(key=="S8") signature$figure <- NULL
      previous <- if(file.exists(receipt)) readRDS(receipt) else NULL
      unchanged <- file.exists(path) && identical(previous$pdf,unname(tools::md5sum(path)))
      if(render_overwrite || !identical(previous$signature,signature) || !unchanged) {
        temporary <- tempfile(".nepc-tier-",tmpdir=dirname(path),fileext=".pdf")
        ggplot2::ggsave(temporary,prepared$plots[[key]],width=FIGURE_MANUSCRIPT_WIDTH,height=NEPC_TIER_HEIGHT,dpi=dpi,device=figure_pdf_device,bg="white")
        if(!file.rename(temporary,path)) stop("Cannot publish NEPC tier figure ",key)
      }
      shown <- nepc_tier_shown_tables(prepared$tables,figure$shown)
      data_out <- file.path(data_root,"supplement",figure$data)
      dir.create(data_out,recursive=TRUE,showWarnings=FALSE)
      for(name in names(shown)) utils::write.csv(shown[[name]],file.path(data_out,paste0(name,".csv")),row.names=FALSE,na="")
      jsonlite::write_json(prepared$manifest,file.path(data_out,"provenance.json"),auto_unbox=TRUE,pretty=TRUE)
      if(key=="S8") {
        # Previous filenames are archived after the renumbered figure is published.
        for(retired in c(file.path(output,"nepc_tiers_excluding_higher.pdf"),
                        # Earlier numbers of this figure (S8 is current again since the 2026-12-16 reorder).
                        file.path(dirname(output),"S6_nepc_tier_specificity.pdf"),
                        file.path(output_root,"manuscript_data","supplement","S6_nepc_tier_specificity"),
                        file.path(dirname(output),"S7_nepc_tier_specificity.pdf"),
                        # Retired mirror (S6a, briefly S8a; 2026-12-16): its PDFs, data folder and manuscript_data bundles.
                        file.path(dirname(output),NEPC_TIER_RETIRED_A[c("pdf","pdf_s8a")]),
                        file.path(data_root,"supplement",NEPC_TIER_RETIRED_A[["data"]]),
                        file.path(output_root,"manuscript_data","supplement",
                          tools::file_path_sans_ext(NEPC_TIER_RETIRED_A[c("pdf","pdf_s8a")])))) if(file.exists(retired)) {
          parent <- file.path(cache,"previous_exports")
          dir.create(parent,showWarnings=FALSE)
          archive <- tempfile("renumbered-",tmpdir=parent)
          dir.create(archive)
          if(!file.rename(retired,file.path(archive,basename(retired)))) stop("Cannot retire ",retired)
        }
        figure_retire_export_data(output,cache)
      }
      writeLines(nepc_tier_caption(figure),file.path(data_out,"caption.txt"))
      figure_atomic_rds(list(signature=signature,pdf=unname(tools::md5sum(path))),receipt)
      panels <- nepc_tier_panels(prepared$tables,figure$shown)
      manuscript_publish_standalone(config,file.path("supplement",figure$filename),
        lapply(panels,`[[`,"plot"),
        c(stats::setNames(shown,paste0("shown_",names(shown))),
          stats::setNames(prepared$source_tables,paste0("source_",names(prepared$source_tables)))),
        file.path(data_out,"caption.txt"),
        list(preparation=prepared$signature,analysis_manifest=prepared$manifest,
          figure_md5=unname(tools::md5sum(path))))
      message("NEPC tier supplement ",key,": ",path)
    }
  }
  invisible(list(snapshot=snapshot,output=output))
}
