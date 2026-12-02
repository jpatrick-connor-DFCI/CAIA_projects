# Notebook 05 aggregate-only manuscript Figure 6. No patient-level inputs or model fits.
# Every notebook 05 outcome, one discrimination map (broad -> specific, AR last).
IHC_FIGURE_OUTCOMES <- c(ihc_any="Any IHC",ne_marker_pos="NE marker-positive",
  ne_pos_ar_neg="NE+/AR- (strict)",ne_marker_pos_wo_ne_pos_ar_neg="NE marker-positive\nwithout NE+/AR-",
  ar_marker_neg="AR marker-negative")
IHC_FIGURE_LANDMARKS <- c(0,180)
IHC_FIGURE_FILES <- c("lr_models.csv","tte_summary.csv","tte_auc.csv","tte_mean_auc.csv","tte_counts.csv",
  "run_meta.json","tte_meta.json")
IHC_FIGURE_TABLES <- c("lr_models","tte_summary","tte_mean_auc","tte_counts")
IHC_FIGURE_FILENAME <- "06_ihc_validation.pdf"

ihc_figure_tables <- function(tables, cohort="all") {
  required <- list(
    # Horizontal coordinate: AUC of the frozen score (no LR fit); out-of-fold LR AUC stays in notebook 05.
    lr_models=c("n","events","auc_raw_score","auc_raw_score_lo","auc_raw_score_hi","note"),
    tte_summary=c("n","events","hr_per_sd","hr_lo","hr_hi","p_wald","cox_converged","cox_note"),
    tte_mean_auc=c("n","events","mean_auc","mean_auc_lo","mean_auc_hi","note"),
    tte_counts=c("n","events"))
  for(name in names(required)) {
    d <- tables[[name]]
    keys <- c("cohort","landmark_days","outcome")
    if(!all(c(keys,required[[name]]) %in% names(d))) stop("Incomplete notebook 05 table: ",name)
    if(anyNA(d[keys]) || anyDuplicated(d[keys])) stop("Missing/duplicate analysis keys in ",name)
    d <- d[d$cohort==cohort & d$landmark_days %in% IHC_FIGURE_LANDMARKS &
      d$outcome %in% names(IHC_FIGURE_OUTCOMES),,drop=FALSE]
    if(nrow(d)!=length(IHC_FIGURE_LANDMARKS)*length(IHC_FIGURE_OUTCOMES)) stop("Missing outcome or landmark in ",name,
      "; rerun notebook 05 for days 0 and 180")
    if(any(!is.finite(d$n) | d$n<0)) stop("Invalid population counts in ",name)
    # Keep fit/bootstrap/eligibility diagnostics alongside the plotted values.
    diagnostics <- switch(name,
      lr_models=character(0),
      tte_summary=c("p_lrt","significant"),
      tte_mean_auc=c("auc_bootstrap_valid","n_auc_horizons_requested","n_auc_horizons_valid",
        "auc_start_days","auc_end_days"),
      tte_counts=c("n_scored","censored","n_event_after_censor","n_death_censored",
        "excluded_missing_score","excluded_missing_followup","excluded_no_followup_after_landmark",
        "excluded_prior_event","excluded_undated_event"))
    # Source exports for the manuscript contain no concordance columns.
    tables[[name]] <- d[,unique(c(keys,required[[name]],intersect(diagnostics,names(d)))),drop=FALSE]
  }
  for(name in names(required)) {
    d <- tables[[name]]
    if(any(!is.finite(d$events) | d$events<0 | d$events>d$n)) stop("Invalid event counts in ",name)
  }
  keys <- c("cohort","landmark_days","outcome")
  matched <- merge(tables$tte_summary,tables$tte_counts,by=keys)
  if(any(matched$n.x!=matched$n.y | matched$events.x!=matched$events.y)) stop("Survival counts disagree")
  matched <- merge(tables$tte_mean_auc,tables$tte_summary,by=keys)
  if(any(matched$n.x!=matched$n.y | matched$events.x!=matched$events.y))
    stop("Mean AUC(t) population disagrees with Cox population")
  check_interval <- function(d,estimate,lo,hi,probability=FALSE) {
    x <- d[[estimate]]; a <- d[[lo]]; b <- d[[hi]]
    if(any(is.infinite(x) | is.infinite(a) | is.infinite(b)) ||
       any(is.finite(a) != is.finite(b)) || any(a>b,na.rm=TRUE)) stop("Invalid intervals for ",estimate)
    if(probability && any(c(x,a,b)<0 | c(x,a,b)>1,na.rm=TRUE)) stop("AUC outside [0,1]")
    if(!probability && any(c(x,a,b)<=0,na.rm=TRUE)) stop("Nonpositive hazard ratio")
  }
  check_interval(tables$lr_models,"auc_raw_score","auc_raw_score_lo","auc_raw_score_hi",TRUE)
  check_interval(tables$tte_mean_auc,"mean_auc","mean_auc_lo","mean_auc_hi",TRUE)
  check_interval(tables$tte_summary,"hr_per_sd","hr_lo","hr_hi")
  p <- tables$tte_summary$p_wald
  if(any(!is.na(p) & (!is.finite(p) | p<0 | p>1))) stop("Invalid Cox p-value")
  tables[names(required)]
}

# Pair aggregate estimates by analysis key, never by source row order. Binary
# and survival populations can differ, so carry both sets of denominators.
ihc_discrimination_data <- function(tables) {
  keys <- c("cohort","landmark_days","outcome")
  binary <- tables$lr_models[,c(keys,"auc_raw_score","auc_raw_score_lo","auc_raw_score_hi","n","events")]
  names(binary)[names(binary)=="n"] <- "binary_n"
  names(binary)[names(binary)=="events"] <- "binary_events"
  survival <- tables$tte_mean_auc[,c(keys,"mean_auc","mean_auc_lo","mean_auc_hi","n","events")]
  names(survival)[names(survival)=="n"] <- "survival_n"
  names(survival)[names(survival)=="events"] <- "survival_events"
  hr <- tables$tte_summary[,c(keys,"hr_per_sd","hr_lo","hr_hi","p_wald")]
  d <- merge(merge(binary,survival,by=keys,all=TRUE),hr,by=keys,all=TRUE)
  d <- d[order(match(d$outcome,names(IHC_FIGURE_OUTCOMES)),d$landmark_days),,drop=FALSE]
  d$landmark <- factor(paste("Day",d$landmark_days),levels=c("Day 0","Day 180"))
  d$plottable <- is.finite(d$auc_raw_score) & is.finite(d$mean_auc)
  d$note <- vapply(seq_len(nrow(d)),function(i) {
    unavailable <- character()
    for(metric in c("auc_raw_score","mean_auc")) {
      label <- if(metric=="auc_raw_score") "Binary AUC" else "Mean AUC(t)"
      if(!is.finite(d[[metric]][i])) unavailable <- c(unavailable,paste(label,"not estimable")) else
        if(!all(is.finite(c(d[[paste0(metric,"_lo")]][i],d[[paste0(metric,"_hi")]][i]))))
          unavailable <- c(unavailable,paste(label,"CI unavailable"))
    }
    if(!d$plottable[i]) {
      if(is.finite(d$auc_raw_score[i])) unavailable <- c(unavailable,sprintf("Binary AUC = %.2f",d$auc_raw_score[i]))
      if(is.finite(d$mean_auc[i])) unavailable <- c(unavailable,sprintf("Mean AUC(t) = %.2f",d$mean_auc[i]))
    }
    paste(unavailable,collapse="; ")
  },character(1))
  d
}

IHC_LANDMARK_COLORS <- c(`Day 0`="#B58900",`Day 180`="#0072B2")
IHC_LANDMARK_SHAPES <- c(`Day 0`=16,`Day 180`=17)
IHC_FIGURE_SIZE <- c(width=15,height=11.6)

ihc_discrimination_panel <- function(d,outcome,tag) {
  d <- d[d$outcome==outcome,,drop=FALSE]
  points <- d[d$plottable,,drop=FALSE]
  # A connector requires both estimates at both landmarks. It is not a
  # patient trajectory or a test of the difference between landmarks.
  connector <- if(nrow(points)==2L) points else points[FALSE,,drop=FALSE]
  p <- ggplot2::ggplot(points,ggplot2::aes(auc_raw_score,mean_auc,color=landmark,shape=landmark)) +
    ggplot2::geom_vline(xintercept=.5,linetype="dashed",color="grey65",linewidth=.4) +
    ggplot2::geom_hline(yintercept=.5,linetype="dashed",color="grey65",linewidth=.4) +
    ggplot2::geom_path(data=connector,ggplot2::aes(group=1),color="grey65",linewidth=.55) +
    ggplot2::geom_errorbar(ggplot2::aes(xmin=auc_raw_score_lo,xmax=auc_raw_score_hi),
      orientation="y",width=.025,linewidth=.6,na.rm=TRUE) +
    ggplot2::geom_errorbar(ggplot2::aes(ymin=mean_auc_lo,ymax=mean_auc_hi),
      width=.025,linewidth=.6,na.rm=TRUE) +
    ggplot2::geom_point(size=3,na.rm=TRUE) +
    ggplot2::scale_color_manual(values=IHC_LANDMARK_COLORS,limits=names(IHC_LANDMARK_COLORS),drop=FALSE) +
    ggplot2::scale_shape_manual(values=IHC_LANDMARK_SHAPES,limits=names(IHC_LANDMARK_SHAPES),drop=FALSE) +
    ggplot2::scale_x_continuous(limits=c(0,1),breaks=seq(0,1,.25),expand=ggplot2::expansion(.025)) +
    ggplot2::scale_y_continuous(limits=c(0,1),breaks=seq(0,1,.25),expand=ggplot2::expansion(.025)) +
    ggplot2::coord_fixed() +
    ggplot2::labs(title=paste(tag,IHC_FIGURE_OUTCOMES[[outcome]]),
      x="Binary risk-score AUC",y="Survival mean AUC(t)") +
    ggplot2::theme_classic() + figure_font_theme() +
    ggplot2::theme(legend.position="none",plot.margin=ggplot2::margin(8,12,4,10))
  list(plot=p,data=d,connector=connector)
}

ihc_outcome_summary <- function(d) {
  lines <- vapply(seq_len(nrow(d)),function(i) {
    hr <- if(!is.finite(d$hr_per_sd[i])) "HR not estimable" else
      if(all(is.finite(c(d$hr_lo[i],d$hr_hi[i])))) sprintf("HR/SD %.2f (%.2f–%.2f)",d$hr_per_sd[i],d$hr_lo[i],d$hr_hi[i]) else
        sprintf("HR/SD %.2f (CI unavailable)",d$hr_per_sd[i])
    p <- if(is.finite(d$p_wald[i])) paste0("P = ",format.pval(d$p_wald[i],digits=2,eps=1e-4)) else "P unavailable"
    counts <- sprintf("%s: binary %s/%s; survival %s/%s",d$landmark[i],
      format(d$binary_events[i],trim=TRUE,big.mark=","),format(d$binary_n[i],trim=TRUE,big.mark=","),
      format(d$survival_events[i],trim=TRUE,big.mark=","),format(d$survival_n[i],trim=TRUE,big.mark=","))
    paste0(counts,"\n",hr,"; ",p,if(nzchar(d$note[i])) paste0("\n",d$note[i]) else "")
  },character(1))
  grid::grobTree(grid::textGrob(lines,x=.05,y=c(.96,.46),hjust=0,vjust=1,
    gp=figure_text_gpar("body",col="#404040")))
}

ihc_map_guide <- function() grid::grobTree(
  grid::textGrob("Reading the discrimination map",x=.07,y=.92,hjust=0,gp=figure_text_gpar("title")),
  grid::pointsGrob(x=c(.10,.10),y=c(.81,.73),pch=IHC_LANDMARK_SHAPES,
    size=grid::unit(3,"mm"),gp=grid::gpar(col=IHC_LANDMARK_COLORS)),
  grid::textGrob(c("Day 0","Day 180"),x=.16,y=c(.81,.73),hjust=0,gp=figure_text_gpar()),
  grid::textGrob(paste(c(
    "Further right: higher binary discrimination.",
    "Further up: higher survival discrimination.",
    "Dashed lines mark AUC = 0.5.",
    "",
    "Crossbars: separate marginal 95% CIs,",
    "not a joint confidence region.",
    "",
    "The line links landmark analyses;",
    "it does not track individual patients.",
    "",
    "Below each map: events/patients and",
    "Cox HR per SD (95% CI), with Wald P.",
    "Binary and survival populations can differ."),collapse="\n"),
    x=.07,y=.63,hjust=0,vjust=1,gp=figure_text_gpar("body",lineheight=1.25)))

ihc_figure_scene <- function(tables) {
  d <- ihc_discrimination_data(tables)
  panels <- lapply(seq_along(IHC_FIGURE_OUTCOMES),function(i)
    ihc_discrimination_panel(d,names(IHC_FIGURE_OUTCOMES)[i],letters[i]))
  grobs <- lapply(panels,function(p) figure_plot_grob(p$plot))
  # Common axes and plot dimensions keep the five maps directly comparable.
  heights <- do.call(grid::unit.pmax,lapply(grobs,function(g) g$heights))
  widths <- do.call(grid::unit.pmax,lapply(grobs,function(g) g$widths))
  cards <- lapply(seq_along(panels),function(i) {
    grobs[[i]]$heights <- heights; grobs[[i]]$widths <- widths
    gridExtra::arrangeGrob(grobs[[i]],ihc_outcome_summary(panels[[i]]$data),
      ncol=1,heights=grid::unit.c(grid::unit(1,"null"),grid::unit(1.25,"in")))
  })
  gridExtra::arrangeGrob(grobs=c(cards,list(ihc_map_guide())),ncol=3,
    top=grid::textGrob("Transferred risk score: discrimination across IHC findings",gp=figure_text_gpar("title")))
}

run_ihc_validation_workflow <- function(config,stage,script_dir,
    prepare_overwrite=FALSE,render_overwrite=FALSE,dpi=200) {
  stage <- match.arg(stage,c("all","prepare","render"))
  input <- config$ihc_validation_path
  if(is.null(input)) input <- file.path(config$data_root,"ihc_extraction","lr")
  cohort <- config$ihc_validation_cohort
  if(is.null(cohort)) cohort <- "all"
  output_root <- config$manuscript_fig_root
  if(is.null(output_root)) output_root <- file.path(config$fig_root,"ADT_figures")
  cache <- file.path(config$cache_root,"ihc_validation")
  absolute <- function(x) normalizePath(x,mustWork=FALSE)
  nested <- function(x,y) identical(absolute(x),absolute(y)) || startsWith(absolute(x),paste0(absolute(y),"/"))
  data_root <- figure_manuscript_data_root(config)
  if(nested(cache,output_root) || nested(output_root,cache) || nested(input,output_root) || nested(output_root,input) ||
     nested(data_root,output_root))
    stop("IHC inputs/caches, figure exports and figure data must be separate, non-nested directories")
  dir.create(cache,recursive=TRUE,showWarnings=FALSE)
  snapshot <- file.path(cache,"prepared.rds")
  if(stage!="render") {
    receipt_path <- file.path(input,"figure_manifest.json")
    if(!file.exists(receipt_path)) stop("Run all of 05_LR_for_IHC.ipynb, including its figure export cell: missing ",receipt_path)
    manifest <- jsonlite::fromJSON(receipt_path)
    if(!identical(manifest$status,"complete")) stop("Incomplete notebook 05 figure export")
    if(manifest$schema_version!=2L) stop("Stale notebook 05 export (no mean AUC(t)); rerun 05_LR_for_IHC.ipynb through its figure export cell")
    required <- IHC_FIGURE_FILES
    if(!setequal(manifest$files$name,required) || anyDuplicated(manifest$files$name)) stop("Invalid notebook 05 figure manifest")
    paths <- file.path(input,manifest$files$name)
    if(any(!file.exists(paths)) || !identical(unname(tools::md5sum(paths)),manifest$files$md5))
      stop("Notebook 05 exports changed; rerun notebook 05 and its final figure export cell")
    lr_meta <- jsonlite::fromJSON(file.path(input,"run_meta.json"))
    tte_meta <- jsonlite::fromJSON(file.path(input,"tte_meta.json"))
    for(key in c("cohorts","landmarks","min_events","n_bootstrap","seed"))
      if(!identical(lr_meta[[key]],tte_meta[[key]])) stop("LR and survival settings disagree: ",key)
    if(!identical(tte_meta$alpha,.05)) stop("Figure significance labels require alpha=0.05")
    expected_population <- if(isTRUE(tte_meta$oncopanel_only))
      "scored patients in the prostate OncoPanel cohort (step-2 specimen CSV)" else "every scored patient"
    if(!identical(lr_meta$population,expected_population)) stop("LR and survival population settings disagree")
    if(!grepl("strict",lr_meta$ne_pos_ar_neg_rule,fixed=TRUE) || !grepl("strict",tte_meta$ne_pos_ar_neg_rule,fixed=TRUE))
      stop("Rerun 05_LR_for_IHC.ipynb with the strict NE+/AR- outcome")
    signature <- list(inputs=manifest$files,cohort=cohort,
      code=unname(tools::md5sum(file.path(script_dir,c("ihc_validation.R","figure_typography.R")))),
      typography=FIGURE_TYPOGRAPHY,font=FIGURE_FONT)
    old <- if(file.exists(snapshot)) readRDS(snapshot) else NULL
    if(prepare_overwrite || is.null(old) || !identical(old$signature,signature)) {
      names <- IHC_FIGURE_TABLES
      tables <- stats::setNames(lapply(names,function(name)
        utils::read.csv(file.path(input,paste0(name,".csv")),check.names=FALSE,stringsAsFactors=FALSE)),names)
      tables <- ihc_figure_tables(tables,cohort)
      prepared <- list(signature=signature,tables=tables,lr_meta=lr_meta,tte_meta=tte_meta,
        plots=list(main=ihc_figure_scene(tables)))
      temporary <- tempfile("ihc-",tmpdir=cache)
      saveRDS(prepared,temporary)
      if(!file.rename(temporary,snapshot)) stop("Could not publish IHC figure snapshot")
    }
  }
  if(!file.exists(snapshot)) stop("No prepared IHC figure; run final_figure_data_prep.R first")
  prepared <- readRDS(snapshot)
  if(is.null(prepared$tables$tte_mean_auc)) stop("Stale IHC figure snapshot; rerun final_figure_data_prep.R")
  if(stage!="prepare") {
    dir.create(output_root,recursive=TRUE,showWarnings=FALSE)
    receipt <- file.path(cache,"rendered.rds")
    previous <- if(file.exists(receipt)) readRDS(receipt) else NULL
    signature <- list(prepared=prepared$signature,output=absolute(output_root),data=absolute(data_root),dpi=dpi)
    files <- character()
    for(part in "main") {
      # Manuscript Figure 6; aggregate tables go to <data root>/main/ihc_validation/.
      output <- file.path(output_root,part,"ihc_validation")
      dir.create(file.path(output_root,part),recursive=TRUE,showWarnings=FALSE)
      path <- file.path(output_root,part,IHC_FIGURE_FILENAME)
      unchanged <- file.exists(path) && identical(previous$files[[part]],unname(tools::md5sum(path)))
      if(render_overwrite || !identical(previous$signature,signature) || !unchanged) {
        temporary <- tempfile(".ihc-",tmpdir=dirname(path),fileext=".pdf")
        ggplot2::ggsave(temporary,prepared$plots[[part]],width=IHC_FIGURE_SIZE[["width"]],height=IHC_FIGURE_SIZE[["height"]],dpi=dpi,bg="white",device=figure_pdf_device)
        if(!file.rename(temporary,path)) stop("Could not publish ",path)
      }
      files[part] <- path
      # The pre-Figure-6 export (main/ihc_validation/ihc_lm0_180.pdf) is kept in the cache, not beside Figure 6.
      retired <- file.path(output,"ihc_lm0_180.pdf")
      if(file.exists(retired)) {
        dir.create(file.path(cache,"previous_exports"),showWarnings=FALSE)
        if(!file.rename(retired,file.path(cache,"previous_exports",basename(retired)))) stop("Cannot retire ",retired)
      }
      figure_retire_export_data(output,cache)
      data_out <- file.path(data_root,part,"ihc_validation")
      dir.create(data_out,recursive=TRUE,showWarnings=FALSE)
      # Tables from earlier layouts (year-by-year AUC) would no longer match the figure.
      unlink(file.path(data_out,"tte_auc.csv"))
      for(name in names(prepared$tables)) {
        d <- prepared$tables[[name]]
        d <- d[d$landmark_days %in% IHC_FIGURE_LANDMARKS,,drop=FALSE]
        utils::write.csv(d,file.path(data_out,paste0(name,".csv")),row.names=FALSE,na="")
      }
      writeLines(c("Figure 6. Transferred risk score and subsequent IHC findings",paste0("Population: ",prepared$lr_meta$population,"; cohort: ",prepared$signature$cohort,"."),
        "Outcomes (on a later OncoPanel-sequenced prostate specimen): any IHC workup; NE marker-positive IHC; strict NE+/AR- IHC (NEPC_ihc phenotype); NE marker-positive IHC without NE+/AR-; AR marker-negative IHC. Landmarks: ADT initiation (day 0) and ADT +180 days.",
        "Panels a-e show one discrimination map per IHC outcome, in the order listed above. The horizontal coordinate is binary AUC of the untransformed frozen risk score (no model fitting). The vertical coordinate is survival mean AUC(t). Day 0 uses gold circles and day 180 blue triangles; all maps use the same 0-1 scales and equal aspect ratio. Dashed reference lines mark 0.5.",
        "Horizontal and vertical crossbars are separate marginal patient-bootstrap 95% CIs, not joint confidence regions. A thin line connects the two landmark analyses only when both coordinates are estimable; it is not a patient trajectory, a paired comparison or a test of landmark differences.",
        "Binary outcomes are ever documented after the landmark through ADT +3650 days, not fixed-horizon outcomes. No observed IHC event does not establish a negative assay.",
        "Below each map: score-only Cox models fit to the full eligible population, without train/validation splitting, at days 0 and 180. HR per population SD; model-based 95% CI and two-sided Wald P (nominal, unadjusted for multiplicity). Both binary and survival events/patients are printed separately; Cox HRs use the survival population.",
        "Vertical coordinate: raw-score survival-weighted IPCW mean AUC(t) on the manuscript week grid (event-time quartiles, at most 25 points; the estimator used in Figure 5), with censoring estimated in that population. Patient-bootstrap 95% CIs. Not the arithmetic mean of fixed-horizon AUCs.",
        "Survival follow-up ends at last contact, death or ADT +3650 days, whichever is earliest. Death is censored; these are cause-specific associations, not cumulative incidence estimates.",
        "Prior any-IHC is allowed. Prior NE marker-positive specimens exclude patients from all three NE outcomes; NE marker-positive without NE+/AR- also excludes patients whose NE+/AR- IHC precedes their first NE marker-positive specimen. AR marker-negative excludes prior AR marker-negative specimens and NE+/AR- IHC before AR marker-negative IHC.",
        "Undated qualifying events exclude patients from survival analyses. Binary and survival denominators can differ by outcome. IHC findings are not synonymous with a clinical NEPC diagnosis.",
        "All estimates, including nonsignificant results, are retained. Missing estimates/CIs are labeled beneath the map; a point requires both AUC coordinates and missing values are never plotted as zero. Diagnostics and integration windows accompany the figure."),file.path(data_out,"caption.txt"))
      jsonlite::write_json(list(schema_version=2,source_checksums=prepared$signature$inputs,
        cohort=prepared$signature$cohort,landmarks=IHC_FIGURE_LANDMARKS),
        file.path(data_out,"provenance.json"),auto_unbox=TRUE,pretty=TRUE)
    }
    saveRDS(list(signature=signature,files=as.list(stats::setNames(unname(tools::md5sum(files)),names(files)))),receipt)
    message("IHC manuscript figures: ",paste(files,collapse=", "))
  }
  invisible(list(snapshot=snapshot,output=output_root,data=data_root))
}
