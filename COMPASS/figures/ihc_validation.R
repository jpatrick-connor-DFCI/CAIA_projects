# Notebook 05 aggregate-only manuscript Figure 6. No patient-level inputs or model fits.
# Every notebook 05 outcome, one facet each (order: broad -> specific, AR last).
IHC_FIGURE_OUTCOMES <- c(ihc_any="Any IHC",ne_marker_pos="NE marker-positive",
  ne_pos_ar_neg="NE+/AR- (strict)",ne_marker_pos_wo_ne_pos_ar_neg="NE marker-positive\nwithout NE+/AR-",
  ar_marker_neg="AR marker-negative")
IHC_FIGURE_LANDMARKS <- c(0,180)
# Frozen federated XGBoost score: same color as Figure 5.
IHC_FIGURE_COLOR <- "#B58900"
IHC_FIGURE_FILES <- c("lr_models.csv","tte_summary.csv","tte_auc.csv","tte_mean_auc.csv","tte_counts.csv",
  "run_meta.json","tte_meta.json")
IHC_FIGURE_TABLES <- c("lr_models","tte_summary","tte_mean_auc","tte_counts")
IHC_FIGURE_FILENAME <- "06_ihc_validation.pdf"

ihc_figure_tables <- function(tables, cohort="all") {
  required <- list(
    # Panel a: AUC of the untransformed frozen score (no LR fit); out-of-fold LR AUC stays in notebook 05.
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

ihc_theme <- function() ggplot2::theme_classic() + figure_font_theme() +
  ggplot2::theme(legend.position="none",strip.background=ggplot2::element_blank(),
    strip.placement="outside",panel.spacing=grid::unit(1.2,"lines"),
    plot.tag.position="topleft",plot.margin=ggplot2::margin(8,12,8,8))

ihc_label_data <- function(d) {
  d <- d[order(match(d$outcome,names(IHC_FIGURE_OUTCOMES)),d$landmark_days),,drop=FALSE]
  d$outcome_label <- factor(unname(IHC_FIGURE_OUTCOMES[d$outcome]),levels=unname(IHC_FIGURE_OUTCOMES))
  d$count <- paste0(format(d$events,big.mark=","),"/",format(d$n,big.mark=","))
  d
}

# Vertical bars with 95% bootstrap CIs, landmarks on x and one facet per outcome (Figure 5a style).
# Events/patients are printed above each bar; unavailable estimates are labeled, never drawn as 0.
ihc_bar_panel <- function(d, estimate, tag, y_label) {
  d <- ihc_label_data(d)
  d$landmark <- factor(paste("Day",d$landmark_days),levels=paste("Day",IHC_FIGURE_LANDMARKS))
  d$value <- d[[estimate]]; d$lo <- d[[paste0(estimate,"_lo")]]; d$hi <- d[[paste0(estimate,"_hi")]]
  top <- ifelse(is.finite(d$hi),d$hi,ifelse(is.finite(d$value),d$value,0))
  d$label_y <- top+.03
  d$label <- ifelse(!is.finite(d$value),paste0("Not estimable\n",d$count),
    ifelse(is.finite(d$lo),d$count,paste0(d$count,"\nCI unavailable")))
  ggplot2::ggplot(d,ggplot2::aes(landmark,value)) +
    ggplot2::geom_col(fill=IHC_FIGURE_COLOR,width=.65,na.rm=TRUE) +
    ggplot2::geom_errorbar(ggplot2::aes(ymin=lo,ymax=hi),width=.22,linewidth=.5,na.rm=TRUE) +
    ggplot2::geom_hline(yintercept=.5,color="grey40",linetype="dotted",linewidth=.5) +
    ggplot2::geom_text(ggplot2::aes(y=label_y,label=label),vjust=0,size=3,lineheight=.9,
      color="#52514e",family=FIGURE_FONT) +
    ggplot2::facet_grid(.~outcome_label) +
    ggplot2::scale_y_continuous(limits=c(0,1.15),breaks=seq(0,1,.25),expand=ggplot2::expansion(0)) +
    ggplot2::labs(tag=tag,x="Landmark after ADT initiation",y=y_label) + ihc_theme()
}

# Full-population Cox HRs: day 0 and day 180 on one forest per outcome (Figure 5b style),
# with HR (CI), Wald P and patients/events printed at the right edge.
ihc_hr_panel <- function(tables, tag="b") {
  d <- ihc_label_data(tables$tte_summary)
  d$landmark <- factor(paste("Day",d$landmark_days),levels=rev(paste("Day",IHC_FIGURE_LANDMARKS)))
  counts <- paste0(format(d$n,big.mark=","),"/",format(d$events,big.mark=","))
  d$label <- vapply(seq_len(nrow(d)),function(i) {
    x <- d$hr_per_sd[i]
    if(!is.finite(x)) return(paste0("Not estimable\n",counts[i]))
    ci <- if(all(is.finite(c(d$hr_lo[i],d$hr_hi[i])))) sprintf(" (%.2f–%.2f)",d$hr_lo[i],d$hr_hi[i]) else " (CI unavailable)"
    p <- if(is.finite(d$p_wald[i])) sprintf("P = %.2g",d$p_wald[i]) else "P unavailable"
    paste0(sprintf("%.2f",x),ci,"\n",p," · ",counts[i])
  },character(1))
  limits <- range(c(1,d$hr_lo,d$hr_hi),finite=TRUE)
  # Leave room on the right for the printed estimates.
  span <- diff(log(limits)); limits <- exp(log(limits)+c(-.08,.9)*max(span,.2))
  ggplot2::ggplot(d,ggplot2::aes(hr_per_sd,landmark)) +
    ggplot2::geom_vline(xintercept=1,linetype="dashed",color="grey55",linewidth=.4) +
    ggplot2::geom_errorbar(ggplot2::aes(xmin=hr_lo,xmax=hr_hi),orientation="y",width=.2,linewidth=.6,
      color=IHC_FIGURE_COLOR,na.rm=TRUE) +
    ggplot2::geom_point(size=2.4,color=IHC_FIGURE_COLOR,na.rm=TRUE) +
    ggplot2::geom_text(ggplot2::aes(x=limits[2],label=label),hjust=1,size=3,lineheight=.9,
      color="#52514e",family=FIGURE_FONT) +
    ggplot2::scale_x_log10(limits=limits,labels=scales::label_number(accuracy=.1),expand=ggplot2::expansion(0)) +
    ggplot2::facet_grid(.~outcome_label) +
    ggplot2::labs(tag=tag,x="Hazard ratio per SD (95% CI; log scale)",y=NULL) + ihc_theme()
}

ihc_figure_scene <- function(tables) {
  a <- ihc_bar_panel(tables$lr_models,"auc_raw_score","a","Risk-score AUC (95% CI)")
  b <- ihc_hr_panel(tables,"b")
  time_auc <- ihc_bar_panel(tables$tte_mean_auc,"mean_auc","c","Mean AUC(t) (95% CI)")
  gridExtra::arrangeGrob(figure_plot_grob(a),figure_plot_grob(b),figure_plot_grob(time_auc),
    ncol=1,heights=c(3.4,2.6,3.4),
    top=grid::textGrob("Transferred risk score and subsequent IHC findings",gp=figure_text_gpar("title")))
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
  if(nested(cache,output_root) || nested(output_root,cache) || nested(input,output_root) || nested(output_root,input))
    stop("IHC inputs/caches and figure exports must be separate, non-nested directories")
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
    signature <- list(prepared=prepared$signature,output=absolute(output_root),dpi=dpi)
    files <- character()
    for(part in "main") {
      # Manuscript Figure 6; aggregate tables stay in main/ihc_validation/data/.
      output <- file.path(output_root,part,"ihc_validation")
      dir.create(output,recursive=TRUE,showWarnings=FALSE)
      path <- file.path(output_root,part,IHC_FIGURE_FILENAME)
      unchanged <- file.exists(path) && identical(previous$files[[part]],unname(tools::md5sum(path)))
      if(render_overwrite || !identical(previous$signature,signature) || !unchanged) {
        temporary <- tempfile(".ihc-",tmpdir=dirname(path),fileext=".pdf")
        ggplot2::ggsave(temporary,prepared$plots[[part]],width=15,height=10.5,dpi=dpi,bg="white",device=figure_pdf_device)
        if(!file.rename(temporary,path)) stop("Could not publish ",path)
      }
      files[part] <- path
      # The pre-Figure-6 export (main/ihc_validation/ihc_lm0_180.pdf) is kept in the cache, not beside Figure 6.
      retired <- file.path(output,"ihc_lm0_180.pdf")
      if(file.exists(retired)) {
        dir.create(file.path(cache,"previous_exports"),showWarnings=FALSE)
        if(!file.rename(retired,file.path(cache,"previous_exports",basename(retired)))) stop("Cannot retire ",retired)
      }
      data_out <- file.path(output,"data")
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
        "a. Binary AUC of the untransformed frozen risk score (no model fitting); patient-bootstrap 95% CIs. Events/patients above each bar.",
        "Binary outcomes are ever documented after the landmark through ADT +3650 days, not fixed-horizon outcomes. No observed IHC event does not establish a negative assay.",
        "b. Score-only Cox models fit to the full eligible population, without train/validation splitting, at days 0 and 180. HR per population SD; model-based 95% CI and two-sided Wald P (nominal, unadjusted for multiplicity). Patients/events at right.",
        "c. Raw-score survival-weighted IPCW mean AUC(t) on the manuscript week grid (event-time quartiles, at most 25 points; the estimator used in Figure 5), with censoring estimated in that population. Patient-bootstrap 95% CIs. Not the arithmetic mean of fixed-horizon AUCs.",
        "Survival follow-up ends at last contact, death or ADT +3650 days, whichever is earliest. Death is censored; these are cause-specific associations, not cumulative incidence estimates.",
        "Prior any-IHC is allowed. Prior NE marker-positive specimens exclude patients from all three NE outcomes; NE marker-positive without NE+/AR- also excludes patients whose NE+/AR- IHC precedes their first NE marker-positive specimen. AR marker-negative excludes prior AR marker-negative specimens and NE+/AR- IHC before AR marker-negative IHC.",
        "Undated qualifying events exclude patients from survival analyses. Binary and survival denominators can differ by outcome. IHC findings are not synonymous with a clinical NEPC diagnosis.",
        "All estimates, including nonsignificant results, are retained. Missing estimates/CIs are labeled; diagnostics and integration windows accompany the figure."),file.path(data_out,"caption.txt"))
      jsonlite::write_json(list(schema_version=2,source_checksums=prepared$signature$inputs,
        cohort=prepared$signature$cohort,landmarks=IHC_FIGURE_LANDMARKS),
        file.path(data_out,"provenance.json"),auto_unbox=TRUE,pretty=TRUE)
    }
    saveRDS(list(signature=signature,files=as.list(stats::setNames(unname(tools::md5sum(files)),names(files)))),receipt)
    message("IHC manuscript figures: ",paste(files,collapse=", "))
  }
  invisible(list(snapshot=snapshot,output=output_root))
}
