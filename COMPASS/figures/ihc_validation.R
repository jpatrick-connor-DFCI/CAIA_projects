# Notebook 11 aggregate-only manuscript figures. No patient-level inputs or model fits.
IHC_FIGURE_OUTCOMES <- c(ihc_any="Any IHC", ne_pos="NE-positive IHC", ar_low="AR-low")
IHC_FIGURE_HORIZONS <- c(365,730,1095,1825)

ihc_figure_tables <- function(tables, cohort="all") {
  required <- list(
    lr_models=c("n","events","auc","auc_lo","auc_hi","auc_raw_score","auc_raw_score_lo","auc_raw_score_hi","note"),
    tte_summary=c("n","events","hr_per_sd","hr_lo","hr_hi","p_wald","cox_converged","cox_note"),
    tte_auc=c("horizon_days","n","n_cases","n_controls","raw_auc","raw_auc_lo","raw_auc_hi","note"),
    tte_counts=c("n","events"))
  for(name in names(required)) {
    d <- tables[[name]]
    keys <- c("cohort","landmark_days","outcome")
    if(name=="tte_auc") keys <- c(keys,"horizon_days")
    if(!all(c(keys,required[[name]]) %in% names(d))) stop("Incomplete notebook 11 table: ",name)
    if(anyNA(d[keys]) || anyDuplicated(d[keys])) stop("Missing/duplicate analysis keys in ",name)
    d <- d[d$cohort==cohort & d$landmark_days %in% c(0,90,180) &
      d$outcome %in% names(IHC_FIGURE_OUTCOMES),,drop=FALSE]
    if(name=="tte_auc") d <- d[d$horizon_days %in% IHC_FIGURE_HORIZONS,,drop=FALSE]
    expected <- if(name=="tte_auc") 36L else 9L
    if(nrow(d)!=expected) stop("Missing outcome, landmark or horizon in ",name,
      "; rerun notebook 11 for days 0, 90, 180 and horizons 1, 2, 3, 5 years")
    if(any(!is.finite(d$n) | d$n<0)) stop("Invalid population counts in ",name)
    # Keep fit/bootstrap/eligibility diagnostics alongside the plotted values.
    diagnostics <- switch(name,
      lr_models=c("converged","n_failed_folds"),
      tte_summary=c("p_lrt","significant"),
      tte_auc="auc_bootstrap_valid",
      tte_counts=c("n_scored","censored","n_event_after_censor","n_death_censored",
        "excluded_missing_score","excluded_missing_followup","excluded_no_followup_after_landmark",
        "excluded_prior_event","excluded_undated_event"))
    # Source exports for the manuscript contain no concordance columns.
    tables[[name]] <- d[,unique(c(keys,required[[name]],intersect(diagnostics,names(d)))),drop=FALSE]
  }
  for(name in c("lr_models","tte_summary","tte_counts")) {
    d <- tables[[name]]
    if(any(!is.finite(d$events) | d$events<0 | d$events>d$n)) stop("Invalid event counts in ",name)
  }
  matched <- merge(tables$tte_summary,tables$tte_counts,by=c("cohort","landmark_days","outcome"))
  if(any(matched$n.x!=matched$n.y | matched$events.x!=matched$events.y)) stop("Survival counts disagree")
  matched <- merge(tables$tte_auc,tables$tte_summary,by=c("cohort","landmark_days","outcome"))
  if(any(matched$n.x!=matched$n.y)) stop("Time-dependent AUC population disagrees with Cox population")
  check_interval <- function(d,estimate,lo,hi,probability=FALSE) {
    x <- d[[estimate]]; a <- d[[lo]]; b <- d[[hi]]
    if(any(is.infinite(x) | is.infinite(a) | is.infinite(b)) ||
       any(is.finite(a) != is.finite(b)) || any(a>b,na.rm=TRUE)) stop("Invalid intervals for ",estimate)
    if(probability && any(c(x,a,b)<0 | c(x,a,b)>1,na.rm=TRUE)) stop("AUC outside [0,1]")
    if(!probability && any(c(x,a,b)<=0,na.rm=TRUE)) stop("Nonpositive hazard ratio")
  }
  check_interval(tables$lr_models,"auc","auc_lo","auc_hi",TRUE)
  check_interval(tables$lr_models,"auc_raw_score","auc_raw_score_lo","auc_raw_score_hi",TRUE)
  check_interval(tables$tte_auc,"raw_auc","raw_auc_lo","raw_auc_hi",TRUE)
  check_interval(tables$tte_summary,"hr_per_sd","hr_lo","hr_hi")
  p <- tables$tte_summary$p_wald
  if(any(!is.na(p) & (!is.finite(p) | p<0 | p>1))) stop("Invalid Cox p-value")
  tables[names(required)]
}

ihc_theme <- function() ggplot2::theme_classic() + figure_font_theme() +
  ggplot2::theme(legend.position="bottom",legend.title=ggplot2::element_blank(),
    strip.background=ggplot2::element_blank(),plot.margin=ggplot2::margin(8,12,8,8))

ihc_estimate_label <- function(x,lo,hi) {
  if(!is.finite(x)) return("not estimable")
  if(!all(is.finite(c(lo,hi)))) return(sprintf("%.2f; CI unavailable",x))
  sprintf("%.2f [%.2f, %.2f]",x,lo,hi)
}

ihc_auc_panel <- function(tables,landmark,title) {
  d <- tables$lr_models
  d <- d[d$landmark_days==landmark,,drop=FALSE]
  d <- d[match(names(IHC_FIGURE_OUTCOMES),d$outcome),]
  make <- function(method,prefix,offset) {
    data.frame(outcome=d$outcome,method=method,y=3:1+offset,
      auc=d[[prefix]],lo=d[[paste0(prefix,"_lo")]],hi=d[[paste0(prefix,"_hi")]])
  }
  points <- rbind(make("Raw score","auc_raw_score",.13),make("Out-of-fold LR","auc",-.13))
  missing <- points[!is.finite(points$auc),,drop=FALSE]
  no_ci <- points[is.finite(points$auc) & !is.finite(points$lo),,drop=FALSE]
  ggplot2::ggplot(points,ggplot2::aes(x=auc,y=y,color=method,shape=method)) +
    ggplot2::geom_vline(xintercept=.5,linetype=2,color="grey70") +
    ggplot2::geom_errorbar(ggplot2::aes(xmin=lo,xmax=hi),orientation="y",width=.08,na.rm=TRUE) +
    ggplot2::geom_point(size=2.5,na.rm=TRUE) +
    ggplot2::geom_text(data=missing,ggplot2::aes(x=.03,label="not estimable"),hjust=0,
      show.legend=FALSE,size=3,family=FIGURE_FONT) +
    ggplot2::geom_text(data=no_ci,ggplot2::aes(label="CI unavailable"),vjust=-.8,
      show.legend=FALSE,size=3,family=FIGURE_FONT) +
    ggplot2::scale_color_manual(values=c(`Raw score`="#52514e",`Out-of-fold LR`="#7656a5")) +
    ggplot2::scale_shape_manual(values=c(`Raw score`=16,`Out-of-fold LR`=17)) +
    ggplot2::scale_x_continuous(limits=c(0,1),breaks=seq(0,1,.25)) +
    ggplot2::scale_y_continuous(breaks=3:1,limits=c(.5,3.5),labels=paste0(
      unname(IHC_FIGURE_OUTCOMES[d$outcome]),"\n",d$events," events / ",d$n," patients")) +
    ggplot2::labs(title=title,subtitle=paste0("ADT +",landmark," days"),x="Binary AUC (95% CI)",y=NULL) + ihc_theme()
}

ihc_hr_panel <- function(tables,landmark,title,limits) {
  d <- tables$tte_summary
  d <- d[d$landmark_days==landmark,,drop=FALSE]
  d <- d[match(names(IHC_FIGURE_OUTCOMES),d$outcome),]
  estimates <- mapply(ihc_estimate_label,d$hr_per_sd,d$hr_lo,d$hr_hi)
  p <- vapply(d$p_wald,function(x) if(!is.finite(x)) "p unavailable" else
    paste0("p=",format.pval(x,digits=2,eps=1e-4),if(x<.05) " *" else ""),character(1))
  d$y <- 3:1
  missing <- d[!is.finite(d$hr_per_sd),,drop=FALSE]
  ggplot2::ggplot(d,ggplot2::aes(x=hr_per_sd,y=y)) +
    ggplot2::geom_vline(xintercept=1,linetype=2,color="grey70") +
    ggplot2::geom_errorbar(ggplot2::aes(xmin=hr_lo,xmax=hr_hi),orientation="y",width=.12,na.rm=TRUE) +
    ggplot2::geom_point(size=2.5,na.rm=TRUE,color="#52514e") +
    ggplot2::geom_text(data=missing,ggplot2::aes(x=1,label="not estimable"),vjust=-.6,
      size=3,family=FIGURE_FONT) +
    ggplot2::scale_x_log10(limits=limits) +
    ggplot2::scale_y_continuous(breaks=3:1,limits=c(.5,3.5),labels=paste0(
      unname(IHC_FIGURE_OUTCOMES[d$outcome]),"; ",d$events," / ",d$n,"\n",estimates,"; ",p)) +
    ggplot2::labs(title=title,subtitle=paste0("ADT +",landmark," days; events / patients"),
      x="Cox HR per SD (95% CI; log scale)",y=NULL) + ihc_theme()
}

ihc_time_auc_panel <- function(tables,landmarks) {
  d <- tables$tte_auc
  d <- d[d$landmark_days %in% landmarks,,drop=FALSE]
  d$year <- d$horizon_days/365
  d$landmark <- factor(paste0("ADT +",d$landmark_days," days"),levels=paste0("ADT +",landmarks," days"))
  d$outcome <- factor(d$outcome,levels=names(IHC_FIGURE_OUTCOMES),labels=unname(IHC_FIGURE_OUTCOMES))
  d <- d[order(d$outcome,d$landmark,d$year),]
  # An unavailable horizon breaks the connecting line; it is never interpolated.
  d$segment <- ave(!is.finite(d$raw_auc),interaction(d$outcome,d$landmark),FUN=cumsum)
  missing <- d[!is.finite(d$raw_auc),,drop=FALSE]
  missing$missing_y <- .03 + .05*(as.integer(missing$landmark)-1)
  no_ci <- d[is.finite(d$raw_auc) & !is.finite(d$raw_auc_lo),,drop=FALSE]
  ggplot2::ggplot(d,ggplot2::aes(x=year,y=raw_auc,color=landmark,shape=landmark)) +
    ggplot2::geom_hline(yintercept=.5,linetype=2,color="grey70") +
    ggplot2::geom_line(ggplot2::aes(group=interaction(landmark,segment)),na.rm=TRUE,linewidth=.5) +
    ggplot2::geom_errorbar(ggplot2::aes(ymin=raw_auc_lo,ymax=raw_auc_hi),width=.09,na.rm=TRUE) +
    ggplot2::geom_point(size=2.3,na.rm=TRUE) +
    ggplot2::geom_text(data=missing,ggplot2::aes(y=missing_y,label="NA"),size=3,
      family=FIGURE_FONT,show.legend=FALSE) +
    ggplot2::geom_text(data=no_ci,ggplot2::aes(label="†"),vjust=-.7,size=3,
      family=FIGURE_FONT,show.legend=FALSE) +
    ggplot2::facet_wrap(~outcome,nrow=1,drop=FALSE) +
    ggplot2::scale_color_manual(values=c(`ADT +0 days`="#7656a5",`ADT +90 days`="#52514e",`ADT +180 days`="#187c80")) +
    ggplot2::scale_shape_manual(values=c(`ADT +0 days`=16,`ADT +90 days`=15,`ADT +180 days`=17)) +
    ggplot2::scale_x_continuous(breaks=c(1,2,3,5),limits=c(.8,5.2)) +
    ggplot2::scale_y_continuous(limits=c(0,1),breaks=seq(0,1,.25)) +
    ggplot2::labs(title="c  Time-dependent discrimination of the raw score",
      x="Years after landmark",y="Time-dependent AUC (95% CI)",
      caption="NA: estimate unavailable; †: CI unavailable. Horizon-specific cases and controls are in the source tables.") + ihc_theme()
}

ihc_figure_scene <- function(tables,landmarks) {
  hr <- tables$tte_summary
  values <- unlist(hr[hr$landmark_days %in% landmarks,c("hr_per_sd","hr_lo","hr_hi")])
  limits <- exp(range(log(c(.8,1.25,values[is.finite(values) & values>0]))))
  limits <- exp(log(limits)+c(-1,1)*diff(log(limits))*.12)
  a <- lapply(seq_along(landmarks),function(i) ihc_auc_panel(tables,landmarks[i],
    if(i==1) "a  Binary discrimination" else " "))
  b <- lapply(seq_along(landmarks),function(i) ihc_hr_panel(tables,landmarks[i],
    if(i==1) "b  Full-population Cox association" else " ",limits))
  gridExtra::arrangeGrob(
    gridExtra::arrangeGrob(grobs=a,nrow=1),gridExtra::arrangeGrob(grobs=b,nrow=1),
    ihc_time_auc_panel(tables,landmarks),ncol=1,heights=c(3.5,3.5,3.6),
    top=grid::textGrob("Transferred risk score and subsequent IHC findings",gp=figure_text_gpar("title")),
    bottom=grid::textGrob("* Nominal two-sided Wald p < 0.05. Binary and survival eligibility differ; no documented event does not establish IHC negativity.",
      gp=figure_text_gpar("caption")))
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
    if(!file.exists(receipt_path)) stop("Run all of 11_LR_for_IHC.ipynb, including its figure export cell: missing ",receipt_path)
    manifest <- jsonlite::fromJSON(receipt_path)
    if(!identical(manifest$status,"complete") || manifest$schema_version!=1L) stop("Incomplete notebook 11 figure export")
    required <- c("lr_models.csv","tte_summary.csv","tte_auc.csv","tte_counts.csv","run_meta.json","tte_meta.json")
    if(!setequal(manifest$files$name,required) || anyDuplicated(manifest$files$name)) stop("Invalid notebook 11 figure manifest")
    paths <- file.path(input,manifest$files$name)
    if(any(!file.exists(paths)) || !identical(unname(tools::md5sum(paths)),manifest$files$md5))
      stop("Notebook 11 exports changed; rerun notebook 11 and its final figure export cell")
    lr_meta <- jsonlite::fromJSON(file.path(input,"run_meta.json"))
    tte_meta <- jsonlite::fromJSON(file.path(input,"tte_meta.json"))
    for(key in c("cohorts","landmarks","min_events","n_bootstrap","seed"))
      if(!identical(lr_meta[[key]],tte_meta[[key]])) stop("LR and survival settings disagree: ",key)
    if(!identical(tte_meta$alpha,.05)) stop("Figure significance labels require alpha=0.05")
    expected_population <- if(isTRUE(tte_meta$oncopanel_only))
      "scored patients in the prostate OncoPanel cohort (step-2 specimen CSV)" else "every scored patient"
    if(!identical(lr_meta$population,expected_population)) stop("LR and survival population settings disagree")
    if(!grepl("OR",lr_meta$nepc_like_rule,fixed=TRUE) || !grepl("OR",tte_meta$nepc_like_rule,fixed=TRUE))
      stop("Rerun notebook 11 with the union NEPC-like outcome")
    signature <- list(inputs=manifest$files,cohort=cohort,
      code=unname(tools::md5sum(file.path(script_dir,c("ihc_validation.R","figure_typography.R")))),
      typography=FIGURE_TYPOGRAPHY,font=FIGURE_FONT)
    old <- if(file.exists(snapshot)) readRDS(snapshot) else NULL
    if(prepare_overwrite || is.null(old) || !identical(old$signature,signature)) {
      names <- c("lr_models","tte_summary","tte_auc","tte_counts")
      tables <- stats::setNames(lapply(names,function(name)
        utils::read.csv(file.path(input,paste0(name,".csv")),check.names=FALSE,stringsAsFactors=FALSE)),names)
      tables <- ihc_figure_tables(tables,cohort)
      prepared <- list(signature=signature,tables=tables,lr_meta=lr_meta,tte_meta=tte_meta,
        plots=list(main=ihc_figure_scene(tables,c(0,180)),supplement=ihc_figure_scene(tables,90)))
      temporary <- tempfile("ihc-",tmpdir=cache)
      saveRDS(prepared,temporary)
      if(!file.rename(temporary,snapshot)) stop("Could not publish IHC figure snapshot")
    }
  }
  if(!file.exists(snapshot)) stop("No prepared IHC figure; run final_figure_data_prep.R first")
  prepared <- readRDS(snapshot)
  if(stage!="prepare") {
    dir.create(output_root,recursive=TRUE,showWarnings=FALSE)
    receipt <- file.path(cache,"rendered.rds")
    previous <- if(file.exists(receipt)) readRDS(receipt) else NULL
    signature <- list(prepared=prepared$signature,output=absolute(output_root),dpi=dpi)
    files <- character()
    for(part in names(prepared$plots)) {
      output <- file.path(output_root,part,"ihc_validation")
      dir.create(output,recursive=TRUE,showWarnings=FALSE)
      path <- file.path(output,if(part=="main") "ihc_lm0_180.pdf" else "ihc_lm90.pdf")
      unchanged <- file.exists(path) && identical(previous$files[[part]],unname(tools::md5sum(path)))
      if(render_overwrite || !identical(previous$signature,signature) || !unchanged) {
        temporary <- tempfile(".ihc-",tmpdir=output,fileext=".pdf")
        ggplot2::ggsave(temporary,prepared$plots[[part]],width=13,height=11.5,dpi=dpi,bg="white",device=figure_pdf_device)
        if(!file.rename(temporary,path)) stop("Could not publish ",path)
      }
      files[part] <- path
      data_out <- file.path(output,"data")
      dir.create(data_out,recursive=TRUE,showWarnings=FALSE)
      for(name in names(prepared$tables)) {
        d <- prepared$tables[[name]]
        d <- d[d$landmark_days %in% (if(part=="main") c(0,180) else 90),,drop=FALSE]
        utils::write.csv(d,file.path(data_out,paste0(name,".csv")),row.names=FALSE,na="")
      }
      writeLines(c("Transferred risk score and subsequent IHC findings",paste0("Population: ",prepared$lr_meta$population,"; cohort: ",prepared$signature$cohort,"."),
        "a. Binary AUC of the frozen raw risk score and held-out score-only LR predictions; patient-bootstrap 95% CIs. Each pair uses the same outcome population.",
        "Binary outcomes are ever documented after the landmark through ADT +3650 days, not fixed-horizon outcomes. No observed IHC event does not establish a negative assay.",
        "b. Score-only Cox models fit to the full eligible population, without train/validation splitting. HR per population SD; model-based 95% CI and two-sided Wald p. * p<0.05, nominal and unadjusted for multiplicity.",
        "c. Raw-score IPCW cumulative/dynamic AUC at 1, 2, 3, 5 years after the landmark; censoring distribution estimated in that population. Patient-bootstrap 95% CIs.",
        "Survival follow-up ends at last contact, death or ADT +3650 days, whichever is earliest. Death is censored; these are cause-specific associations, not cumulative incidence estimates.",
        "Prior NE-positive or AR-low specimens exclude patients from that outcome; prior any-IHC is allowed. Undated qualifying events exclude patients from survival analyses. Binary and survival denominators can differ.",
        "NE-positive IHC is shown once: the union NEPC-like outcome duplicates it. IHC findings are not synonymous with a clinical NEPC diagnosis.",
        "All estimates, including nonsignificant results, are retained. Missing estimates/CIs are labeled; diagnostics and horizon-specific case/control counts accompany the figure.",
        "LR uncertainty is conditional on the exported out-of-fold predictions. No inference on the difference between raw and LR AUCs is claimed."),file.path(data_out,"caption.txt"))
      jsonlite::write_json(list(schema_version=1,source_checksums=prepared$signature$inputs,
        cohort=prepared$signature$cohort,landmarks=if(part=="main") c(0,180) else 90),
        file.path(data_out,"provenance.json"),auto_unbox=TRUE,pretty=TRUE)
    }
    saveRDS(list(signature=signature,files=as.list(stats::setNames(unname(tools::md5sum(files)),names(files)))),receipt)
    message("IHC manuscript figures: ",paste(files,collapse=", "))
  }
  invisible(list(snapshot=snapshot,output=output_root))
}
