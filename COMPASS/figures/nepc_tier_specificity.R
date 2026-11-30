# Notebook 04: raw-score validation after excluding higher NEPC tiers.
NEPC_TIER_CONTRASTS <- c(t2_t3_no_t1="Tiers 2+3; no tier 1",t3_no_t1_t2="Tier 3; no tiers 1/2")

nepc_tier_tables <- function(tables) {
  columns <- list(summary=c("n","events","hr_per_sd","hr_lo","hr_hi","p_wald","cox_note"),
    auc=c("horizon_days","n","n_cases","n_controls","raw_auc","raw_auc_lo","raw_auc_hi","note"),
    counts=c("n_scored","n","events","n_case_history","n_non_nepc_controls","excluded_higher_tier",
      "excluded_missing_labels","excluded_untiered_nepc"))
  for(name in names(columns)) {
    d <- tables[[name]]
    keys <- c("cohort","landmark_days","outcome",if(name=="auc") "horizon_days")
    if(!all(c(keys,columns[[name]]) %in% names(d))) stop("Missing columns in tier-specificity ",name)
    if(anyNA(d[keys]) || anyDuplicated(d[keys])) stop("Invalid tier-specificity analysis keys: ",name)
    if(any(d$cohort!="all") || any(!d$landmark_days %in% c(0,180)) ||
       any(!d$outcome %in% names(NEPC_TIER_CONTRASTS))) stop("Unexpected tier-specificity population")
    if(name=="auc" && any(!d$horizon_days %in% c(365,730,1095,1825))) stop("Unexpected AUC horizon")
    if(nrow(d)!=(if(name=="auc") 16L else 4L)) stop("Incomplete tier-specificity exports; rerun notebook 04")
    if(any(!is.finite(d$n) | d$n<0)) stop("Invalid tier-specificity counts")
  }
  keys <- c("cohort","landmark_days","outcome")
  m <- merge(tables$summary,tables$counts,by=keys)
  if(any(m$n.x!=m$n.y | m$events.x!=m$events.y | m$n_case_history+m$n_non_nepc_controls!=m$n.x))
    stop("Tier-specificity counts disagree")
  m <- merge(tables$summary,tables$auc,by=keys)
  if(any(m$n.x!=m$n.y)) stop("Tier-specificity AUC population disagrees")
  d <- tables$summary
  if(any(!is.finite(d$events) | d$events<0 | d$events>d$n) ||
     any(d$p_wald<0 | d$p_wald>1,na.rm=TRUE)) stop("Invalid event counts or p-values")
  for(spec in list(list(d=tables$auc,lo="raw_auc_lo",hi="raw_auc_hi"),
                  list(d=tables$summary,lo="hr_lo",hi="hr_hi"))) {
    lo <- spec$d[[spec$lo]]; hi <- spec$d[[spec$hi]]
    if(any(is.finite(lo)!=is.finite(hi)) || any(lo>hi,na.rm=TRUE)) stop("Invalid confidence interval")
  }
  for(col in c("raw_auc","raw_auc_lo","raw_auc_hi"))
    if(any(tables$auc[[col]]<0 | tables$auc[[col]]>1,na.rm=TRUE)) stop("AUC outside [0,1]")
  for(col in c("hr_per_sd","hr_lo","hr_hi"))
    if(any(!is.na(tables$summary[[col]]) & (!is.finite(tables$summary[[col]]) | tables$summary[[col]]<=0)))
      stop("Invalid Cox hazard ratio")
  tables
}

nepc_tier_scene <- function(tables) {
  theme <- ggplot2::theme_classic() + figure_font_theme() +
    ggplot2::theme(legend.position="bottom",legend.title=ggplot2::element_blank(),
      strip.background=ggplot2::element_blank(),plot.margin=ggplot2::margin(8,12,8,8))
  d <- tables$summary
  d <- d[order(match(d$outcome,names(NEPC_TIER_CONTRASTS)),d$landmark_days),]
  d$y <- rev(seq_len(nrow(d)))
  estimate <- mapply(function(x,lo,hi,p) {
    if(!is.finite(x)) return("not estimable")
    interval <- if(all(is.finite(c(lo,hi)))) sprintf(" [%.2f, %.2f]",lo,hi) else " [CI unavailable]"
    p_label <- if(is.finite(p)) paste0("; p=",format.pval(p,digits=2,eps=1e-4),if(p<.05) " *" else "") else "; p unavailable"
    paste0(sprintf("%.2f",x),interval,p_label)
  },d$hr_per_sd,d$hr_lo,d$hr_hi,d$p_wald)
  d$landmark <- factor(paste0("ADT +",d$landmark_days," days"))
  colors <- c(`ADT +0 days`="#7656a5",`ADT +180 days`="#187c80")
  shapes <- c(`ADT +0 days`=16,`ADT +180 days`=17)
  hr <- ggplot2::ggplot(d,ggplot2::aes(x=hr_per_sd,y=y,color=landmark,shape=landmark)) +
    ggplot2::geom_vline(xintercept=1,linetype=2,color="grey70") +
    ggplot2::geom_errorbar(ggplot2::aes(xmin=hr_lo,xmax=hr_hi),orientation="y",width=.12,na.rm=TRUE) +
    ggplot2::geom_point(size=2.5,na.rm=TRUE) +
    ggplot2::scale_x_log10() + ggplot2::expand_limits(x=c(.8,1.25)) +
    ggplot2::scale_y_continuous(breaks=d$y,labels=paste0(NEPC_TIER_CONTRASTS[d$outcome],"; ADT +",d$landmark_days,
      "\n",d$events," events / ",d$n," patients; HR ",estimate),limits=c(.5,4.5)) +
    ggplot2::scale_color_manual(values=colors,guide="none") +
    ggplot2::scale_shape_manual(values=shapes,guide="none") +
    ggplot2::labs(title="a  Full-population Cox associations",x="Hazard ratio per SD (95% CI; log scale)",y=NULL) + theme
  d <- tables$auc
  d$landmark <- factor(paste0("ADT +",d$landmark_days," days"))
  d$outcome <- factor(d$outcome,levels=names(NEPC_TIER_CONTRASTS),labels=unname(NEPC_TIER_CONTRASTS))
  d$year <- d$horizon_days/365
  d <- d[order(d$outcome,d$landmark,d$year),]
  d$segment <- ave(!is.finite(d$raw_auc),interaction(d$outcome,d$landmark),FUN=cumsum)
  missing <- d[!is.finite(d$raw_auc),,drop=FALSE]
  missing$missing_y <- .03+.05*(as.integer(missing$landmark)-1)
  no_ci <- d[is.finite(d$raw_auc) & !is.finite(d$raw_auc_lo),,drop=FALSE]
  auc <- ggplot2::ggplot(d,ggplot2::aes(x=year,y=raw_auc,color=landmark,shape=landmark)) +
    ggplot2::geom_hline(yintercept=.5,linetype=2,color="grey70") +
    ggplot2::geom_line(ggplot2::aes(group=interaction(landmark,segment)),linewidth=.5,na.rm=TRUE) +
    ggplot2::geom_errorbar(ggplot2::aes(ymin=raw_auc_lo,ymax=raw_auc_hi),width=.08,na.rm=TRUE) +
    ggplot2::geom_point(size=2.4,na.rm=TRUE) +
    ggplot2::geom_text(data=missing,ggplot2::aes(y=missing_y,label="NA"),size=3,family=FIGURE_FONT,show.legend=FALSE) +
    ggplot2::geom_text(data=no_ci,ggplot2::aes(label="†"),vjust=-.7,size=3,family=FIGURE_FONT,show.legend=FALSE) +
    ggplot2::facet_wrap(~outcome,nrow=1) + ggplot2::scale_color_manual(values=colors) +
    ggplot2::scale_shape_manual(values=shapes) +
    ggplot2::scale_x_continuous(breaks=c(1,2,3,5),limits=c(.8,5.2)) +
    ggplot2::scale_y_continuous(limits=c(0,1),breaks=seq(0,1,.25)) +
    ggplot2::labs(title="b  Time-dependent discrimination of the raw risk score",
      x="Years after landmark",y="AUC (95% CI)",caption="NA: estimate unavailable; †: CI unavailable. * Nominal Wald p < 0.05.") + theme
  gridExtra::arrangeGrob(figure_plot_grob(hr),figure_plot_grob(auc),ncol=1,heights=c(3.7,4.2),
    top=grid::textGrob("NEPC tier specificity after excluding higher-tier disease",gp=figure_text_gpar("title")),
    bottom=grid::textGrob("Both contrasts use non-NEPC controls. Exclusions use the entire recorded history: retrospective sensitivity analysis.",
      gp=figure_text_gpar("caption")))
}

run_nepc_tier_workflow <- function(config,stage,script_dir,prepare_overwrite=FALSE,render_overwrite=FALSE,dpi=200) {
  stage <- match.arg(stage,c("all","prepare","render"))
  input <- config$nepc_tier_specificity_path
  if(is.null(input)) input <- file.path(config$data_root,"rhino_data_v2","federated_transfer_adt_no_DFCI","nepc_tier_specificity")
  cache <- file.path(config$cache_root,"nepc_tier_specificity")
  output_root <- config$manuscript_fig_root
  if(is.null(output_root)) output_root <- file.path(config$fig_root,"ADT_figures")
  output <- file.path(output_root,"supplement","nepc_tier_specificity")
  nested <- function(x,y) identical(figure_absolute_path(x),figure_absolute_path(y)) ||
    startsWith(figure_absolute_path(x),paste0(figure_absolute_path(y),"/"))
  if(nested(input,output_root) || nested(output_root,input) || nested(cache,output_root) || nested(output_root,cache))
    stop("NEPC tier inputs/cache and figure exports must be separate, non-nested directories")
  dir.create(cache,recursive=TRUE,showWarnings=FALSE)
  snapshot <- file.path(cache,"prepared.rds")
  if(stage!="render") {
    path <- file.path(input,"figure_manifest.json")
    if(!file.exists(path)) stop("Run the NEPC tier-specificity section of 04_federated_transfer.ipynb first: ",path)
    manifest <- jsonlite::fromJSON(path)
    if(manifest$schema_version!=1L || !identical(manifest$status,"complete") ||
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
      code=unname(tools::md5sum(file.path(script_dir,c("nepc_tier_specificity.R","figure_typography.R")))),
      font=FIGURE_FONT,typography=FIGURE_TYPOGRAPHY)
    old <- if(file.exists(snapshot)) readRDS(snapshot) else NULL
    if(prepare_overwrite || is.null(old) || !identical(old$signature,signature)) {
      tables <- stats::setNames(lapply(paths,function(p) utils::read.csv(p,stringsAsFactors=FALSE)),
        tools::file_path_sans_ext(manifest$files$name))
      tables <- nepc_tier_tables(tables)
      prepared <- list(signature=signature,manifest=manifest,tables=tables,plot=nepc_tier_scene(tables))
      figure_atomic_rds(prepared,snapshot)
    }
  }
  if(!file.exists(snapshot)) stop("No prepared NEPC tier figure; run final_figure_data_prep.R first")
  prepared <- readRDS(snapshot)
  if(stage!="prepare") {
    dir.create(output,recursive=TRUE,showWarnings=FALSE)
    path <- file.path(output,"nepc_tiers_excluding_higher.pdf")
    receipt <- file.path(cache,"rendered.rds")
    signature <- list(prepared=prepared$signature,output=figure_absolute_path(output),dpi=dpi)
    previous <- if(file.exists(receipt)) readRDS(receipt) else NULL
    unchanged <- file.exists(path) && identical(previous$pdf,unname(tools::md5sum(path)))
    if(render_overwrite || !identical(previous$signature,signature) || !unchanged) {
      temporary <- tempfile(".nepc-tier-",tmpdir=output,fileext=".pdf")
      ggplot2::ggsave(temporary,prepared$plot,width=11.5,height=8.5,dpi=dpi,device=figure_pdf_device,bg="white")
      if(!file.rename(temporary,path)) stop("Cannot publish NEPC tier figure")
    }
    data_out <- file.path(output,"data"); dir.create(data_out,showWarnings=FALSE)
    for(name in names(prepared$tables)) utils::write.csv(prepared$tables[[name]],file.path(data_out,paste0(name,".csv")),row.names=FALSE,na="")
    jsonlite::write_json(prepared$manifest,file.path(data_out,"provenance.json"),auto_unbox=TRUE,pretty=TRUE)
    writeLines(c("NEPC tier specificity of the frozen platinum-trained no-DFCI XGBoost risk score.",
      "Tiers 2+3 versus non-NEPC after excluding anyone with tier 1; tier 3 versus non-NEPC after excluding anyone with tier 1 or 2.",
      "Higher-tier exclusion uses the entire recorded history, including diagnoses after the landmark or target event. These are retrospective conditional analyses, not deployable risk groups.",
      "Controls have no recorded broad NEPC or pathology-tier NEPC. Missing labels and untiered broad NEPC are excluded; absence of a recorded diagnosis does not prove biological absence.",
      "Raw frozen union-NEPC endpoint scores are reused for patients at risk at ADT days 0/180. No score training, LR, train/validation split or cutoff optimization.",
      "Event date is the first dated pathology-tier NEPC union event after higher-tier exclusion. Prior/undated target events are excluded.",
      "Follow-up ends at the earliest of last contact, death or ADT +3650 days. Events on the censor date count; later target events remain censored, not diagnosed negatives.",
      "a. Full-population score-only Cox HR per population SD, 95% Wald CI and nominal two-sided Wald p; * p<0.05 without multiplicity correction.",
      "b. Raw-score IPCW cumulative/dynamic AUC at 1/2/3/5 years after the landmark, with patient-bootstrap 95% CIs and censoring re-estimated in each resample.",
      "The contrasts share controls and overlap in cases; they are not independent. Horizon controls include patients still event-free at that horizon, including later target cases.",
      "Missing estimates/CIs are labeled. Source tables give exclusion counts, events/patients, horizon cases/controls and fit/bootstrap diagnostics. No C-index is plotted."),file.path(data_out,"caption.txt"))
    figure_atomic_rds(list(signature=signature,pdf=unname(tools::md5sum(path))),receipt)
    message("NEPC tier supplement: ",path)
  }
  invisible(list(snapshot=snapshot,output=output))
}
