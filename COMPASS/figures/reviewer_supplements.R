# Notebook-fed figures rendered from aggregate tables only (no fits):
#   S7  testing/reviewer_v3_testing.ipynb section 04: transfer mean AUC(t) within metastatic cohorts.
#   Main Figure 6  manuscript/05_IHC_v2: IHC testing / lineage findings (formerly "Figure 6 v2").
#   Alternate Figure 6 (tested patients)  manuscript/05_IHC_v2, last analysis section: NE-positive IHC,
#     prostate-lineage loss and AR loss among patients with documented staining (figure_6_testing/tested_subset/).
# Each notebook (section) writes its tables and figure_manifest.json (md5 per file); S7 to
# <COMPASS_FIG_ROOT>/reviewer_v3_data/<section folder>/, Figure 6 to
# <COMPASS_DATA_ROOT>/text_interpretation/post_landmark/figure_6_testing/. Changed or incomplete exports are refused.
# Retired 2026-12-16: S8 (AVPC criteria, testing section 07) and S10 (models with adjustment terms, notebook 04's
# last section; those models are now Supplementary Figure S5). Their notebooks still export; nothing renders them.

# ---- S7: metastatic transfer -------------------------------------------------
METASTATIC_TRANSFER_FAMILIES <- c(elastic_net_cox="Elastic-net Cox",xgboost_cox="XGBoost",
  dynamic_deephit="Dynamic DeepHit")
METASTATIC_TRANSFER_ENDPOINTS <- c(platinum="Platinum",nepc_t1_t2_t3="NEPC (t1–t3)",avpc="AVPC")
METASTATIC_TRANSFER_COHORTS <- c(`Full`="All patients",`Metastatic (LLM)`="Metastatic (LLM)",
  `Metastatic (ADT intent)`="Metastatic (ADT intent)",`Metastatic at landmark`="Metastatic at landmark")
METASTATIC_TRANSFER_COLORS <- stats::setNames(c("#9E9E9E","#D55E00","#0072B2","#009E73"),
  unname(METASTATIC_TRANSFER_COHORTS))
METASTATIC_TRANSFER_LANDMARKS <- c(0,180)

metastatic_transfer_tables <- function(tables) {
  d <- tables$metastatic_mean_auc
  keys <- c("model_family","landmark_days","endpoint","cohort")
  needed <- c(keys,"n","events","mean_auc","lower","upper")
  if(!all(needed %in% names(d))) stop("Missing columns in metastatic_mean_auc.csv: ",
    paste(setdiff(needed,names(d)),collapse=", "))
  d <- d[d$model_family %in% names(METASTATIC_TRANSFER_FAMILIES) & d$endpoint %in% names(METASTATIC_TRANSFER_ENDPOINTS) &
    d$cohort %in% names(METASTATIC_TRANSFER_COHORTS) & d$landmark_days %in% METASTATIC_TRANSFER_LANDMARKS,
    intersect(c(needed,"uno_c"),names(d)),drop=FALSE]
  if(anyNA(d[keys]) || anyDuplicated(d[keys])) stop("Missing or duplicate S7 analysis keys")
  expected <- length(METASTATIC_TRANSFER_FAMILIES)*length(METASTATIC_TRANSFER_ENDPOINTS)*
    length(METASTATIC_TRANSFER_COHORTS)*length(METASTATIC_TRANSFER_LANDMARKS)
  if(nrow(d)!=expected) stop("Incomplete S7 export (",nrow(d)," of ",expected,
    " model x endpoint x cohort x landmark cells); rerun section 04 of testing/reviewer_v3_testing.ipynb")
  if(any(!is.finite(d$n) | d$n<0 | !is.finite(d$events) | d$events<0 | d$events>d$n))
    stop("Invalid S7 patient or event counts")
  if(any(is.finite(d$lower)!=is.finite(d$upper)) || any(d$lower>d$upper,na.rm=TRUE) ||
     any(c(d$mean_auc,d$lower,d$upper)<0 | c(d$mean_auc,d$lower,d$upper)>1,na.rm=TRUE))
    stop("Invalid S7 mean AUC(t) or confidence interval")
  # A metastatic cohort is a subset of the full cohort for the same model, endpoint and landmark.
  full <- d[d$cohort=="Full",c("model_family","landmark_days","endpoint","n","events")]
  m <- merge(d[d$cohort!="Full",],full,by=c("model_family","landmark_days","endpoint"),suffixes=c("","_full"))
  if(any(m$n>m$n_full | m$events>m$events_full)) stop("A metastatic S7 cohort is larger than its full cohort")
  d <- d[order(match(d$model_family,names(METASTATIC_TRANSFER_FAMILIES)),
    match(d$endpoint,names(METASTATIC_TRANSFER_ENDPOINTS)),d$landmark_days,
    match(d$cohort,names(METASTATIC_TRANSFER_COHORTS))),,drop=FALSE]
  rownames(d) <- NULL
  list(metastatic_mean_auc=d)
}

# One row per model family, laid out as Figure 5a: landmarks on x, one facet per endpoint,
# bars dodged by cohort. Cells under the notebook's event floor are labelled n/e.
# Only the top panel carries the cohort legend and the endpoint strips; no panel carries the x-axis
# title, which the scene draws once beneath all three (2026-12-16).
metastatic_transfer_panel <- function(d, family, tag, top=FALSE) {
  z <- d[d$model_family==family,,drop=FALSE]
  z$landmark <- factor(paste("Day",z$landmark_days),levels=paste("Day",METASTATIC_TRANSFER_LANDMARKS))
  z$endpoint_label <- factor(METASTATIC_TRANSFER_ENDPOINTS[z$endpoint],levels=METASTATIC_TRANSFER_ENDPOINTS)
  z$cohort_label <- factor(METASTATIC_TRANSFER_COHORTS[z$cohort],levels=METASTATIC_TRANSFER_COHORTS)
  z$value <- z$mean_auc; z$lo <- z$lower; z$hi <- z$upper
  dodge <- ggplot2::position_dodge(width=.84)
  p <- ggplot2::ggplot(z,ggplot2::aes(landmark,value,fill=cohort_label,group=cohort_label)) +
    ggplot2::geom_col(position=dodge,width=.8,na.rm=TRUE) +
    ggplot2::geom_hline(yintercept=.5,color="grey40",linetype="dotted",linewidth=.5) +
    ggplot2::geom_text(ggplot2::aes(y=.35,label=ifelse(is.finite(value),"","n/e")),position=dodge,
      size=2.3,color="grey40",show.legend=FALSE) +
    ggplot2::scale_fill_manual(values=METASTATIC_TRANSFER_COLORS,name=NULL,drop=FALSE) +
    ggplot2::facet_grid(.~endpoint_label) +
    ggplot2::labs(x=NULL,y=paste0(METASTATIC_TRANSFER_FAMILIES[[family]],"\nmean AUC(t)"),tag=tag) +
    federated_transfer_theme() +
    ggplot2::theme(legend.position=if(top) "top" else "none",plot.tag.position="topleft",
      plot.tag=ggplot2::element_text(face="bold",hjust=0,vjust=1),
      strip.text=if(top) ggplot2::element_text(face="bold") else ggplot2::element_blank(),
      legend.margin=ggplot2::margin(0,0,0,0),legend.box.spacing=grid::unit(2,"pt"),
      plot.margin=ggplot2::margin(if(top) 4 else 2,8,2,8)) +
    figure_mean_auc_layer(position=dodge,width=.25)
  auc_break_axis(p,upper=1.04)
}

metastatic_transfer_panels <- function(tables) {
  families <- names(METASTATIC_TRANSFER_FAMILIES)
  lapply(seq_along(families),function(i)
    metastatic_transfer_panel(tables$metastatic_mean_auc,families[[i]],letters[[i]],top=i==1L))
}

figure_stack_grobs <- function(plots, heights, bottom=NULL) {
  grobs <- lapply(plots,figure_plot_grob)
  widths <- do.call(grid::unit.pmax,lapply(grobs,function(g) g$widths))
  for(i in seq_along(grobs)) grobs[[i]]$widths <- widths
  gridExtra::arrangeGrob(grobs=grobs,ncol=1,heights=grid::unit(heights,"null"),bottom=bottom)
}

# Panel a is taller by its legend and endpoint strips; one x-axis title sits under the stack.
METASTATIC_TRANSFER_HEIGHTS <- c(1.32,1,1)
metastatic_transfer_scene <- function(tables) figure_stack_grobs(metastatic_transfer_panels(tables),
  METASTATIC_TRANSFER_HEIGHTS,bottom=grid::textGrob("Landmark after ADT initiation",
    gp=figure_text_gpar("axis_title")))

metastatic_transfer_caption <- function(manifest) c(
  "Supplementary Figure S7. Transfer of platinum-trained federated models to Dana-Farber within metastatic cohorts.",
  paste0("Mean AUC(t) of the frozen no-Dana-Farber elastic-net Cox (a), XGBoost (b) and dynamic DeepHit (c) models at ADT days 0 and 180",
    " for platinum (the training endpoint), NEPC (pathology tiers 1–3) and strict AVPC, in all scored patients (as Figure 5a) and three metastatic cohorts:",
    " LLM-abstracted metastatic disease anywhere in the record (Supplementary Figure S2), medication-based ADT intent for metastatic disease,",
    " and a dated metastasis on or before ADT initiation plus the landmark (the only definition available at prediction time)."),
  figure_adjustment_terms_note(deephit=TRUE),
  "The record-wide LLM and ADT-intent definitions use information after the landmark, so they are retrospective strata, not deployable subgroups. Nothing is refit; cohorts are subsets of the Figure 5a risk sets.",
  paste0("Mean AUC(t) is the IPCW cumulative/dynamic AUC on the federated week grid rebuilt in each cohort (event-time quartiles, at most 25 points);",
    " DeepHit scores CIF(h) at each grid week, elastic-net and XGBoost their risk score. 95% CIs from ",manifest$n_bootstrap,
    " patient bootstrap draws stratified by event status. Cells with fewer than ",manifest$min_events," events are not estimated (n/e)."),
  figure_mean_auc_note(),
  "Patients and events for every cell are in the source table. ADT, androgen-deprivation therapy; AVPC, aggressive-variant prostate cancer; NEPC, neuroendocrine prostate cancer; LLM, large language model.")

# ---- Main Figure 6 (formerly "v2"): subsequent IHC testing and lineage findings ----
# The notebook 05_IHC_v2 compiled figure, restyled for the manuscript: a continuous-score ORs for four outcomes
# (table: OR, LRT P, then top/bottom-quintile n/N (%)); b-c out-of-fold LR ROC curves for IHC testing and NE-positive IHC.
FIGURE6_V2_OUTCOMES <- c(ihc_tested="Lineage-panel IHC testing",ne_ihc_positive="Documented NE-positive IHC",
  pr_loss="Prostate-lineage loss",ar_loss="AR loss")
FIGURE6_V2_SHORT <- c(ihc_tested="IHC testing",ne_ihc_positive="NE-positive IHC",
  pr_loss="Prostate-lineage loss",ar_loss="AR loss")
FIGURE6_V2_ROC_OUTCOMES <- c("ihc_tested","ne_ihc_positive")
FIGURE6_V2_LANDMARKS <- c(`0`="Day 0",`180`="Day 180")
FIGURE6_V2_COLORS <- c(`Day 0`="#B58900",`Day 180`="#0072B2")   # as S8 (NEPC tiers)
FIGURE6_V2_SHAPES <- c(`Day 0`=16,`Day 180`=17)

# `populations`: the accepted population values; the export must hold exactly one of them.
figure6_v2_tables <- function(tables, outcomes=names(FIGURE6_V2_OUTCOMES), roc_outcomes=FIGURE6_V2_ROC_OUTCOMES,
    populations="all_scored", label="Figure 6 v2") {
  d <- tables$figure6_compiled_data; roc <- tables$roc_points
  keys <- c("outcome","landmark_days")
  need <- c(keys,"population","n","events","odds_ratio","or_low","or_high","p_lrt","high_n","high_N","high_pct",
    "low_n","low_N","low_pct","auc","auc_low","auc_high")
  if(!all(need %in% names(d))) stop("Missing Figure 6 v2 columns: ",paste(setdiff(need,names(d)),collapse=", "))
  if(!all(c("landmark_days","population","outcome","fpr","tpr") %in% names(roc))) stop("Missing ROC point columns")
  d <- d[d$population %in% populations & d$outcome %in% outcomes &
    d$landmark_days %in% as.numeric(names(FIGURE6_V2_LANDMARKS)),,drop=FALSE]
  if(anyDuplicated(d[keys]) || nrow(d)!=length(outcomes)*length(FIGURE6_V2_LANDMARKS) || length(unique(d$population))!=1L)
    stop(label," needs all ",length(outcomes)," outcomes at days 0 and 180 in one population; rerun notebook 05_IHC_v2")
  population <- d$population[1]
  if(any(!is.finite(d$n) | d$events<0 | d$events>d$n)) stop("Inconsistent ",label," counts")
  if(any(d$high_n>d$high_N | d$low_n>d$low_N | d$high_N>d$n | d$low_N>d$n,na.rm=TRUE)) stop("Invalid quintile counts")
  if(any(is.finite(d$auc) & !d$outcome %in% roc_outcomes))
    stop(label," AUCs outside the ROC outcomes; rerun notebook 05_IHC_v2")
  for(v in list(c("odds_ratio","or_low","or_high"),c("auc","auc_low","auc_high"))) {
    x <- d[[v[1]]]; lo <- d[[v[2]]]; hi <- d[[v[3]]]
    if(any(is.finite(lo)!=is.finite(hi)) || any(lo>hi | x<lo | x>hi,na.rm=TRUE)) stop("Invalid interval: ",v[1])
  }
  if(any(c(d$auc,d$auc_low,d$auc_high)<0 | c(d$auc,d$auc_low,d$auc_high)>1,na.rm=TRUE)) stop("AUC outside [0,1]")
  # Only the plotted curves of that population; OOF probability thresholds stay in the notebook output.
  roc <- roc[roc$population==population & roc$outcome %in% roc_outcomes &
    roc$landmark_days %in% d$landmark_days,c("landmark_days","outcome","fpr","tpr"),drop=FALSE]
  if(any(roc$fpr<0 | roc$fpr>1 | roc$tpr<0 | roc$tpr>1)) stop("Invalid ROC points")
  for(i in which(is.finite(d$auc))) if(!any(roc$outcome==d$outcome[i] & roc$landmark_days==d$landmark_days[i]))
    stop("Missing ROC curve for ",d$outcome[i]," at day ",d$landmark_days[i])
  d <- d[order(match(d$outcome,outcomes),d$landmark_days),,drop=FALSE]
  rownames(d) <- rownames(roc) <- NULL
  list(figure6_compiled_data=d,roc_points=roc)
}

figure6_v2_ci <- function(x,lo,hi,digits=2) ifelse(!is.finite(x),"Not estimable",ifelse(is.finite(lo),
  sprintf(paste0("%.",digits,"f (%.",digits,"f–%.",digits,"f)"),x,lo,hi),sprintf(paste0("%.",digits,"f; CI unavailable"),x)))
figure6_v2_p <- function(p) ifelse(!is.finite(p),"—",ifelse(p<.001,"<0.001",sprintf("%.3f",p)))
figure6_v2_count <- function(k,n) ifelse(is.finite(n) & n>0,sprintf("%s/%s (%.1f%%)",format(k,big.mark=",",trim=TRUE),
  format(n,big.mark=",",trim=TRUE),100*k/n),"Unavailable")

# Rows top to bottom: IHC testing, NE-positive IHC, prostate-lineage loss, AR loss; day 0/180 per outcome.
# The alternate tested-patients figure has no IHC-testing rows; spacing follows the outcomes present.
figure6_v2_rows <- function(d) {
  d$landmark <- factor(unname(FIGURE6_V2_LANDMARKS[as.character(d$landmark_days)]),levels=FIGURE6_V2_LANDMARKS)
  d$y <- -(seq_len(nrow(d))-1) - .45*(match(d$outcome,unique(d$outcome))-1)
  d
}

# A forest (log scale) beside its text table; both share rows and heights. `columns` maps headers
# to label vectors. Decluttered 2026-12-16: one y label per outcome (centred on its day-0/day-180 pair),
# events/patients moved into the table, and a Day 0 / Day 180 key in the forest's header row.
figure6_v2_forest <- function(d, estimate, lo, hi, columns, xlab, tag, positions) {
  d <- figure6_v2_rows(d)
  d$value <- d[[estimate]]; d$lo <- d[[lo]]; d$hi <- d[[hi]]
  groups <- stats::aggregate(y~outcome,d,mean)
  groups <- groups[order(match(groups$outcome,names(FIGURE6_V2_OUTCOMES))),,drop=FALSE]
  ylim <- c(min(d$y)-.6,1.05)
  ok <- is.finite(d$value) & is.finite(d$lo) & d$lo>0
  bounds <- c(d$lo[ok],d$hi[ok])
  xlim <- c(if(length(bounds)) min(.8,min(bounds)*.9) else .5,if(length(bounds)) max(2,max(bounds)*1.1) else 2)
  breaks <- c(.1,.25,.5,.75,1,1.5,2,3,5,10); breaks <- breaks[breaks>=xlim[1] & breaks<=xlim[2]]
  # Landmark key on the table's header row (above every estimate), placed by fraction of the log axis.
  at <- function(f) 10^(log10(xlim[1])+f*diff(log10(xlim)))
  key <- data.frame(landmark=factor(FIGURE6_V2_LANDMARKS,levels=FIGURE6_V2_LANDMARKS),
    x=at(c(.52,.76)),text_x=at(c(.55,.79)),y=.75)
  theme <- ggplot2::theme_classic() + figure_font_theme() +
    ggplot2::theme(legend.position="none",axis.ticks.y=ggplot2::element_blank(),axis.line.y=ggplot2::element_blank(),
      plot.margin=ggplot2::margin(8,4,8,8),plot.tag.position="topleft",
      plot.tag=ggplot2::element_text(face="bold",hjust=0,vjust=1))
  forest <- ggplot2::ggplot(d,ggplot2::aes(value,y,color=landmark,shape=landmark)) +
    ggplot2::geom_vline(xintercept=1,linetype="dashed",color="grey65") +
    ggplot2::geom_errorbar(data=d[ok,,drop=FALSE],ggplot2::aes(xmin=lo,xmax=hi),orientation="y",width=.18,linewidth=.6) +
    ggplot2::geom_point(data=d[ok,,drop=FALSE],size=2.5) +
    ggplot2::geom_point(data=key,ggplot2::aes(x,y),size=2.5) +
    ggplot2::geom_text(data=key,ggplot2::aes(text_x,y,label=landmark),inherit.aes=FALSE,hjust=0,color="black",
      size=FIGURE_FONT_SIZES[["body"]]/ggplot2::.pt,family=FIGURE_FONT) +
    ggplot2::scale_color_manual(values=FIGURE6_V2_COLORS,drop=FALSE) +
    ggplot2::scale_shape_manual(values=FIGURE6_V2_SHAPES,drop=FALSE) +
    ggplot2::scale_x_log10(limits=xlim,breaks=breaks,labels=function(x) format(x,drop0trailing=TRUE)) +
    ggplot2::scale_y_continuous(limits=ylim,breaks=groups$y,labels=unname(FIGURE6_V2_SHORT[groups$outcome]),
      expand=ggplot2::expansion(0)) +
    ggplot2::labs(x=xlab,y=NULL,tag=tag) + theme
  cells <- do.call(rbind,lapply(seq_along(columns),function(j) data.frame(x=positions[j],y=d$y,label=columns[[j]],
    hjust=if(j==length(columns) && positions[j]>.9) 1 else 0)))
  headers <- data.frame(x=positions,y=.75,label=names(columns),hjust=ifelse(positions>.9,1,0))
  table <- ggplot2::ggplot(cells,ggplot2::aes(x,y,label=label,hjust=hjust)) +
    ggplot2::geom_text(size=FIGURE_FONT_SIZES[["body"]]/ggplot2::.pt,family=FIGURE_FONT) +
    ggplot2::geom_text(data=headers,fontface="bold",size=FIGURE_FONT_SIZES[["body"]]/ggplot2::.pt,family=FIGURE_FONT) +
    ggplot2::scale_x_continuous(limits=c(0,1),expand=ggplot2::expansion(0)) +
    ggplot2::scale_y_continuous(limits=ylim,expand=ggplot2::expansion(0)) +
    # Blank tag and white axis title keep this gtable aligned with the forest's.
    ggplot2::labs(x=xlab,y=NULL,tag=" ") + theme +
    ggplot2::theme(axis.text=ggplot2::element_blank(),axis.ticks=ggplot2::element_blank(),axis.line=ggplot2::element_blank(),
      axis.title.x=ggplot2::element_text(color="white"),plot.margin=ggplot2::margin(8,8,8,4))
  list(plot=forest,labels=table,data=d)
}

# a: OR forest; table columns events/patients, OR (95% CI), P (LRT), then descriptive top/bottom-quintile n/N (%) rightmost.
figure6_v2_association_panel <- function(d, tail_percent=20) figure6_v2_forest(d,"odds_ratio","or_low","or_high",
  columns=stats::setNames(list(sprintf("%s/%s",format(d$events,big.mark=",",trim=TRUE),format(d$n,big.mark=",",trim=TRUE)),
    figure6_v2_ci(d$odds_ratio,d$or_low,d$or_high),figure6_v2_p(d$p_lrt),
    figure6_v2_count(d$high_n,d$high_N),figure6_v2_count(d$low_n,d$low_N)),
    c("Events/N","OR (95% CI)","P (LRT)",sprintf("Top %g%%",tail_percent),sprintf("Bottom %g%%",tail_percent))),
  xlab="Odds ratio per score SD",tag="a",positions=c(0,.15,.41,.54,1))

# b-c: one ROC panel per outcome, both landmarks; the legend gives each out-of-fold LR AUC (95% CI).
figure6_v2_roc_panel <- function(d, roc, outcome, tag) {
  rows <- d[d$outcome==outcome,,drop=FALSE]
  rows$landmark <- unname(FIGURE6_V2_LANDMARKS[as.character(rows$landmark_days)])
  legend <- stats::setNames(paste0(rows$landmark,": ",figure6_v2_ci(rows$auc,rows$auc_low,rows$auc_high)),rows$landmark)
  z <- roc[roc$outcome==outcome,,drop=FALSE]
  z$landmark <- factor(unname(FIGURE6_V2_LANDMARKS[as.character(z$landmark_days)]),levels=FIGURE6_V2_LANDMARKS)
  z <- z[order(z$landmark,z$fpr,z$tpr),,drop=FALSE]
  ggplot2::ggplot(z,ggplot2::aes(fpr,tpr,color=landmark,linetype=landmark)) +
    ggplot2::geom_abline(slope=1,intercept=0,linetype="dotted",color="grey65") +
    ggplot2::geom_path(linewidth=.8) +
    ggplot2::scale_color_manual(values=FIGURE6_V2_COLORS,labels=legend,drop=FALSE,name="Out-of-fold LR AUC (95% CI)") +
    ggplot2::scale_linetype_manual(values=c(`Day 0`="solid",`Day 180`="dashed"),labels=legend,drop=FALSE,
      name="Out-of-fold LR AUC (95% CI)") +
    ggplot2::coord_equal(xlim=c(0,1),ylim=c(0,1),expand=FALSE) +
    ggplot2::labs(x="False-positive rate",y="True-positive rate",title=FIGURE6_V2_OUTCOMES[[outcome]],tag=tag) +
    ggplot2::theme_classic() + figure_font_theme() +
    ggplot2::theme(legend.position="inside",legend.position.inside=c(.98,.03),legend.justification=c(1,0),legend.background=ggplot2::element_blank(),
      legend.key.width=grid::unit(1.4,"lines"),plot.tag.position="topleft",
      plot.tag=ggplot2::element_text(face="bold",hjust=0,vjust=1),plot.margin=ggplot2::margin(8,14,8,8))
}

figure6_v2_panels <- function(tables, tail_percent=20) {
  d <- tables$figure6_compiled_data
  list(association=figure6_v2_association_panel(d,tail_percent),
    roc_ihc=figure6_v2_roc_panel(d,tables$roc_points,"ihc_tested","b"),
    roc_ne=figure6_v2_roc_panel(d,tables$roc_points,"ne_ihc_positive","c"))
}

figure6_v2_row <- function(panel, widths) {
  grobs <- list(figure_plot_grob(panel$plot),figure_plot_grob(panel$labels))
  heights <- do.call(grid::unit.pmax,lapply(grobs,function(g) g$heights))
  for(i in seq_along(grobs)) grobs[[i]]$heights <- heights
  gridExtra::arrangeGrob(grobs=grobs,nrow=1,widths=widths)
}

# The forest's y labels are outcome names only (2026-12-16), so the table gets the width for its five columns.
FIGURE6_V2_ROW_WIDTHS <- c(4.4,5.6)
# 2026-12-16: Figure 6 is 20% wider than the shared manuscript canvas, with every font 20% larger (the
# table columns keep their spacing because the width grows with the text); height 9.6 -> 10.4 in.
FIGURE6_V2_WIDTH <- FIGURE_MANUSCRIPT_WIDTH*1.2
FIGURE6_V2_FONT_SCALE <- 1.2
figure6_v2_scene <- function(tables, manifest=NULL) {
  old <- options(compass.figure_font_scale=FIGURE6_V2_FONT_SCALE); on.exit(options(old),add=TRUE)
  tail <- if(is.null(manifest$tail_fraction)) 20 else 100*manifest$tail_fraction
  p <- figure6_v2_panels(tables,tail)
  roc <- gridExtra::arrangeGrob(figure_plot_grob(p$roc_ihc),figure_plot_grob(p$roc_ne),ncol=2)
  # No footer under the ROC x-axes (2026-12-16); the landmark key is in panel a, the IHC note in the caption.
  gridExtra::arrangeGrob(figure6_v2_row(p$association,FIGURE6_V2_ROW_WIDTHS),roc,
    ncol=1,heights=grid::unit(c(1,1.05),"null"))
}

# The notebook's caption, with the manuscript's lower-case panel letters. The figure was "Figure 6 v2" until it
# replaced the original Figure 6 (2026-12-16); older manifests may still say so.
figure6_v2_caption <- function(manifest) {
  x <- manifest$caption
  if(is.null(x) || !nzchar(x)) stop("Figure 6 manifest has no caption; rerun notebook 05_IHC_v2")
  for(k in c("A","B","C")) x <- gsub(paste0("(",k,")"),paste0("(",tolower(k),")"),x,fixed=TRUE)
  x <- sub("^Figure 6 \\(v2\\)\\.","Figure 6.",x)
  c(x,"In a, points and bars show odds ratios and 95% CIs at ADT days 0 (circles) and 180 (triangles); events/N are patients with the finding among all scored patients.",
    "NE-positive IHC includes focal/weak staining; morphology-only diagnoses do not qualify.",
    "The extraction is rule-based from pathology reports; testing opportunities and follow-up vary between patients.",
    figure_adjustment_terms_note())
}

# ---- Alternate Figure 6: tested patients only --------------------------------------------
# Same estimators and panel styles as Figure 6, restricted by the notebook to patients with documented staining
# (manifest$population): a ORs for NE-positive IHC, prostate-lineage loss and AR loss; b-d their out-of-fold LR
# ROC curves. IHC testing is not an outcome here. Not a manuscript figure unless it replaces Figure 6.
FIGURE6_TESTED_OUTCOMES <- c("ne_ihc_positive","pr_loss","ar_loss")
FIGURE6_TESTED_POPULATIONS <- c(ihc_tested="patients with lineage-panel IHC",ne_tested="patients with NE IHC",
  full_panel="patients with a full lineage panel")

figure6_tested_tables <- function(tables) {
  t <- figure6_v2_tables(tables,outcomes=FIGURE6_TESTED_OUTCOMES,roc_outcomes=FIGURE6_TESTED_OUTCOMES,
    populations=names(FIGURE6_TESTED_POPULATIONS),label="Alternate Figure 6 (tested patients)")
  # One tested cohort per landmark feeds every outcome.
  d <- t$figure6_compiled_data
  if(any(tapply(d$n,d$landmark_days,function(x) length(unique(x)))!=1L))
    stop("Alternate Figure 6 outcomes do not share one tested cohort; rerun notebook 05_IHC_v2")
  t
}

figure6_tested_panels <- function(tables, tail_percent=20) {
  d <- tables$figure6_compiled_data
  roc <- lapply(seq_along(FIGURE6_TESTED_OUTCOMES),function(i)
    figure6_v2_roc_panel(d,tables$roc_points,FIGURE6_TESTED_OUTCOMES[[i]],letters[[i+1L]]))
  c(list(association=figure6_v2_association_panel(d,tail_percent)),
    stats::setNames(roc,paste0("roc_",FIGURE6_TESTED_OUTCOMES)))
}

# Three ROC panels share the width two have in Figure 6, so this figure keeps the unscaled manuscript fonts.
FIGURE6_TESTED_HEIGHT <- 8.4
figure6_tested_scene <- function(tables, manifest=NULL) {
  tail <- if(is.null(manifest$tail_fraction)) 20 else 100*manifest$tail_fraction
  p <- figure6_tested_panels(tables,tail)
  roc <- gridExtra::arrangeGrob(grobs=lapply(p[-1L],figure_plot_grob),ncol=length(p)-1L)
  gridExtra::arrangeGrob(figure6_v2_row(p$association,FIGURE6_V2_ROW_WIDTHS),roc,
    ncol=1,heights=grid::unit(c(1,1.05),"null"))
}

figure6_tested_caption <- function(manifest) {
  x <- manifest$caption
  if(is.null(x) || !nzchar(x)) stop("Alternate Figure 6 manifest has no caption; rerun notebook 05_IHC_v2")
  for(k in c("A","B","C","D")) x <- gsub(paste0("(",k,")"),paste0("(",tolower(k),")"),x,fixed=TRUE)
  population <- FIGURE6_TESTED_POPULATIONS[[manifest$population]]
  c(x,paste0("In a, points and bars show odds ratios and 95% CIs at ADT days 0 (circles) and 180 (triangles); events/N are patients with the finding among ",
      population,"."),
    "The extraction is rule-based from pathology reports; follow-up varies between patients.",
    figure_adjustment_terms_note())
}

# ---- Shared runner -------------------------------------------------------------------
# section: main or supplement; input(config) overrides the reviewer_v3_data/<notebook> location (for the testing
# sections, <notebook> is the section's output folder inside notebook_file);
# scene(tables, manifest) may use the manifest (e.g. Figure 6 v2's quintile fraction).
REVIEWER_SUPPLEMENTS <- list(
  metastatic_transfer=list(notebook="04_metastatic_transfer",notebook_file="reviewer_v3_testing.ipynb",figure="S7_metastatic_transfer",
    files="metastatic_mean_auc.csv",tables=metastatic_transfer_tables,scene=metastatic_transfer_scene,
    panels=function(t) metastatic_transfer_panels(t),caption=metastatic_transfer_caption,height=7.2),
  # Main Figure 6 (relabelled from "Figure 6 v2" 2026-12-16; it replaced the original IHC Figure 6, which is retired
  # and wrote the same filename). Manifests written before the relabel name the old figure, so both are accepted.
  ihc_validation_v2=list(notebook="05_IHC_v2",notebook_dir="manuscript",figure="06_ihc_validation",
    manifest_figures=c("06_ihc_validation","06_ihc_validation_v2"),retired="06_ihc_validation_v2",
    section="main",files=c("figure6_compiled_data.csv","roc_points.csv"),
    input=function(config) {
      root <- config$figure6_testing_root
      if(is.null(root)) root <- file.path(config$data_root,"text_interpretation","post_landmark","figure_6_testing")
      root
    },
    tables=figure6_v2_tables,scene=figure6_v2_scene,
    panels=function(t) {p <- figure6_v2_panels(t); list(p$association$plot,p$association$labels,p$roc_ihc,p$roc_ne)},
    # OOF probability thresholds are per-patient values; they never enter the snapshot or manuscript_data.
    private_columns="threshold",caption=figure6_v2_caption,height=10.4,width=FIGURE6_V2_WIDTH),
  # Alternate Figure 6 restricted to tested patients: the notebook's last analysis section, exported to the
  # tested_subset/ folder of the Figure 6 exports with its own manifest.
  ihc_validation_tested=list(notebook="05_IHC_v2",notebook_dir="manuscript",figure="06_ihc_validation_tested",
    section="main",files=c("figure6_compiled_data.csv","roc_points.csv"),
    input=function(config) file.path(REVIEWER_SUPPLEMENTS$ihc_validation_v2$input(config),"tested_subset"),
    tables=figure6_tested_tables,scene=figure6_tested_scene,
    panels=function(t) {p <- figure6_tested_panels(t); c(list(p$association$plot,p$association$labels),unname(p[-1L]))},
    private_columns="threshold",caption=figure6_tested_caption,height=FIGURE6_TESTED_HEIGHT,width=FIGURE6_V2_WIDTH))

reviewer_supplement_input <- function(config, key) {
  root <- config$reviewer_v3_data_root
  if(is.null(root)) root <- file.path(config$fig_root,"reviewer_v3_data")
  file.path(root,REVIEWER_SUPPLEMENTS[[key]]$notebook)
}

run_reviewer_supplement_workflow <- function(config,key,stage,script_dir,prepare_overwrite=FALSE,render_overwrite=FALSE,dpi=200) {
  stage <- match.arg(stage,c("all","prepare","render"))
  spec <- REVIEWER_SUPPLEMENTS[[key]]
  if(is.null(spec)) stop("Unknown reviewer supplement: ",key)
  input <- if(is.null(spec$input)) reviewer_supplement_input(config,key) else spec$input(config)
  section <- if(is.null(spec$section)) "supplement" else spec$section
  notebook <- if(!is.null(spec$notebook_file)) paste0(file.path("testing",spec$notebook_file)," (section ",substr(spec$notebook,1,2),")") else
    file.path(if(is.null(spec$notebook_dir)) "testing" else spec$notebook_dir,paste0(spec$notebook,".ipynb"))
  cache <- file.path(config$cache_root,key)
  output_root <- config$manuscript_fig_root
  if(is.null(output_root)) output_root <- file.path(config$fig_root,"ADT_figures")
  data_root <- figure_manuscript_data_root(config)
  nested <- function(x,y) identical(figure_absolute_path(x),figure_absolute_path(y)) ||
    startsWith(figure_absolute_path(x),paste0(figure_absolute_path(y),"/"))
  if(nested(input,output_root) || nested(output_root,input) || nested(cache,output_root) || nested(output_root,cache) ||
     nested(data_root,output_root))
    stop(spec$figure," inputs/cache, figure exports and figure data must be separate, non-nested directories")
  dir.create(cache,recursive=TRUE,showWarnings=FALSE)
  snapshot <- file.path(cache,"prepared.rds")
  if(stage!="render") {
    path <- file.path(input,"figure_manifest.json")
    if(!file.exists(path)) stop("Run the export cell of ",notebook," first: ",path)
    manifest <- jsonlite::fromJSON(path)
    if(!identical(as.integer(manifest$schema_version),1L) || !identical(manifest$status,"complete") ||
       !manifest$figure %in% (if(is.null(spec$manifest_figures)) spec$figure else spec$manifest_figures) || !setequal(manifest$landmarks,METASTATIC_TRANSFER_LANDMARKS) ||
       !identical(manifest$config,"both"))
      stop("Invalid ",spec$figure," manifest: ",path)
    if(!setequal(manifest$files$name,spec$files) || anyDuplicated(manifest$files$name)) stop("Invalid ",spec$figure," file list")
    paths <- file.path(input,manifest$files$name)
    if(any(!file.exists(paths)) || !identical(unname(tools::md5sum(paths)),manifest$files$md5))
      stop(spec$figure," exports changed; rerun ",notebook)
    signature <- list(manifest=unname(tools::md5sum(path)),
      code=unname(tools::md5sum(file.path(script_dir,c("reviewer_supplements.R","figure_typography.R","manuscript_data.R")))),
      font=FIGURE_FONT,typography=FIGURE_TYPOGRAPHY,mean_auc_display=figure_mean_auc_display())
    old <- if(file.exists(snapshot)) readRDS(snapshot) else NULL
    if(prepare_overwrite || is.null(old) || !identical(old$signature,signature)) {
      source_tables <- stats::setNames(lapply(paths,function(p) utils::read.csv(p,stringsAsFactors=FALSE,check.names=FALSE)),
        tools::file_path_sans_ext(manifest$files$name))
      source_tables <- lapply(source_tables,function(x) x[,setdiff(names(x),spec$private_columns),drop=FALSE])
      tables <- spec$tables(source_tables)
      figure_atomic_rds(list(signature=signature,manifest=manifest,tables=tables,source_tables=source_tables,
        plot=if(length(formals(spec$scene))>1L) spec$scene(tables,manifest) else spec$scene(tables)),snapshot)
    }
  }
  if(!file.exists(snapshot)) stop("No prepared ",spec$figure,"; run final_figure_data_prep.R first")
  prepared <- readRDS(snapshot)
  if(!identical(prepared$signature$mean_auc_display,figure_mean_auc_display()))
    stop("Mean AUC(t) display changed; rerun final_figure_data_prep.R with COMPASS_MEAN_AUC_DISPLAY=",figure_mean_auc_display())
  if(stage!="prepare") {
    filename <- paste0(spec$figure,".pdf")
    dir.create(file.path(output_root,section),recursive=TRUE,showWarnings=FALSE)
    path <- file.path(output_root,section,filename)
    receipt <- file.path(cache,"rendered.rds")
    signature <- list(prepared=prepared$signature,output=figure_absolute_path(path),
      data=figure_absolute_path(data_root),dpi=dpi)
    previous <- if(file.exists(receipt)) readRDS(receipt) else NULL
    unchanged <- file.exists(path) && identical(previous$pdf,unname(tools::md5sum(path)))
    if(render_overwrite || !identical(previous$signature,signature) || !unchanged) {
      temporary <- tempfile(paste0(".",key,"-"),tmpdir=dirname(path),fileext=".pdf")
      ggplot2::ggsave(temporary,prepared$plot,width=if(is.null(spec$width)) FIGURE_MANUSCRIPT_WIDTH else spec$width,height=spec$height,dpi=dpi,
        device=figure_pdf_device,bg="white")
      if(!file.rename(temporary,path)) stop("Cannot publish ",spec$figure)
    }
    data_out <- file.path(data_root,section,key)
    dir.create(data_out,recursive=TRUE,showWarnings=FALSE)
    for(name in names(prepared$tables))
      utils::write.csv(prepared$tables[[name]],file.path(data_out,paste0(name,".csv")),row.names=FALSE,na="")
    jsonlite::write_json(prepared$manifest,file.path(data_out,"provenance.json"),auto_unbox=TRUE,pretty=TRUE)
    writeLines(spec$caption(prepared$manifest),file.path(data_out,"caption.txt"))
    figure_atomic_rds(list(signature=signature,pdf=unname(tools::md5sum(path))),receipt)
    manuscript_publish_standalone(config,file.path(section,filename),spec$panels(prepared$tables),
      c(stats::setNames(prepared$tables,paste0("shown_",names(prepared$tables))),
        stats::setNames(prepared$source_tables,paste0("source_",names(prepared$source_tables)))),
      file.path(data_out,"caption.txt"),
      list(preparation=prepared$signature,analysis_manifest=prepared$manifest,figure_md5=unname(tools::md5sum(path))))
    # Earlier filenames of this figure (PDF and manuscript_data bundle) move into the cache after a successful render.
    for(retired in spec$retired) for(old in c(file.path(output_root,section,paste0(retired,".pdf")),
                                             file.path(output_root,"manuscript_data",section,retired))) if(file.exists(old)) {
      parent <- file.path(cache,"previous_exports")
      dir.create(parent,showWarnings=FALSE)
      archive <- tempfile("renamed-",tmpdir=parent)
      dir.create(archive)
      if(!file.rename(old,file.path(archive,basename(old)))) stop("Cannot retire ",old)
    }
    message(spec$figure,": ",path)
  }
  invisible(list(snapshot=snapshot,key=key))
}
