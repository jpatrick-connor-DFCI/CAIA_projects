# Notebook-fed figures rendered from aggregate tables only (no fits):
#   S7  testing/reviewer_v3_testing.ipynb section 04: transfer mean AUC(t) within metastatic cohorts.
#   S8  testing/reviewer_v3_testing.ipynb section 07: AVPC criterion distribution and transfer by criterion.
#   S10 manuscript/04_federated_transfer.ipynb (last section): models refit without adjustment terms.
#   Main Figure 6 v2  manuscript/05_IHC_v2: IHC testing / lineage findings.
# Each notebook (section) writes its tables and figure_manifest.json (md5 per file); S7/S8 to
# <COMPASS_FIG_ROOT>/reviewer_v3_data/<section folder>/, Figure 6 v2 to
# <COMPASS_DATA_ROOT>/text_interpretation/post_landmark/figure_6_testing/. Changed or incomplete exports are refused.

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
metastatic_transfer_panel <- function(d, family, tag, legend=FALSE) {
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
    ggplot2::labs(x="Landmark after ADT initiation",y=paste0(METASTATIC_TRANSFER_FAMILIES[[family]],"\nmean AUC(t)"),tag=tag) +
    federated_transfer_theme() +
    ggplot2::theme(legend.position=if(legend) "top" else "none",plot.tag.position="topleft",
      plot.tag=ggplot2::element_text(face="bold",hjust=0,vjust=1)) +
    figure_mean_auc_layer(position=dodge,width=.25)
  auc_break_axis(p,upper=1.04)
}

metastatic_transfer_panels <- function(tables) {
  families <- names(METASTATIC_TRANSFER_FAMILIES)
  lapply(seq_along(families),function(i)
    metastatic_transfer_panel(tables$metastatic_mean_auc,families[[i]],letters[[i]],legend=i==1L))
}

figure_stack_grobs <- function(plots, heights) {
  grobs <- lapply(plots,figure_plot_grob)
  widths <- do.call(grid::unit.pmax,lapply(grobs,function(g) g$widths))
  for(i in seq_along(grobs)) grobs[[i]]$widths <- widths
  gridExtra::arrangeGrob(grobs=grobs,ncol=1,heights=grid::unit(heights,"null"))
}

metastatic_transfer_scene <- function(tables) figure_stack_grobs(metastatic_transfer_panels(tables),c(1.18,1,1))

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

# ---- S8: AVPC criteria ---------------------------------------------------------
AVPC_CRITERIA <- c(C1="Small-cell histology",C2="Exclusively visceral metastases",
  C3="Predominantly lytic bone metastases",C4="Bulky nodal or prostate/pelvic mass",
  C5="Low PSA with high-volume bone metastases",C6="NE markers with high LDH/CEA",
  C7="Rapid progression on ADT")
# Panel c rows: strict AVPC and the criteria with enough events to estimate (keys -> source endpoint).
AVPC_CRITERIA_SHOWN <- c(avpc="AVPC (strict)",c1="C1",c3="C3",c4="C4",c7="C7")
AVPC_CRITERIA_LABELS <- c(avpc="AVPC (strict)",c1="C1 small-cell",c3="C3 lytic bone",c4="C4 bulky mass",
  c7="C7 rapid progression")

avpc_criteria_tables <- function(tables) {
  counts <- tables$avpc_criterion_counts; patterns <- tables$avpc_criterion_patterns
  perf <- tables$transfer_by_avpc_criterion
  need <- list(counts=c("criterion","cases","total_cases"),patterns=c("pattern","cases","n_criteria"),
    perf=c("endpoint","landmark_days","n","events","mean_auc","lower","upper"))
  have <- list(counts=counts,patterns=patterns,perf=perf)
  for(name in names(need)) if(!all(need[[name]] %in% names(have[[name]])))
    stop("Missing columns in AVPC criterion table ",name,": ",paste(setdiff(need[[name]],names(have[[name]])),collapse=", "))
  total <- unique(counts$total_cases)
  if(length(total)!=1L || !is.finite(total) || total<1) stop("Inconsistent AVPC case total")
  per <- counts[counts$criterion %in% names(AVPC_CRITERIA),,drop=FALSE]
  if(!setequal(per$criterion,names(AVPC_CRITERIA)) || anyDuplicated(per$criterion)) stop("AVPC counts need C1-C7 once each")
  if(anyDuplicated(patterns$pattern) || any(patterns$cases<1) || sum(patterns$cases)!=total)
    stop("AVPC criterion combinations do not add up to the AVPC cases")
  on <- lapply(strsplit(patterns$pattern,"+",fixed=TRUE),function(x) setdiff(x,"none"))
  if(any(!unlist(on) %in% names(AVPC_CRITERIA)) || any(lengths(on)!=patterns$n_criteria))
    stop("Invalid AVPC criterion combination")
  implied <- vapply(per$criterion,function(k) sum(patterns$cases[vapply(on,function(x) k %in% x,logical(1))]),numeric(1))
  if(any(implied!=per$cases)) stop("AVPC per-criterion counts disagree with the combinations")
  perf <- perf[perf$endpoint %in% AVPC_CRITERIA_SHOWN & perf$landmark_days %in% METASTATIC_TRANSFER_LANDMARKS,,drop=FALSE]
  if(anyDuplicated(perf[c("endpoint","landmark_days")]) ||
     nrow(perf)!=length(AVPC_CRITERIA_SHOWN)*length(METASTATIC_TRANSFER_LANDMARKS))
    stop("Incomplete AVPC criterion transfer export; rerun section 07 of testing/reviewer_v3_testing.ipynb")
  if(any(!is.finite(perf$n) | !is.finite(perf$events) | perf$events<0 | perf$events>perf$n) ||
     any(is.finite(perf$lower)!=is.finite(perf$upper)) || any(perf$lower>perf$upper,na.rm=TRUE) ||
     any(c(perf$mean_auc,perf$lower,perf$upper)<0 | c(perf$mean_auc,perf$lower,perf$upper)>1,na.rm=TRUE))
    stop("Invalid AVPC criterion transfer estimates")
  perf$outcome <- names(AVPC_CRITERIA_SHOWN)[match(perf$endpoint,AVPC_CRITERIA_SHOWN)]
  per <- per[match(names(AVPC_CRITERIA),per$criterion),c("criterion","cases","total_cases"),drop=FALSE]
  patterns <- patterns[order(-patterns$cases,patterns$n_criteria,patterns$pattern),c("pattern","cases","n_criteria"),drop=FALSE]
  rownames(per) <- rownames(patterns) <- rownames(perf) <- NULL
  list(criterion_counts=per,criterion_patterns=patterns,transfer_by_criterion=perf)
}

avpc_criteria_theme <- function() ggplot2::theme_classic() + figure_font_theme() +
  ggplot2::theme(plot.tag.position="topleft",plot.tag=ggplot2::element_text(face="bold",hjust=0,vjust=1),
    plot.margin=ggplot2::margin(8,8,8,8))

# a: cases meeting each criterion (not mutually exclusive), with the share of AVPC cases.
avpc_criterion_count_panel <- function(counts) {
  d <- counts
  d$label <- factor(paste(d$criterion,AVPC_CRITERIA[d$criterion]),levels=rev(paste(names(AVPC_CRITERIA),AVPC_CRITERIA)))
  d$text <- sprintf("%d (%.0f%%)",as.integer(d$cases),100*d$cases/d$total_cases)
  ggplot2::ggplot(d,ggplot2::aes(cases,label)) +
    ggplot2::geom_col(fill="#2a78d6",width=.7) +
    ggplot2::geom_text(ggplot2::aes(label=text),hjust=-.12,size=2.5) +
    ggplot2::scale_x_continuous(expand=ggplot2::expansion(mult=c(0,.32))) +
    ggplot2::labs(x=sprintf("AVPC cases meeting the criterion (of %s)",format(d$total_cases[1],big.mark=",")),y=NULL,tag="a") +
    avpc_criteria_theme()
}

# b: UpSet-style exact combinations; bars above a criterion matrix on the same x positions.
# Only the AVPC_CRITERIA_TOP_PATTERNS most frequent combinations are drawn (ties broken by fewer
# criteria, then name, as sorted in avpc_criteria_tables); criterion_patterns.csv keeps them all.
AVPC_CRITERIA_TOP_PATTERNS <- 10L
avpc_criterion_upset_panels <- function(patterns) {
  patterns <- utils::head(patterns,AVPC_CRITERIA_TOP_PATTERNS)
  levels <- patterns$pattern
  bars <- ggplot2::ggplot(transform(patterns,pattern=factor(pattern,levels=levels)),ggplot2::aes(pattern,cases)) +
    ggplot2::geom_col(fill="#2a78d6",width=.7) +
    ggplot2::geom_text(ggplot2::aes(label=cases),vjust=-.4,size=2.5) +
    ggplot2::scale_y_continuous(expand=ggplot2::expansion(mult=c(0,.15))) +
    ggplot2::labs(x=NULL,y="AVPC cases",tag="b") + avpc_criteria_theme() +
    ggplot2::theme(axis.text.x=ggplot2::element_blank(),axis.ticks.x=ggplot2::element_blank(),
      axis.line.x=ggplot2::element_blank(),plot.margin=ggplot2::margin(8,8,0,8))
  grid_rows <- expand.grid(pattern=levels,criterion=names(AVPC_CRITERIA),stringsAsFactors=FALSE)
  members <- stats::setNames(strsplit(levels,"+",fixed=TRUE),levels)
  grid_rows$on <- mapply(function(p,k) k %in% members[[p]],grid_rows$pattern,grid_rows$criterion)
  grid_rows$y <- length(AVPC_CRITERIA)+1L-match(grid_rows$criterion,names(AVPC_CRITERIA))
  grid_rows$pattern <- factor(grid_rows$pattern,levels=levels)
  spans <- do.call(rbind,lapply(levels,function(p) {
    y <- grid_rows$y[grid_rows$pattern==p & grid_rows$on]
    if(length(y)<2L) return(NULL)
    data.frame(pattern=factor(p,levels=levels),lo=min(y),hi=max(y))
  }))
  matrix <- ggplot2::ggplot(grid_rows,ggplot2::aes(pattern,y)) +
    ggplot2::geom_point(ggplot2::aes(color=on),size=2) +
    (if(!is.null(spans)) ggplot2::geom_linerange(data=spans,ggplot2::aes(x=pattern,ymin=lo,ymax=hi),
      inherit.aes=FALSE,color="#222222",linewidth=.6) else NULL) +
    ggplot2::scale_color_manual(values=c(`TRUE`="#222222",`FALSE`="#DDDDDD"),guide="none") +
    ggplot2::scale_y_continuous(breaks=seq_along(AVPC_CRITERIA),labels=rev(names(AVPC_CRITERIA)),
      expand=ggplot2::expansion(add=.6)) +
    # A blank tag keeps the gtable layout identical to the bars, so their columns align.
    ggplot2::labs(x="Exact criterion combination",y=NULL,tag=" ") + avpc_criteria_theme() +
    ggplot2::theme(axis.text.x=ggplot2::element_blank(),axis.ticks=ggplot2::element_blank(),
      axis.line=ggplot2::element_blank(),plot.margin=ggplot2::margin(0,8,8,8))
  list(bars=bars,matrix=matrix)
}

# c: transferred XGBoost score, strict AVPC and each criterion as its own endpoint (S6 layout).
avpc_criterion_transfer_panel <- function(perf) figure_validation_panel(perf,AVPC_CRITERIA_LABELS,
  "mean_auc","lower","upper",NULL,"Mean AUC(t)",tag="c",headers=FALSE)

avpc_criteria_panels <- function(tables) c(list(counts=avpc_criterion_count_panel(tables$criterion_counts)),
  avpc_criterion_upset_panels(tables$criterion_patterns),list(transfer=avpc_criterion_transfer_panel(tables$transfer_by_criterion)))

AVPC_CRITERIA_BOTTOM_SHARE <- 1.6
avpc_criteria_scene <- function(tables) {
  p <- avpc_criteria_panels(tables)
  upset <- figure_stack_grobs(list(p$bars,p$matrix),c(1.5,1))
  top <- gridExtra::arrangeGrob(figure_plot_grob(p$counts),upset,ncol=2,widths=c(4.2,5.8))
  forest <- list(figure_plot_grob(p$transfer$plot),figure_plot_grob(p$transfer$labels))
  heights <- do.call(grid::unit.pmax,lapply(forest,function(g) g$heights))
  for(i in seq_along(forest)) forest[[i]]$heights <- heights
  bottom <- gridExtra::arrangeGrob(grobs=forest,nrow=1,widths=c(6.2,3.8),
    bottom=grid::textGrob(paste0("●  Day 0       ▲  Day 180     |     Landmarks after ADT initiation; ",
      if(figure_mean_auc_ci()) "bars show 95% CIs" else "mean AUC(t) values label points"),gp=figure_text_gpar("legend")))
  # Panel c is ~40% taller than the 1.15 share (2026-12-13); the page height grows to keep a/b at their size.
  gridExtra::arrangeGrob(top,bottom,ncol=1,heights=grid::unit(c(1,AVPC_CRITERIA_BOTTOM_SHARE),"null"))
}

avpc_criteria_caption <- function(manifest) c(
  "Supplementary Figure S8. Aparicio criteria supporting the AVPC labels and transfer of the federated XGBoost score by criterion.",
  paste0("(a) Number (%) of the ",format(manifest$n_avpc_cases,big.mark=",")," LLM-labelled AVPC cases in the Dana-Farber analysis cohort meeting each criterion (C1–C7, Aparicio et al. 2013); criteria are not mutually exclusive.",
    " (b) The ",AVPC_CRITERIA_TOP_PATTERNS," most frequent exact criterion combinations among the same cases (bars) and the criteria in each combination (filled dots); all combinations are listed in the source table."),
  paste0("(c) Mean AUC(t) of the frozen no-Dana-Farber XGBoost platinum score at ADT days 0 and 180 for strict AVPC (as Figure 5a) and for criteria C1, C3, C4 and C7, each scored as its own endpoint",
    " in the whole cohort (the first dated occurrence of the criterion, not only AVPC cases), with the transfer's feature build and incident-event gate.",
    " Patients meeting a criterion without a date are excluded from that endpoint, not counted as event-free. C2, C5 and C6 had too few events to estimate.",
    " ",figure_adjustment_terms_note()),
  paste0("Text beside each estimate gives the mean AUC(t) (95% CI) and events/patients. 95% CIs from ",manifest$n_bootstrap,
    " patient bootstrap draws stratified by event status; fewer than ",manifest$min_events," events are not estimated."),
  figure_mean_auc_note(),
  "AVPC, aggressive-variant prostate cancer; ADT, androgen-deprivation therapy; CEA, carcinoembryonic antigen; LDH, lactate dehydrogenase; LLM, large language model; NE, neuroendocrine; PSA, prostate-specific antigen.")

# ---- Main Figure 6 v2: subsequent IHC testing and lineage findings ---------------
# The notebook 05_IHC_v2 compiled figure, restyled for the manuscript: a continuous-score ORs for four outcomes
# (table: OR, LRT P, then top/bottom-quintile n/N (%)); b-c out-of-fold LR ROC curves for IHC testing and NE-positive IHC.
FIGURE6_V2_OUTCOMES <- c(ihc_tested="Lineage-panel IHC testing",ne_ihc_positive="Documented NE-positive IHC",
  pr_loss="Prostate-lineage loss",ar_loss="AR loss")
FIGURE6_V2_SHORT <- c(ihc_tested="IHC testing",ne_ihc_positive="NE-positive IHC",
  pr_loss="Prostate-lineage loss",ar_loss="AR loss")
FIGURE6_V2_ROC_OUTCOMES <- c("ihc_tested","ne_ihc_positive")
FIGURE6_V2_LANDMARKS <- c(`0`="Day 0",`180`="Day 180")
FIGURE6_V2_COLORS <- c(`Day 0`="#B58900",`Day 180`="#0072B2")   # as Figure 6 and S6
FIGURE6_V2_SHAPES <- c(`Day 0`=16,`Day 180`=17)

figure6_v2_tables <- function(tables) {
  d <- tables$figure6_compiled_data; roc <- tables$roc_points
  keys <- c("outcome","landmark_days")
  need <- c(keys,"population","n","events","odds_ratio","or_low","or_high","p_lrt","high_n","high_N","high_pct",
    "low_n","low_N","low_pct","auc","auc_low","auc_high")
  if(!all(need %in% names(d))) stop("Missing Figure 6 v2 columns: ",paste(setdiff(need,names(d)),collapse=", "))
  if(!all(c("landmark_days","population","outcome","fpr","tpr") %in% names(roc))) stop("Missing ROC point columns")
  d <- d[d$population=="all_scored" & d$outcome %in% names(FIGURE6_V2_OUTCOMES) &
    d$landmark_days %in% as.numeric(names(FIGURE6_V2_LANDMARKS)),,drop=FALSE]
  if(anyDuplicated(d[keys]) || nrow(d)!=length(FIGURE6_V2_OUTCOMES)*length(FIGURE6_V2_LANDMARKS))
    stop("Figure 6 v2 needs all four outcomes at days 0 and 180; rerun notebook 05_IHC_v2")
  if(any(!is.finite(d$n) | d$events<0 | d$events>d$n)) stop("Inconsistent Figure 6 v2 counts")
  if(any(d$high_n>d$high_N | d$low_n>d$low_N | d$high_N>d$n | d$low_N>d$n,na.rm=TRUE)) stop("Invalid quintile counts")
  if(any(is.finite(d$auc) & !d$outcome %in% FIGURE6_V2_ROC_OUTCOMES))
    stop("Figure 6 v2 AUCs outside the ROC outcomes; rerun notebook 05_IHC_v2")
  for(v in list(c("odds_ratio","or_low","or_high"),c("auc","auc_low","auc_high"))) {
    x <- d[[v[1]]]; lo <- d[[v[2]]]; hi <- d[[v[3]]]
    if(any(is.finite(lo)!=is.finite(hi)) || any(lo>hi | x<lo | x>hi,na.rm=TRUE)) stop("Invalid interval: ",v[1])
  }
  if(any(c(d$auc,d$auc_low,d$auc_high)<0 | c(d$auc,d$auc_low,d$auc_high)>1,na.rm=TRUE)) stop("AUC outside [0,1]")
  # Only the plotted all-scored curves; OOF probability thresholds stay in the notebook output.
  roc <- roc[roc$population=="all_scored" & roc$outcome %in% FIGURE6_V2_ROC_OUTCOMES &
    roc$landmark_days %in% d$landmark_days,c("landmark_days","outcome","fpr","tpr"),drop=FALSE]
  if(any(roc$fpr<0 | roc$fpr>1 | roc$tpr<0 | roc$tpr>1)) stop("Invalid ROC points")
  for(i in which(is.finite(d$auc))) if(!any(roc$outcome==d$outcome[i] & roc$landmark_days==d$landmark_days[i]))
    stop("Missing ROC curve for ",d$outcome[i]," at day ",d$landmark_days[i])
  d <- d[order(match(d$outcome,names(FIGURE6_V2_OUTCOMES)),d$landmark_days),,drop=FALSE]
  rownames(d) <- rownames(roc) <- NULL
  list(figure6_compiled_data=d,roc_points=roc)
}

figure6_v2_ci <- function(x,lo,hi,digits=2) ifelse(!is.finite(x),"Not estimable",ifelse(is.finite(lo),
  sprintf(paste0("%.",digits,"f (%.",digits,"f–%.",digits,"f)"),x,lo,hi),sprintf(paste0("%.",digits,"f; CI unavailable"),x)))
figure6_v2_p <- function(p) ifelse(!is.finite(p),"—",ifelse(p<.001,"<0.001",sprintf("%.3f",p)))
figure6_v2_count <- function(k,n) ifelse(is.finite(n) & n>0,sprintf("%s/%s (%.1f%%)",format(k,big.mark=",",trim=TRUE),
  format(n,big.mark=",",trim=TRUE),100*k/n),"Unavailable")

# Rows top to bottom: IHC testing, NE-positive IHC, prostate-lineage loss, AR loss; day 0/180 per outcome.
figure6_v2_rows <- function(d) {
  d$landmark <- factor(unname(FIGURE6_V2_LANDMARKS[as.character(d$landmark_days)]),levels=FIGURE6_V2_LANDMARKS)
  d$y <- -(seq_len(nrow(d))-1) - .45*(match(d$outcome,names(FIGURE6_V2_OUTCOMES))-1)
  d
}

# A forest (log scale) beside its text table; both share rows and heights. `columns` maps headers
# to label vectors; `counts` gives the events/patients shown under each row label.
figure6_v2_forest <- function(d, estimate, lo, hi, counts, columns, xlab, tag, positions) {
  d <- figure6_v2_rows(d)
  d$value <- d[[estimate]]; d$lo <- d[[lo]]; d$hi <- d[[hi]]
  d$row_label <- paste0(FIGURE6_V2_SHORT[d$outcome]," · ",tolower(as.character(d$landmark)),"\n",counts)
  ylim <- c(min(d$y)-.6,1.05)
  ok <- is.finite(d$value) & is.finite(d$lo) & d$lo>0
  bounds <- c(d$lo[ok],d$hi[ok])
  xlim <- c(if(length(bounds)) min(.8,min(bounds)*.9) else .5,if(length(bounds)) max(2,max(bounds)*1.1) else 2)
  breaks <- c(.1,.25,.5,.75,1,1.5,2,3,5,10); breaks <- breaks[breaks>=xlim[1] & breaks<=xlim[2]]
  theme <- ggplot2::theme_classic() + figure_font_theme() +
    ggplot2::theme(legend.position="none",axis.ticks.y=ggplot2::element_blank(),axis.line.y=ggplot2::element_blank(),
      plot.margin=ggplot2::margin(8,4,8,8),plot.tag.position="topleft",
      plot.tag=ggplot2::element_text(face="bold",hjust=0,vjust=1))
  forest <- ggplot2::ggplot(d,ggplot2::aes(value,y,color=landmark,shape=landmark)) +
    ggplot2::geom_vline(xintercept=1,linetype="dashed",color="grey65") +
    ggplot2::geom_errorbar(data=d[ok,,drop=FALSE],ggplot2::aes(xmin=lo,xmax=hi),orientation="y",width=.18,linewidth=.6) +
    ggplot2::geom_point(data=d[ok,,drop=FALSE],size=2.5) +
    ggplot2::scale_color_manual(values=FIGURE6_V2_COLORS,drop=FALSE) +
    ggplot2::scale_shape_manual(values=FIGURE6_V2_SHAPES,drop=FALSE) +
    ggplot2::scale_x_log10(limits=xlim,breaks=breaks,labels=function(x) format(x,drop0trailing=TRUE)) +
    ggplot2::scale_y_continuous(limits=ylim,breaks=d$y,labels=d$row_label,expand=ggplot2::expansion(0)) +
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

# a: OR forest; table columns OR (95% CI), P (LRT), then descriptive top/bottom-quintile n/N (%) rightmost.
figure6_v2_association_panel <- function(d, tail_percent=20) figure6_v2_forest(d,"odds_ratio","or_low","or_high",
  counts=sprintf("%s/%s all scored patients",format(d$events,big.mark=",",trim=TRUE),format(d$n,big.mark=",",trim=TRUE)),
  columns=stats::setNames(list(figure6_v2_ci(d$odds_ratio,d$or_low,d$or_high),figure6_v2_p(d$p_lrt),
    figure6_v2_count(d$high_n,d$high_N),figure6_v2_count(d$low_n,d$low_N)),
    c("OR (95% CI)","P (LRT)",sprintf("Top %g%% of scores",tail_percent),sprintf("Bottom %g%%",tail_percent))),
  xlab="Odds ratio per score SD",tag="a",positions=c(0,.25,.40,.70))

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

# Forest wider than the original A-F layout (4.6); the table still fits four columns.
FIGURE6_V2_ROW_WIDTHS <- c(5.2,4.8)
figure6_v2_scene <- function(tables, manifest=NULL) {
  tail <- if(is.null(manifest$tail_fraction)) 20 else 100*manifest$tail_fraction
  p <- figure6_v2_panels(tables,tail)
  roc <- gridExtra::arrangeGrob(figure_plot_grob(p$roc_ihc),figure_plot_grob(p$roc_ne),ncol=2)
  gridExtra::arrangeGrob(figure6_v2_row(p$association,FIGURE6_V2_ROW_WIDTHS),roc,
    ncol=1,heights=grid::unit(c(1,1.05),"null"),
    bottom=grid::textGrob(paste("●  Day 0       ▲  Day 180     |     Landmarks after ADT initiation; bars show 95% CIs.",
      "NE-positive IHC includes focal/weak staining; morphology-only diagnoses do not qualify.",sep="\n"),
      gp=figure_text_gpar("legend")))
}

# The notebook's caption, with the manuscript's lower-case panel letters.
figure6_v2_caption <- function(manifest) {
  x <- manifest$caption
  if(is.null(x) || !nzchar(x)) stop("Figure 6 v2 manifest has no caption; rerun notebook 05_IHC_v2")
  for(k in c("A","B","C")) x <- gsub(paste0("(",k,")"),paste0("(",tolower(k),")"),x,fixed=TRUE)
  x <- sub("^Figure 6\\.","Figure 6 (v2).",x)
  c(x,"The extraction is rule-based from pathology reports; testing opportunities and follow-up vary between patients.",
    figure_adjustment_terms_note())
}

# ---- S10: federated models with adjustment terms ---------------------------------
# Since 2026-12-16 the primary elastic-net Cox / XGBoost models everywhere are the refits WITHOUT adjustment terms
# at inference (adjustment_terms.PRIMARY, FEDERATED_PRIMARY_ADJUSTMENT in figure_workflow.R); S10 shows the regular
# models, which keep the adjustment terms, against them. Notebook manuscript/04 (last section) writes
# <transfer_no_dfci>/adjustment_terms/: the federated held-out test metrics of both versions (both training pools),
# their DFCI transfer and the paired difference (without minus with).
ADJUSTMENT_FAMILIES <- c(elastic_net_cox="Elastic-net Cox",xgboost_cox="XGBoost")
ADJUSTMENT_POOLS <- c(w_DFCI="Trained with\nDana-Farber",no_DFCI="Trained without\nDana-Farber")
# Primary first (left bar, first legend key); blue = primary, grey = comparator.
ADJUSTMENT_LEVELS <- c(without="Without adjustment terms (primary; Figures 4–5)",with="With adjustment terms")
ADJUSTMENT_COLORS <- stats::setNames(c("#0072B2","#A6A6A6"),unname(ADJUSTMENT_LEVELS))
ADJUSTMENT_ENDPOINTS <- METASTATIC_TRANSFER_ENDPOINTS   # platinum, NEPC (t1–t3), strict AVPC
ADJUSTMENT_LANDMARKS <- c(0,180)
ADJUSTMENT_WIDTHS <- c(4.35,5.65)   # a: y strips + 2 facet columns; b: 3 facet columns, equal facet widths

adjustment_terms_flag <- function(x) {
  x <- toupper(trimws(as.character(x)))
  if(!all(x %in% c("TRUE","FALSE"))) stop("Invalid S10 delivered flag")
  x=="TRUE"
}

adjustment_terms_check <- function(d, value, lo, hi, what) {
  v <- d[[value]]; l <- d[[lo]]; h <- d[[hi]]
  if(any(is.finite(l)!=is.finite(h)) || any(l>h,na.rm=TRUE) || any(c(v,l,h)<0 | c(v,l,h)>1,na.rm=TRUE))
    stop("Invalid S10 ",what," mean AUC(t) or confidence interval")
}

adjustment_terms_tables <- function(tables) {
  need <- function(d, cols, name) if(!all(cols %in% names(d)))
    stop("Missing columns in ",name,".csv: ",paste(setdiff(cols,names(d)),collapse=", "))
  h <- tables$federated_heldout_metrics
  need(h,c("pool","model_family","adjustment","landmark_days","config","delivered","n_test","n_events_test",
    "test_mean_auc_t","test_mean_auc_t_ci_lower","test_mean_auc_t_ci_upper"),"federated_heldout_metrics")
  h <- h[h$config=="both" & h$pool %in% names(ADJUSTMENT_POOLS) & h$model_family %in% names(ADJUSTMENT_FAMILIES) &
    h$adjustment %in% names(ADJUSTMENT_LEVELS) & h$landmark_days %in% ADJUSTMENT_LANDMARKS,,drop=FALSE]
  keys <- c("pool","model_family","adjustment","landmark_days")
  if(anyNA(h[keys]) || anyDuplicated(h[keys]) || nrow(h)!=16L)
    stop("Incomplete S10 federated export (",nrow(h)," of 16 pool x model x adjustment x landmark rows)")
  h$delivered <- adjustment_terms_flag(h$delivered)
  # The with-Dana-Farber elastic-net refit may still be a placeholder; every other cell is required.
  if(!all(h$delivered[h$adjustment=="with"]) || !all(h$delivered[h$pool=="no_DFCI"]))
    stop("S10 needs the models with adjustment terms of both pools and both no-Dana-Farber refits")
  if(any(!h$delivered & is.finite(h$test_mean_auc_t))) stop("S10 metrics for an undelivered model")
  ok <- h$delivered & is.finite(h$n_test)
  if(any(ok & (h$n_events_test<0 | h$n_events_test>h$n_test))) stop("Invalid S10 federated test counts")
  adjustment_terms_check(h,"test_mean_auc_t","test_mean_auc_t_ci_lower","test_mean_auc_t_ci_upper","federated")
  # A refit is scored on its pool's regular held-out test patients.
  pair <- merge(h[h$adjustment=="with" & h$delivered,],h[h$adjustment=="without" & h$delivered,],
    by=c("pool","model_family","landmark_days"))
  if(any(pair$n_test.x!=pair$n_test.y | pair$n_events_test.x!=pair$n_events_test.y))
    stop("S10 refits were tested on different federated patients than the regular models")

  t <- tables$transfer_metrics
  need(t,c("model_family","adjustment","endpoint","landmark_days","config","n_patients","n_events",
    "mean_auc","mean_auc_lo","mean_auc_hi"),"transfer_metrics")
  t <- t[t$config=="both" & t$model_family %in% names(ADJUSTMENT_FAMILIES) & t$adjustment %in% names(ADJUSTMENT_LEVELS) &
    t$endpoint %in% names(ADJUSTMENT_ENDPOINTS) & t$landmark_days %in% ADJUSTMENT_LANDMARKS,,drop=FALSE]
  keys <- c("model_family","adjustment","endpoint","landmark_days")
  if(anyNA(t[keys]) || anyDuplicated(t[keys]) || nrow(t)!=24L)
    stop("Incomplete S10 transfer export (",nrow(t)," of 24 model x adjustment x endpoint x landmark rows)")
  if(any(!is.finite(t$n_patients) | !is.finite(t$n_events) | t$n_events<0 | t$n_events>t$n_patients))
    stop("Invalid S10 transfer patient or event counts")
  adjustment_terms_check(t,"mean_auc","mean_auc_lo","mean_auc_hi","transfer")
  pair <- merge(t[t$adjustment=="with",],t[t$adjustment=="without",],by=c("model_family","endpoint","landmark_days"))
  if(nrow(pair)!=12L || any(pair$n_patients.x!=pair$n_patients.y | pair$n_events.x!=pair$n_events.y))
    stop("S10 transfer rows with and without adjustment terms cover different patients")

  d <- tables$transfer_paired_delta
  need(d,c("model_family","endpoint","landmark_days","n_patients","n_events","mean_auc_with","mean_auc_without",
    "delta_auc","delta_auc_lo","delta_auc_hi"),"transfer_paired_delta")
  d <- d[d$model_family %in% names(ADJUSTMENT_FAMILIES) & d$endpoint %in% names(ADJUSTMENT_ENDPOINTS) &
    d$landmark_days %in% ADJUSTMENT_LANDMARKS,,drop=FALSE]
  keys <- c("model_family","endpoint","landmark_days")
  if(anyNA(d[keys]) || anyDuplicated(d[keys]) || nrow(d)!=12L) stop("Incomplete S10 paired-difference export")
  m <- merge(d,pair,by=keys)
  same <- function(a,b) (is.na(a) & is.na(b)) | (is.finite(a) & is.finite(b) & abs(a-b)<1e-9)
  if(nrow(m)!=12L || !all(m$n_patients==m$n_patients.x & m$n_events==m$n_events.x) ||
     !all(same(m$mean_auc_with,m$mean_auc.x) & same(m$mean_auc_without,m$mean_auc.y)))
    stop("S10 paired difference does not match the transfer metrics")
  if(any(is.finite(d$delta_auc_lo)!=is.finite(d$delta_auc_hi)) || any(d$delta_auc_lo>d$delta_auc_hi,na.rm=TRUE))
    stop("Invalid S10 paired-difference confidence interval")

  family <- function(x) match(x$model_family,names(ADJUSTMENT_FAMILIES))
  adjustment <- function(x) match(x$adjustment,names(ADJUSTMENT_LEVELS))
  endpoint <- function(x) match(x$endpoint,names(ADJUSTMENT_ENDPOINTS))
  h <- h[order(family(h),match(h$pool,names(ADJUSTMENT_POOLS)),h$landmark_days,adjustment(h)),,drop=FALSE]
  t <- t[order(family(t),endpoint(t),t$landmark_days,adjustment(t)),,drop=FALSE]
  d <- d[order(family(d),endpoint(d),d$landmark_days),,drop=FALSE]
  rownames(h) <- rownames(t) <- rownames(d) <- NULL
  list(federated_heldout=h,transfer=t,paired_delta=d)
}

# "w_DFCI/elastic_net_cox" -> "the elastic-net Cox refit trained with Dana-Farber".
adjustment_terms_not_delivered <- function(keys) vapply(strsplit(keys,"/",fixed=TRUE),function(k)
  paste0("the ",if(k[[2]]=="elastic_net_cox") "elastic-net Cox" else "XGBoost"," refit trained ",
    if(k[[1]]=="w_DFCI") "with" else "without"," Dana-Farber"),character(1))

adjustment_terms_theme <- function() ggplot2::theme_classic() + figure_font_theme() +
  ggplot2::theme(legend.position="none",strip.background=ggplot2::element_blank(),
    strip.text=ggplot2::element_text(face="bold"),strip.placement="outside",
    panel.spacing=grid::unit(.8,"lines"),plot.title.position="plot",
    plot.tag.position="topleft",plot.tag=ggplot2::element_text(face="bold",hjust=0,vjust=1))

# Bars by landmark, without (primary) vs with adjustment terms dodged; one facet row per model family.
# columns maps the facet-column key (pool or endpoint) to its label. Labels above each CI give the mean AUC(t);
# a missing estimate reads "Not yet available" (placeholder: refit not delivered yet) or "n/e" (not estimable).
adjustment_terms_panel <- function(d, columns, tag, title, family_strips=TRUE) {
  d$landmark <- factor(paste("Day",d$landmark_days),levels=paste("Day",ADJUSTMENT_LANDMARKS))
  d$family_label <- factor(ADJUSTMENT_FAMILIES[d$model_family],levels=ADJUSTMENT_FAMILIES)
  d$adjustment_label <- factor(ADJUSTMENT_LEVELS[d$adjustment],levels=ADJUSTMENT_LEVELS)
  d$column_label <- factor(columns[d$column],levels=columns)
  d$missing_label <- ifelse(is.finite(d$value),"",ifelse(d$delivered,"n/e","Not yet\navailable"))
  dodge <- ggplot2::position_dodge(width=.8)
  p <- ggplot2::ggplot(d,ggplot2::aes(landmark,value,fill=adjustment_label,group=adjustment_label)) +
    ggplot2::geom_col(position=dodge,width=.75,na.rm=TRUE) +
    ggplot2::geom_hline(yintercept=.5,color="grey40",linetype="dotted",linewidth=.5) +
    ggplot2::geom_text(ggplot2::aes(y=.3,label=missing_label),position=dodge,size=2.3,color="grey40",
      lineheight=.9,show.legend=FALSE) +
    ggplot2::scale_fill_manual(values=ADJUSTMENT_COLORS,name=NULL,drop=FALSE) +
    ggplot2::facet_grid(family_label~column_label,switch=if(family_strips) "y" else NULL) +
    ggplot2::labs(x="Landmark after ADT initiation",y="Mean AUC(t)",title=title,tag=tag) +
    adjustment_terms_theme() +
    figure_mean_auc_layer(position=dodge,width=.25,values=TRUE)
  if(!family_strips) p <- p + ggplot2::theme(strip.text.y=ggplot2::element_blank())
  auc_break_axis(p,upper=1.08)
}

adjustment_terms_panels <- function(tables) {
  h <- tables$federated_heldout
  h <- transform(h,column=pool,value=test_mean_auc_t,lo=test_mean_auc_t_ci_lower,hi=test_mean_auc_t_ci_upper)
  t <- transform(tables$transfer,column=endpoint,value=mean_auc,lo=mean_auc_lo,hi=mean_auc_hi,delivered=TRUE)
  list(federated=adjustment_terms_panel(h,ADJUSTMENT_POOLS,"a","Federated cross-site held-out test · platinum"),
    transfer=adjustment_terms_panel(t,ADJUSTMENT_ENDPOINTS,"b",
      "Dana-Farber (DFCI-PROFILE) transfer · models trained without Dana-Farber",family_strips=FALSE))
}

# The fill legend, taken from panel a, sits once above both panels.
adjustment_terms_legend <- function(p) {
  g <- figure_plot_grob(p + ggplot2::theme(legend.position="top",legend.justification="left") +
    ggplot2::guides(fill=ggplot2::guide_legend(nrow=1)))
  boxes <- g$grobs[grepl("^guide-box",g$layout$name)]
  boxes[[which.max(vapply(boxes,function(b) length(b$grobs),integer(1)))]]
}

adjustment_terms_scene <- function(tables) {
  p <- adjustment_terms_panels(tables)
  grobs <- lapply(p,figure_plot_grob)
  heights <- do.call(grid::unit.pmax,lapply(grobs,function(g) g$heights))
  for(i in seq_along(grobs)) grobs[[i]]$heights <- heights
  row <- gridExtra::arrangeGrob(grobs=grobs,nrow=1,widths=grid::unit(ADJUSTMENT_WIDTHS,"null"))
  gridExtra::arrangeGrob(adjustment_terms_legend(p$federated),row,ncol=1,heights=grid::unit(c(.35,1),c("in","null")))
}

adjustment_terms_caption <- function(manifest) c(
  "Supplementary Figure S10. Federated elastic-net Cox and XGBoost models with adjustment terms at inference.",
  paste0("The primary elastic-net Cox and XGBoost models (Figures 4–6 and Supplementary Figures S6–S9) use no adjustment terms at inference:",
    " the adjustment terms (the number of observations of each laboratory value and the missing-value indicators)",
    " are fitted during federated training and then dropped, so predictions use the laboratory features and age alone.",
    " Here they are compared with the same models trained and applied with the adjustment terms kept at inference.",
    " Blue bars repeat the primary models (Figures 4 and 5); grey bars show the models with adjustment terms. Values above the bars give each mean AUC(t)."),
  paste0("(a) Held-out test mean AUC(t) for platinum (the training endpoint) in the federated cross-site evaluation, from the federated runs' metric files,",
    " for models trained on all four sites (Dana-Farber, Fred Hutch, Johns Hopkins and MSK; held-out patients from all four) and models trained without Dana-Farber",
    " (held-out patients from Fred Hutch, Johns Hopkins and MSK). Both versions are tested on the same held-out patients.",
    if(length(manifest$not_delivered)) paste0(" Not yet available (empty placeholder until delivered): ",
      paste(adjustment_terms_not_delivered(unlist(manifest$not_delivered)),collapse="; "),".") else "",
    " 95% CIs from ",manifest$federated_n_bootstrap," patient bootstrap draws stratified by site."),
  paste0("(b) Both versions of the models trained without Dana-Farber, frozen and applied to the Dana-Farber (DFCI-PROFILE) cohort at ADT days 0 and 180 for platinum,",
    " NEPC (pathology tiers 1–3) and strict AVPC, as in Figure 5a: the same risk sets, federated week grid and ",manifest$n_bootstrap,
    " patient bootstrap draws stratified by event status; nothing is refit. The paired difference in mean AUC(t) (without minus with adjustment terms,",
    " on the same bootstrap resamples) is in the source table. n/e, not estimable."),
  figure_mean_auc_note(),
  "ADT, androgen-deprivation therapy; AVPC, aggressive-variant prostate cancer; NEPC, neuroendocrine prostate cancer.")

# ---- Shared runner -------------------------------------------------------------------
# section: main or supplement; input(config) overrides the reviewer_v3_data/<notebook> location (for the testing
# sections, <notebook> is the section's output folder inside notebook_file);
# scene(tables, manifest) may use the manifest (e.g. Figure 6 v2's quintile fraction).
REVIEWER_SUPPLEMENTS <- list(
  metastatic_transfer=list(notebook="04_metastatic_transfer",notebook_file="reviewer_v3_testing.ipynb",figure="S7_metastatic_transfer",
    files="metastatic_mean_auc.csv",tables=metastatic_transfer_tables,scene=metastatic_transfer_scene,
    panels=function(t) metastatic_transfer_panels(t),caption=metastatic_transfer_caption,height=8.2),
  avpc_criteria=list(notebook="07_avpc_criteria",notebook_file="reviewer_v3_testing.ipynb",figure="S8_avpc_criteria",
    files=c("avpc_criterion_counts.csv","avpc_criterion_patterns.csv","transfer_by_avpc_criterion.csv"),
    tables=avpc_criteria_tables,scene=avpc_criteria_scene,
    panels=function(t) {p <- avpc_criteria_panels(t); list(p$counts,p$bars,p$matrix,p$transfer$plot)},
    caption=avpc_criteria_caption,height=8.4/2.15*(1+AVPC_CRITERIA_BOTTOM_SHARE)),
  adjustment_terms=list(notebook="04_federated_transfer",notebook_dir="manuscript",
    figure="S10_models_with_adjustment_terms",
    # Before 2026-12-16 S10 showed the refits without adjustment terms; that export is archived after a render.
    retired="S10_models_without_adjustment_terms",
    files=c("federated_heldout_metrics.csv","transfer_metrics.csv","transfer_paired_delta.csv"),
    input=function(config) {
      root <- config$adjustment_terms_root
      if(is.null(root)) root <- file.path(config$federated_transfer_no_dfci_path,"adjustment_terms")
      root
    },
    tables=adjustment_terms_tables,scene=adjustment_terms_scene,
    panels=function(t) unname(adjustment_terms_panels(t)),caption=adjustment_terms_caption,height=6.4),
  ihc_validation_v2=list(notebook="05_IHC_v2",notebook_dir="manuscript",figure="06_ihc_validation_v2",
    section="main",files=c("figure6_compiled_data.csv","roc_points.csv"),
    input=function(config) {
      root <- config$figure6_testing_root
      if(is.null(root)) root <- file.path(config$data_root,"text_interpretation","post_landmark","figure_6_testing")
      root
    },
    tables=figure6_v2_tables,scene=figure6_v2_scene,
    panels=function(t) {p <- figure6_v2_panels(t); list(p$association$plot,p$association$labels,p$roc_ihc,p$roc_ne)},
    # OOF probability thresholds are per-patient values; they never enter the snapshot or manuscript_data.
    private_columns="threshold",caption=figure6_v2_caption,height=9.6))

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
       !identical(manifest$figure,spec$figure) || !setequal(manifest$landmarks,METASTATIC_TRANSFER_LANDMARKS) ||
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
      ggplot2::ggsave(temporary,prepared$plot,width=FIGURE_MANUSCRIPT_WIDTH,height=spec$height,dpi=dpi,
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
