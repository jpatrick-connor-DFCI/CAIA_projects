# Notebook-fed figures rendered from aggregate tables only (no fits):
#   S7  manuscript/04_federated_transfer: transfer mean AUC(t) within metastatic cohorts
#     (federated_models/metastatic_transfer.py; <transfer no-DFCI>/metastatic_transfer/).
#   S9  manuscript/04_federated_transfer: incremental discrimination of the transferred XGBoost score over local
#     Gleason and TP53/RB1/PTEN baselines (federated_models/clinical_baselines.py; <transfer no-DFCI>/clinical_baselines/).
#     Written as S9_clinical_increment_alternate.pdf; the four-panel S9_clinical_baselines.pdf and the Figure 5
#     alternate / S9 companion pair were removed 2026-12-17.
#   S10 manuscript/04_federated_transfer: TreeSHAP drivers of the transferred XGBoost score at day 180
#     (federated_models/score_drivers.py; <transfer no-DFCI>/score_drivers/), S10_score_drivers.pdf.
#   Main Figure 6  manuscript/05_NE_specificity: IHC testing / lineage findings (formerly "Figure 6 v2").
#   Alternate Figure 6 (tested patients)  manuscript/05_NE_specificity, last analysis section: NE-positive IHC,
#     prostate-lineage loss and AR loss among patients with documented staining (figure_6_testing/tested_subset/).
# Each notebook writes its tables and figure_manifest.json (md5 per file): S7, S9 and S10 next to the transfer
# outputs, Figure 6 to <COMPASS_DATA_ROOT>/text_interpretation/post_landmark/figure_6_testing/. Changed or
# incomplete exports are refused. Every figure here is fed by a manuscript notebook; none reads the testing
# notebooks' outputs, and a spec without its own input() is an error.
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
    " model x endpoint x cohort x landmark cells); rerun the S7 cell of manuscript/04_federated_transfer.ipynb")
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

# ---- S9: transferred XGBoost score against local clinical baselines ------------
# Two analysis sets from notebook 04 (clinical_baselines.py): Age + Gleason on the ADT clock and Age + TSG count
# on the sequencing clock. Per set: mean AUC(t) of the transferred score, the endpoint-trained baseline and the
# baseline plus the score (a, b), then the paired combined − baseline gain for both sets (c).
CLINICAL_BASELINE_SETS <- list(
  gleason=list(clock="adt",baseline="Age + Gleason",colors=c("#1baf7a","#0E6B4B")),
  somatic=list(clock="sequencing",baseline="Age + TSG count",colors=c("#8e44ad","#55286B")))
CLINICAL_BASELINE_MODELS <- c("compass","baseline","combined")
CLINICAL_BASELINE_SCORE <- "COMPASS XGBoost"
CLINICAL_BASELINE_SCORE_COLOR <- "#B58900"   # XGBoost in Figure 5
CLINICAL_BASELINE_ENDPOINTS <- c(platinum="Platinum",nepc_t1_t2_t3="NEPC (t1–t3)",avpc="AVPC")
CLINICAL_BASELINE_LANDMARKS <- c(0,180)
# Paired differences in mean AUC(t); positive favours the first-named model.
CLINICAL_BASELINE_CONTRASTS <- c(compass_vs_baseline="COMPASS − baseline",
  combined_vs_baseline="Combined − baseline",combined_vs_compass="Combined − COMPASS")

clinical_baseline_labels <- function(set) {
  baseline <- CLINICAL_BASELINE_SETS[[set]]$baseline
  stats::setNames(c(CLINICAL_BASELINE_SCORE,baseline,paste(baseline,"+ COMPASS")),CLINICAL_BASELINE_MODELS)
}

clinical_baseline_tables <- function(tables) {
  d <- tables$clinical_baselines
  keys <- c("analysis_set","endpoint","landmark_days","model")
  estimates <- c("mean_auc","lower","upper","delta","delta_lower","delta_upper","p_boot",
    "gain_over_baseline","gain_lower","gain_upper","gain_p_boot")
  needed <- c(keys,"clock","label","n","events",estimates)
  if(!all(needed %in% names(d))) stop("Missing columns in clinical_baselines.csv: ",
    paste(setdiff(needed,names(d)),collapse=", "))
  d <- d[d$analysis_set %in% names(CLINICAL_BASELINE_SETS) & d$endpoint %in% names(CLINICAL_BASELINE_ENDPOINTS) &
    d$landmark_days %in% CLINICAL_BASELINE_LANDMARKS & d$model %in% CLINICAL_BASELINE_MODELS,
    intersect(c(needed,"harrell_c","note"),names(d)),drop=FALSE]
  for(v in estimates) d[[v]] <- suppressWarnings(as.numeric(d[[v]]))
  expected <- length(CLINICAL_BASELINE_SETS)*length(CLINICAL_BASELINE_ENDPOINTS)*
    length(CLINICAL_BASELINE_LANDMARKS)*length(CLINICAL_BASELINE_MODELS)
  if(anyNA(d[keys]) || anyDuplicated(d[keys]) || nrow(d)!=expected) stop("Incomplete S9 export (",nrow(d)," of ",expected,
    " analysis set x endpoint x landmark x model rows); rerun the S9 cell of manuscript/04_federated_transfer.ipynb")
  d <- d[order(match(d$analysis_set,names(CLINICAL_BASELINE_SETS)),match(d$endpoint,names(CLINICAL_BASELINE_ENDPOINTS)),
    d$landmark_days,match(d$model,CLINICAL_BASELINE_MODELS)),,drop=FALSE]
  rownames(d) <- NULL
  sets <- vapply(CLINICAL_BASELINE_SETS[d$analysis_set],function(x) x$clock,character(1))
  labels <- unlist(lapply(seq_len(nrow(d)),function(i) clinical_baseline_labels(d$analysis_set[i])[[d$model[i]]]))
  if(!identical(unname(sets),d$clock) || !identical(labels,d$label)) stop("Unexpected S9 clocks or model labels")
  if(any(!is.finite(d$n) | d$n<0 | !is.finite(d$events) | d$events<0 | d$events>d$n)) stop("Invalid S9 patient or event counts")
  # The three models of a cell are scored in the same patients.
  cell <- interaction(d$analysis_set,d$endpoint,d$landmark_days,drop=TRUE)
  if(any(tapply(d$n,cell,function(x) length(unique(x)))!=1L) || any(tapply(d$events,cell,function(x) length(unique(x)))!=1L))
    stop("S9 models of one analysis cell differ in patients or events")
  for(v in list(c("mean_auc","lower","upper"),c("delta","delta_lower","delta_upper"),c("gain_over_baseline","gain_lower","gain_upper")))
    if(any(is.finite(d[[v[2]]])!=is.finite(d[[v[3]]])) || any(d[[v[2]]]>d[[v[3]]],na.rm=TRUE) ||
       any(is.finite(d[[v[2]]]) & !is.finite(d[[v[1]]]))) stop("Invalid S9 interval: ",v[1])
  if(any(c(d$mean_auc,d$lower,d$upper)<0 | c(d$mean_auc,d$lower,d$upper)>1,na.rm=TRUE)) stop("S9 mean AUC(t) outside [0,1]")
  if(any(c(d$p_boot,d$gain_p_boot)<0 | c(d$p_boot,d$gain_p_boot)>1,na.rm=TRUE)) stop("Invalid S9 bootstrap p-value")
  # Differences must be the ones the rows imply: COMPASS minus the row, and combined minus its baseline.
  auc <- function(model) d$mean_auc[d$model==model][match(cell,cell[d$model==model])]
  if(any(is.finite(d$delta) & d$model=="compass") || any(is.finite(d$gain_over_baseline) & d$model!="combined") ||
     any(is.finite(d$mean_auc)!=is.finite(d$delta) & d$model!="compass" & is.finite(auc("compass"))) ||
     any(abs(d$delta-(auc("compass")-d$mean_auc))>1e-6,na.rm=TRUE) ||
     any(is.finite(d$gain_over_baseline)!=(d$model=="combined" & is.finite(d$mean_auc) & is.finite(auc("baseline")))) ||
     any(abs(d$gain_over_baseline-(d$mean_auc-auc("baseline")))>1e-6,na.rm=TRUE))
    stop("S9 differences do not match the mean AUC(t) rows; rerun the S9 cell of manuscript/04_federated_transfer.ipynb")
  # One row per plotted contrast. Combined - COMPASS is the combined row's delta with its sign reversed.
  pick <- function(model,contrast,value,lo,hi,p,sign=1) {
    z <- d[d$model==model,,drop=FALSE]
    bounds <- cbind(sign*z[[lo]],sign*z[[hi]])
    data.frame(z[c("analysis_set","clock","endpoint","landmark_days","n","events")],contrast=contrast,
      difference=sign*z[[value]],lower=pmin(bounds[,1],bounds[,2]),upper=pmax(bounds[,1],bounds[,2]),p_boot=z[[p]])
  }
  contrasts <- rbind(pick("baseline","compass_vs_baseline","delta","delta_lower","delta_upper","p_boot"),
    pick("combined","combined_vs_baseline","gain_over_baseline","gain_lower","gain_upper","gain_p_boot"),
    pick("combined","combined_vs_compass","delta","delta_lower","delta_upper","p_boot",sign=-1))
  contrasts <- contrasts[order(match(contrasts$analysis_set,names(CLINICAL_BASELINE_SETS)),
    match(contrasts$endpoint,names(CLINICAL_BASELINE_ENDPOINTS)),contrasts$landmark_days,
    match(contrasts$contrast,names(CLINICAL_BASELINE_CONTRASTS))),,drop=FALSE]
  rownames(contrasts) <- NULL
  list(clinical_baselines=d,clinical_baseline_contrasts=contrasts)
}

clinical_baseline_theme <- function() ggplot2::theme_classic() + figure_font_theme() +
  ggplot2::theme(strip.placement="outside",strip.background=ggplot2::element_blank(),legend.position="top",
    legend.justification="left",legend.key=ggplot2::element_blank(),legend.background=ggplot2::element_blank(),
    legend.margin=ggplot2::margin(0,0,0,0),legend.box.spacing=grid::unit(2,"pt"),panel.spacing=grid::unit(.8,"lines"),
    legend.text=ggplot2::element_text(margin=ggplot2::margin(l=3,r=10)),
    plot.tag.position="topleft",plot.tag=ggplot2::element_text(face="bold",hjust=0,vjust=1))

# a / b: Figure 5a-style bars, landmarks on x (labelled with the cell's events/patients), one facet per endpoint,
# dodged by model. Unavailable estimates are labelled n/e. No title; only the top panel carries the
# endpoint strips, which head the aligned columns of the whole stack.
clinical_baseline_auc_panel <- function(d, set, tag, strips=TRUE) {
  spec <- CLINICAL_BASELINE_SETS[[set]]; labels <- clinical_baseline_labels(set)
  z <- d[d$analysis_set==set,,drop=FALSE]
  z$model_label <- factor(unname(labels[z$model]),levels=unname(labels))
  z$endpoint_label <- factor(CLINICAL_BASELINE_ENDPOINTS[z$endpoint],levels=CLINICAL_BASELINE_ENDPOINTS)
  count <- function(x) format(x,big.mark=",",trim=TRUE)
  z$landmark <- sprintf("Day %s\n%s/%s",z$landmark_days,count(z$events),count(z$n))
  z$landmark <- factor(z$landmark,levels=unique(z$landmark[order(z$landmark_days)]))
  z$value <- z$mean_auc; z$lo <- z$lower; z$hi <- z$upper
  dodge <- ggplot2::position_dodge(width=.84)
  p <- ggplot2::ggplot(z,ggplot2::aes(landmark,value,fill=model_label,group=model_label)) +
    ggplot2::geom_col(position=dodge,width=.8,na.rm=TRUE) +
    ggplot2::geom_hline(yintercept=.5,color="grey40",linetype="dotted",linewidth=.5) +
    ggplot2::geom_text(ggplot2::aes(y=.35,label=ifelse(is.finite(value),"","n/e")),position=dodge,
      size=2.3,color="grey40",show.legend=FALSE) +
    ggplot2::scale_fill_manual(values=stats::setNames(c(CLINICAL_BASELINE_SCORE_COLOR,spec$colors),unname(labels)),
      name=NULL,drop=FALSE) +
    ggplot2::facet_grid(.~endpoint_label,scales="free_x") +
    ggplot2::labs(x=NULL,y="Mean AUC(t)",tag=tag) +
    clinical_baseline_theme() + ggplot2::theme(plot.margin=ggplot2::margin(6,8,0,8),
      strip.text=if(strips) ggplot2::element_text(face="bold") else ggplot2::element_blank()) +
    figure_mean_auc_layer(position=dodge,width=.25)
  auc_break_axis(p,upper=1.04)
}

# c: combined − baseline for both sets. Use the paired bootstrap gain, never a subtraction of marginal confidence bounds.
clinical_gain_panel <- function(contrasts,tag) {
  d <- contrasts[contrasts$contrast=="combined_vs_baseline",,drop=FALSE]
  d$endpoint_label <- factor(CLINICAL_BASELINE_ENDPOINTS[d$endpoint],levels=CLINICAL_BASELINE_ENDPOINTS)
  d$row <- factor(paste(ifelse(d$analysis_set=="gleason","Gleason","TSG count"),d$landmark_days,sep=" · day "),
    levels=rev(c("Gleason · day 0","Gleason · day 180","TSG count · day 0","TSG count · day 180")))
  bounds <- range(c(-.05,.05,d$lower,d$upper,d$difference),finite=TRUE)
  ggplot2::ggplot(d,ggplot2::aes(x=difference,y=row,colour=analysis_set)) +
    ggplot2::geom_vline(xintercept=0,linetype="dashed",colour="grey45") +
    ggplot2::geom_hline(yintercept=2.5,colour="grey88") +
    ggplot2::geom_errorbar(ggplot2::aes(xmin=lower,xmax=upper),orientation="y",width=.22,linewidth=.65,na.rm=TRUE) +
    ggplot2::geom_point(ggplot2::aes(shape=factor(landmark_days)),size=2.6,na.rm=TRUE) +
    ggplot2::geom_text(ggplot2::aes(x=0,label=ifelse(is.finite(difference),"","n/e")),hjust=-.5,size=3) +
    ggplot2::scale_colour_manual(values=c(gleason="#0E6B4B",somatic="#55286B")) +
    ggplot2::scale_shape_manual(values=c("0"=1,"180"=16)) +
    ggplot2::scale_x_continuous(limits=bounds,breaks=scales::breaks_pretty(4),
      labels=scales::label_number(accuracy=.01,style_negative="minus")) +
    ggplot2::facet_grid(.~endpoint_label) +
    ggplot2::labs(x="Change in mean AUC(t) after adding COMPASS (combined − baseline)",y=NULL,tag=tag) +
    clinical_baseline_theme() + ggplot2::theme(legend.position="none",strip.text=ggplot2::element_blank(),
      plot.margin=ggplot2::margin(8,8,6,8))
}

clinical_gain_panels <- function(tables,tags=letters[1:3]) {
  list(clinical_baseline_auc_panel(tables$clinical_baselines,"gleason",tags[1]),
    clinical_baseline_auc_panel(tables$clinical_baselines,"somatic",tags[2],strips=FALSE),
    clinical_gain_panel(tables$clinical_baseline_contrasts,tags[3]))
}

# One set of endpoint column titles on a; figure_stack_grobs gives every panel the same column widths.
CLINICAL_GAIN_HEIGHTS <- c(1.25,1.12,.95)
clinical_gain_scene <- function(tables) figure_stack_grobs(clinical_gain_panels(tables),CLINICAL_GAIN_HEIGHTS)

clinical_gain_caption <- function(manifest) c(
  "Supplementary Figure S9. Incremental discrimination of COMPASS at Dana-Farber.",
  paste("Mean time-dependent AUC for platinum initiation, NEPC tiers 1–3 and strict AVPC.",
    "(a) Age and Gleason score at days 0 and 180 after ADT initiation among patients with a prior Gleason score.",
    "(b) Age and number of altered TP53, RB1 and PTEN genes (TSG count) at days 0 and 180 after the sequencing report closest to ADT initiation.",
    "Each panel compares the baseline, COMPASS alone and their combination in the same patients within each endpoint and landmark.",
    "Counts show events/patients. COMPASS uses laboratory values available before each landmark."),
  paste0("(c) Paired change in mean AUC(t) after adding COMPASS to each baseline. Positive values favour the combined model. ",
    "The XGBoost score was trained on platinum at the other three institutions and applied unchanged. ",
    "Baseline and combined Cox models were fitted separately for each endpoint at Dana-Farber with ",manifest$n_folds,
    "-fold cross-validation. Error bars show 95% intervals from ",format(manifest$n_bootstrap,big.mark=","),
    " patient bootstrap draws stratified by event status and shared across models. ",
    if(isTRUE(manifest$min_events > 0)) paste0("Fewer than ",manifest$min_events," events are marked n/e.") else
      "There is no minimum event count. Unavailable estimates are marked n/e."),
  figure_adjustment_terms_note(),figure_mean_auc_note())

# ---- S10: what drives the transferred XGBoost score ---------------------------
# Notebook 04 (federated_models/score_drivers.py): TreeSHAP of the frozen no-DFCI XGBoost model at ADT day 180 on
# the Figure 5b transfer risk sets. (a) mean |SHAP| among flagged cases (top 20% of scores) per endpoint, the same
# inputs ranked once; (b) score gap by lab for caught cases, missed cases and flagged patients without an event,
# each against all event-free patients (rows add up to the gap in mean score).
SCORE_DRIVER_ENDPOINTS <- c(nepc_t1_t2_t3="NEPC (t1–t3)",avpc="AVPC",platinum="Platinum")
# Figure 5 endpoint colours (FEDERATED_TRANSFER_ENDPOINT_COLORS in figure_workflow.R).
SCORE_DRIVER_ENDPOINT_COLORS <- c(nepc_t1_t2_t3="#CC79A7",avpc="#009E73",platinum="#0072B2")
SCORE_DRIVER_GROUPS <- c(`Caught cases`="#B2182B",`Missed cases`="#2166AC",`Flagged without event`="#7F7F7F")
SCORE_DRIVER_TOTAL <- "Score gap (total)"

score_driver_tables <- function(tables) {
  m <- tables$score_driver_magnitude; g <- tables$score_driver_gap
  need <- list(magnitude=c("endpoint","n_cases","n_flagged_cases","rank","feature","label","mean_abs_shap","mean_shap"),
    gap=c("endpoint","group","n_group","n_event_free","row_type","lab","label","difference","ci_lo","ci_hi"))
  for(k in names(need)) {
    d <- if(k=="magnitude") m else g
    if(!all(need[[k]] %in% names(d))) stop("Missing columns in score_driver_",k,".csv: ",
      paste(setdiff(need[[k]],names(d)),collapse=", "))
  }
  m <- m[m$endpoint %in% names(SCORE_DRIVER_ENDPOINTS),,drop=FALSE]
  g <- g[g$endpoint %in% names(SCORE_DRIVER_ENDPOINTS) & g$group %in% c("All cases",names(SCORE_DRIVER_GROUPS)),,drop=FALSE]
  if(!nrow(m) || !nrow(g)) stop("Supplementary Figure S10 tables are empty")
  if(any(m$mean_abs_shap < abs(m$mean_shap)-1e-9,na.rm=TRUE)) stop("Mean |SHAP| below |mean SHAP| in score_driver_magnitude.csv")
  # Within each endpoint and group the lab rows add up to the total row.
  cell <- interaction(g$endpoint,g$group,drop=TRUE)
  parts <- tapply(ifelse(g$row_type=="total",0,g$difference),cell,sum)
  totals <- tapply(ifelse(g$row_type=="total",g$difference,0),cell,sum)
  if(any(tapply(g$row_type=="total",cell,sum)!=1L) || any(abs(parts-totals)>1e-4))
    stop("score_driver_gap.csv rows do not add up to the score gap")
  m <- m[order(match(m$endpoint,names(SCORE_DRIVER_ENDPOINTS)),m$rank),,drop=FALSE]
  g <- g[order(match(g$endpoint,names(SCORE_DRIVER_ENDPOINTS)),match(g$group,c("All cases",names(SCORE_DRIVER_GROUPS)))),,drop=FALSE]
  rownames(m) <- rownames(g) <- NULL
  list(score_driver_magnitude=m,score_driver_gap=g)
}

score_driver_signed <- function(x) sub("-","−",sprintf("%+.2f",x),fixed=TRUE)
# Two-line plotmath strip: bold endpoint over a plain detail line (both centred).
score_driver_strip <- function(endpoint, detail)
  sprintf('atop(bold("%s"),"%s")',SCORE_DRIVER_ENDPOINTS[endpoint],detail)
score_driver_theme <- function() clinical_baseline_theme() +
  ggplot2::theme(strip.text=ggplot2::element_text(size=FIGURE_FONT_SIZES[["body"]],lineheight=.9),
    axis.ticks.y=ggplot2::element_blank(),panel.spacing=grid::unit(1.1,"lines"))

score_driver_magnitude_panel <- function(m, tag="a") {
  features <- unique(m$feature[order(m$rank)])
  counts <- m[!duplicated(m$endpoint),c("endpoint","n_flagged_cases","n_cases")]
  strips <- stats::setNames(score_driver_strip(counts$endpoint,
    sprintf("%s flagged of %s cases",format(counts$n_flagged_cases,big.mark=",",trim=TRUE),format(counts$n_cases,big.mark=",",trim=TRUE))),
    counts$endpoint)
  m$strip <- factor(strips[m$endpoint],levels=strips[intersect(names(SCORE_DRIVER_ENDPOINTS),counts$endpoint)])
  m$row <- factor(m$feature,levels=rev(features))
  labels <- stats::setNames(m$label[!duplicated(m$feature)],m$feature[!duplicated(m$feature)])
  ggplot2::ggplot(m,ggplot2::aes(mean_abs_shap,row,fill=endpoint)) +
    ggplot2::geom_col(width=.7) +
    ggplot2::scale_fill_manual(values=SCORE_DRIVER_ENDPOINT_COLORS,guide="none") +
    ggplot2::scale_y_discrete(labels=labels) +
    ggplot2::scale_x_continuous(expand=ggplot2::expansion(mult=c(0,.05)),breaks=scales::breaks_pretty(4)) +
    ggplot2::facet_grid(.~strip,labeller=ggplot2::label_parsed) +
    ggplot2::labs(x="Mean |SHAP| in flagged cases (log hazard)",y=NULL,tag=tag) +
    score_driver_theme() + ggplot2::theme(plot.margin=ggplot2::margin(6,8,10,8))
}

score_driver_gap_panel <- function(g, tag="b") {
  labs <- unique(g$lab[g$row_type!="total"]); rows <- c(labs,unique(g$lab[g$row_type=="total"]))
  totals <- g[g$group=="All cases" & g$row_type=="total",,drop=FALSE]
  strips <- stats::setNames(score_driver_strip(totals$endpoint,sprintf("All cases %s (%s to %s)",
    score_driver_signed(totals$difference),score_driver_signed(totals$ci_lo),score_driver_signed(totals$ci_hi))),
    totals$endpoint)
  d <- g[g$group %in% names(SCORE_DRIVER_GROUPS),,drop=FALSE]
  d$strip <- factor(strips[d$endpoint],levels=strips[intersect(names(SCORE_DRIVER_ENDPOINTS),totals$endpoint)])
  d$group <- factor(d$group,levels=names(SCORE_DRIVER_GROUPS))
  d$y <- match(d$lab,rows) + c(-.24,0,.24)[as.integer(d$group)]
  labels <- g$label[match(rows,g$lab)]
  ggplot2::ggplot(d,ggplot2::aes(difference,y,colour=group)) +
    ggplot2::geom_vline(xintercept=0,colour="grey55",linewidth=.4) +
    ggplot2::geom_hline(yintercept=length(rows)-.5,colour="grey80",linewidth=.4) +
    ggplot2::geom_segment(ggplot2::aes(x=ci_lo,xend=ci_hi,yend=y),linewidth=.55,na.rm=TRUE) +
    ggplot2::geom_point(size=1.6,na.rm=TRUE) +
    ggplot2::scale_colour_manual(values=SCORE_DRIVER_GROUPS,name=NULL,drop=FALSE) +
    ggplot2::scale_y_reverse(breaks=seq_along(rows),labels=labels,expand=ggplot2::expansion(add=.6)) +
    ggplot2::scale_x_continuous(breaks=scales::breaks_pretty(4),labels=scales::label_number(accuracy=.1,style_negative="minus")) +
    ggplot2::facet_grid(.~strip,scales="free_x",labeller=ggplot2::label_parsed) +
    ggplot2::labs(x="Difference in mean contribution from event-free patients (log hazard, 95% CI)",y=NULL,tag=tag) +
    score_driver_theme() + ggplot2::theme(legend.position="bottom",legend.justification="center",
      plot.margin=ggplot2::margin(6,8,4,8))
}

score_driver_panels <- function(tables) list(score_driver_magnitude_panel(tables$score_driver_magnitude),
  score_driver_gap_panel(tables$score_driver_gap))
score_driver_heights <- function(tables) c(.27*length(unique(tables$score_driver_magnitude$feature))+1,
  .36*length(unique(tables$score_driver_gap$lab))+1.5)
score_driver_scene <- function(tables) figure_stack_grobs(score_driver_panels(tables),score_driver_heights(tables))

score_driver_caption <- function(manifest) {
  sets <- manifest$risk_sets
  sizes <- paste(vapply(names(SCORE_DRIVER_ENDPOINTS)[names(SCORE_DRIVER_ENDPOINTS) %in% names(sets)],function(ep)
    sprintf("%s %s events/%s patients",SCORE_DRIVER_ENDPOINTS[[ep]],format(sets[[ep]]$events,big.mark=","),
      format(sets[[ep]]$n,big.mark=",")),character(1)),collapse="; ")
  c("Supplementary Figure S10. Inputs that drive the transferred XGBoost score at Dana-Farber.",
    paste0("TreeSHAP contributions (log hazard) of the platinum-trained XGBoost model, fitted at the other three institutions and applied unchanged,",
      " at ADT day ",paste(manifest$landmarks,collapse=", ")," for NEPC (pathology tiers 1–3), strict AVPC and platinum (",sizes,
      "; the Figure 5b risk sets). Flagged patients have a score in the top ",round(100*(1-manifest$flag_quantile)),
      "% of each endpoint's patients."),
    paste0("(a) Mean absolute contribution of each model input among flagged patients with the event, for the ",manifest$n_features,
      " inputs with the largest value in any endpoint."),
    paste0("(b) Difference in mean contribution from all event-free patients, by laboratory test (all inputs of a test summed), for caught cases",
      " (flagged), missed cases (not flagged) and flagged patients without an observed event; the ",manifest$n_labs,
      " tests with the largest difference in any group are shown, with alkaline phosphatase and PSA always included, and the remaining inputs summed.",
      " Within each group the rows add up to the difference in mean score (last row); column headers give the difference for all cases.",
      " Intervals are 95% percentile intervals from ",format(manifest$n_bootstrap,big.mark=","),
      " bootstrap resamples drawn within caught, missed, flagged event-free and unflagged event-free patients.",
      " Caught and missed cases are defined by the score, so their differences are descriptive. Groups with fewer than ",
      manifest$min_n," patients are not shown."),
    figure_adjustment_terms_note(),
    "ADT, androgen-deprivation therapy; AVPC, aggressive-variant prostate cancer; NEPC, neuroendocrine prostate cancer; PSA, prostate-specific antigen; SHAP, Shapley additive explanations.")
}

# ---- Main Figure 6 (formerly "v2"): subsequent IHC testing and lineage findings ----
# The notebook 05_NE_specificity compiled figure, restyled for the manuscript: a continuous-score ORs for four outcomes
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
    stop(label," needs all ",length(outcomes)," outcomes at days 0 and 180 in one population; rerun notebook 05_NE_specificity")
  population <- d$population[1]
  if(any(!is.finite(d$n) | d$events<0 | d$events>d$n)) stop("Inconsistent ",label," counts")
  if(any(d$high_n>d$high_N | d$low_n>d$low_N | d$high_N>d$n | d$low_N>d$n,na.rm=TRUE)) stop("Invalid quintile counts")
  if(any(is.finite(d$auc) & !d$outcome %in% roc_outcomes))
    stop(label," AUCs outside the ROC outcomes; rerun notebook 05_NE_specificity")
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
  if(is.null(x) || !nzchar(x)) stop("Figure 6 manifest has no caption; rerun notebook 05_NE_specificity")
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
    stop("Alternate Figure 6 outcomes do not share one tested cohort; rerun notebook 05_NE_specificity")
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
  if(is.null(x) || !nzchar(x)) stop("Alternate Figure 6 manifest has no caption; rerun notebook 05_NE_specificity")
  for(k in c("A","B","C","D")) x <- gsub(paste0("(",k,")"),paste0("(",tolower(k),")"),x,fixed=TRUE)
  population <- FIGURE6_TESTED_POPULATIONS[[manifest$population]]
  c(x,paste0("In a, points and bars show odds ratios and 95% CIs at ADT days 0 (circles) and 180 (triangles); events/N are patients with the finding among ",
      population,"."),
    "The extraction is rule-based from pathology reports; follow-up varies between patients.",
    figure_adjustment_terms_note())
}

# ---- Shared runner -------------------------------------------------------------------
# section: main or supplement; input(config) is the folder the manuscript notebook exported to (required);
# scene(tables, manifest) may use the manifest (e.g. Figure 6 v2's quintile fraction).
# An export of notebook 04 sits in <transfer no-DFCI>/<folder>, unless config[[option]] names another place.
transfer_export_input <- function(option, folder) function(config) {
  root <- config[[option]]
  if(is.null(root)) {
    transfer <- config$federated_transfer_no_dfci_path
    if(is.null(transfer)) transfer <- file.path(config$data_root,"rhino_data_v3","federated_transfer_adt_no_DFCI")
    root <- file.path(transfer,folder)
  }
  root
}
REVIEWER_SUPPLEMENTS <- list(
  # S7: notebook 04's metastatic-transfer cell (metastatic_transfer.py), exported next to the transfer outputs.
  metastatic_transfer=list(notebook="04_federated_transfer",notebook_dir="manuscript",figure="S7_metastatic_transfer",
    files="metastatic_mean_auc.csv",input=transfer_export_input("metastatic_transfer_path","metastatic_transfer"),
    tables=metastatic_transfer_tables,scene=metastatic_transfer_scene,
    panels=function(t) metastatic_transfer_panels(t),caption=metastatic_transfer_caption,height=7.2),
  # S9: notebook 04's clinical-baseline cell (clinical_baselines.py), exported next to the transfer outputs. The
  # notebook's manifest still names S9_clinical_baselines, the four-panel figure removed 2026-12-17 (retired below).
  clinical_baselines=list(notebook="04_federated_transfer",notebook_dir="manuscript",figure="S9_clinical_increment_alternate",
    manifest_figures="S9_clinical_baselines",retired="S9_clinical_baselines",retired_data="clinical_increment",
    files="clinical_baselines.csv",
    input=transfer_export_input("clinical_baselines_path","clinical_baselines"),
    tables=clinical_baseline_tables,scene=clinical_gain_scene,
    panels=function(t) clinical_gain_panels(t),caption=clinical_gain_caption,height=7.4),
  # S10: notebook 04's score-driver cell (score_drivers.py), exported next to the transfer outputs; day 180 only.
  score_drivers=list(notebook="04_federated_transfer",notebook_dir="manuscript",figure="S10_score_drivers",
    files=c("score_driver_magnitude.csv","score_driver_gap.csv"),landmarks=180,
    input=transfer_export_input("score_drivers_path","score_drivers"),
    tables=score_driver_tables,scene=score_driver_scene,panels=score_driver_panels,caption=score_driver_caption,
    height=function(t) sum(score_driver_heights(t))+.3),
  # Main Figure 6 (relabelled from "Figure 6 v2" 2026-12-16; it replaced the original IHC Figure 6, which is retired
  # and wrote the same filename). Manifests written before the relabel name the old figure, so both are accepted.
  ihc_validation_v2=list(notebook="05_NE_specificity",notebook_dir="manuscript",figure="06_ihc_validation",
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
  ihc_validation_tested=list(notebook="05_NE_specificity",notebook_dir="manuscript",figure="06_ihc_validation_tested",
    section="main",files=c("figure6_compiled_data.csv","roc_points.csv"),
    input=function(config) file.path(REVIEWER_SUPPLEMENTS$ihc_validation_v2$input(config),"tested_subset"),
    tables=figure6_tested_tables,scene=figure6_tested_scene,
    panels=function(t) {p <- figure6_tested_panels(t); c(list(p$association$plot,p$association$labels),unname(p[-1L]))},
    private_columns="threshold",caption=figure6_tested_caption,height=FIGURE6_TESTED_HEIGHT,width=FIGURE6_V2_WIDTH))

run_reviewer_supplement_workflow <- function(config,key,stage,script_dir,prepare_overwrite=FALSE,render_overwrite=FALSE,dpi=200) {
  stage <- match.arg(stage,c("all","prepare","render"))
  spec <- REVIEWER_SUPPLEMENTS[[key]]
  if(is.null(spec)) stop("Unknown reviewer supplement: ",key)
  if(is.null(spec$input)) stop(spec$figure," has no input(): every figure reads a manuscript notebook's export")
  input <- spec$input(config)
  section <- if(is.null(spec$section)) "supplement" else spec$section
  notebook <- file.path(spec$notebook_dir,paste0(spec$notebook,".ipynb"))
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
       !manifest$figure %in% (if(is.null(spec$manifest_figures)) spec$figure else spec$manifest_figures) ||
       !setequal(manifest$landmarks,if(is.null(spec$landmarks)) METASTATIC_TRANSFER_LANDMARKS else spec$landmarks) ||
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
  render <- function(spec,key,plot) {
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
      height <- if(is.function(spec$height)) spec$height(prepared$tables) else spec$height
      ggplot2::ggsave(temporary,plot,width=if(is.null(spec$width)) FIGURE_MANUSCRIPT_WIDTH else spec$width,height=height,dpi=dpi,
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
    # Earlier filenames of this figure (PDF, manuscript_data bundle, figure-data folder) move into the cache after
    # a successful render; the bundle index is then rebuilt without them.
    moved <- FALSE
    for(old in c(if(length(spec$retired)) file.path(output_root,section,paste0(spec$retired,".pdf")),
                 file.path(manuscript_bundle_root(config),section,spec$retired),
                 file.path(data_root,section,spec$retired_data))) if(file.exists(old)) {
      parent <- file.path(cache,"previous_exports")
      dir.create(parent,showWarnings=FALSE)
      archive <- tempfile("renamed-",tmpdir=parent)
      dir.create(archive)
      if(!file.rename(old,file.path(archive,basename(old)))) stop("Cannot retire ",old)
      moved <- TRUE
    }
    if(moved) manuscript_bundle_index(config)
    message(spec$figure,": ",path)
  }
  if(stage!="prepare") {
    render(spec,key,prepared$plot)
  }
  invisible(list(snapshot=snapshot,key=key))
}
