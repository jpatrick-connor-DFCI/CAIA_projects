source("COMPASS/figures/COMPASS_generate_figures_pipeline.R")
source("COMPASS/figures/figure_workflow.R")
source("COMPASS/figures/checklist_supplement.R")

# Styling a manuscript copy must not mutate a layer shared by the standalone.
p <- ggplot(tibble(x=1,y=2,label="Unchanged"),aes(x,y,label=label)) +
  geom_text(size=6) + theme_classic() +
  theme(axis.title.y=element_text(size=20),axis.text.x=element_text(size=18))
q <- manuscript_style(p,"Copy","A")
stopifnot(p$layers[[1]]$aes_params$size==6,q$layers[[1]]$aes_params$size==FIGURE_FONT_SIZES[["body"]]/ggplot2::.pt,
  q$theme$axis.title.y$size==FIGURE_FONT_SIZES[["axis_title"]],q$theme$axis.title.y$face=="bold",q$theme$axis.text.x$size==FIGURE_FONT_SIZES[["body"]],
  identical(p$data,q$data),is.null(q$labels$title),identical(q$labels$tag,"a"))
flow <- manuscript_style(p+theme(axis.text=element_blank()),"Flow","A")
stopifnot(inherits(flow$theme$axis.text.x,"element_blank"),inherits(flow$theme$axis.text.y,"element_blank"))
specs <- manuscript_specs()
spec_keys <- vapply(specs,`[[`,character(1),"key")
spec_by_key <- function(key) specs[[match(key,spec_keys)]]
# Figure 1 has panels a-e only (no data-availability or federated site-count panels).
cohort_specs <- specs[spec_keys=="01_cohort_overview"]
stopifnot(length(cohort_specs)==1,cohort_specs[[1]]$height==9,cohort_specs[[1]]$width==10,
  identical(cohort_specs[[1]]$members,MANUSCRIPT_COHORT_MEMBERS),
  max(cohort_specs[[1]]$layout)==5,length(cohort_specs[[1]]$titles)==5)
# Figure 2: one spec per cohort (the ADT day-0 cohort), keyed with a variant suffix.
stopifnot(identical(spec_keys[startsWith(spec_keys,"02_")],paste0("02_llm_nepc_avpc__",names(FIGURE2_COHORTS))),
  identical(names(FIGURE2_COHORTS),"lm0"),
  identical(spec_by_key("02_llm_nepc_avpc__lm0")$members,figure2v3_stems("lm0")),
  all(vapply(specs[startsWith(spec_keys,"02_")], `[[`, numeric(1), "width")==10),
  identical(figure2v3_variant(c("figure2v3_icd_metric_bar","figure2v3_lm0_enrichment","figure2v3_metric_bar",
    "figure2v3_xyz_enrichment")),c(NA,"lm0",NA,NA)),
  identical(figure2v3_panel("figure2v3_lm0_subtype_landscape"),"subtype_landscape"),
  manuscript_base_key("02_llm_nepc_avpc__lm0")=="02_llm_nepc_avpc",
  identical(manuscript_figure2_header("lm0","DFCI analysis cohort (N=4,000; 1,234 with an LLM label)"),
    "Cohort: DFCI analysis cohort with LLM label (n = 1,234)"),
  identical(manuscript_figure2_header("lm0",NULL),"Cohort: DFCI analysis cohort with LLM label"))
fed3_spec <- spec_by_key("federated_03_univariable")
stopifnot(fed3_spec$height==11.03*.95,fed3_spec$width==10,identical(fed3_spec$row_heights,c(1.65,.32,1.5,1.5)),
  identical(fed3_spec$shared_legend_panels,1:2),all(fed3_spec$layout[2,]==7),
  identical(manuscript_dfci_volcano_ylim,c(-.2,36)),
  manuscript_dfci_km_landmark==180,
  grepl("landmark180",fed3_spec$members[4],fixed=TRUE),
  grepl("landmark180",fed3_spec$members[6],fixed=TRUE),
  identical(manuscript_dfci_landmark_headers,c("+0 days","+180 days")),
  identical(manuscript_km_y_label,"Platinum-free\nprobability"),
  !any(c("03_dfci_univariable","04_multivariable_labs") %in% spec_keys))
# The HR direction guide sits under the shared volcano legend.
direction <- hr_direction_grob()
direction_text <- unname(unlist(lapply(direction$children,function(x) if(inherits(x,"text")) x$label)))
stopifnot(inherits(direction,"gTree"),identical(direction_text,c("1","Larger association with platinum hazard in the labeled direction")),
  direction$children[[4]]$gp$fontsize==FIGURE_FONT_SIZES[["axis_title"]],
  identical(MANUSCRIPT_UNIVARIABLE_KEYS,"federated_03_univariable"))
landmark_header <- manuscript_center_landmark_header(ggplot()+labs(subtitle="+180 days"))
stopifnot(landmark_header$theme$plot.subtitle$face=="bold",
  landmark_header$theme$plot.subtitle$hjust==.5,
  landmark_header$theme$plot.subtitle$size==FIGURE_FONT_SIZES[["subtitle"]])

# Captions mirror the paired Markdown/text layout used by the clinical text
# embedding project and retain figure-specific audit language.
captions <- manuscript_captions()
grid_keys <- paste0("federated_06_checklist_no_dfci__lm",rep(c(0,180),each=2),"_h",c(365,1825))
federated_keys <- c("federated_03_univariable","federated_04_multivariable","federated_04_multivariable__full_features",
  "federated_05_transfer_no_dfci__top_bottom_20_all_endpoints","federated_05_transfer_no_dfci__no_d",
  "federated_05_transfer_no_dfci__cox_hr_cohorts","federated_06_checklist_no_dfci",
  "federated_05_transfer_no_dfci__model_comparison",grid_keys)
local_keys <- c("01_cohort_overview","02_llm_nepc_avpc__lm0","03_cohort_sensitivity_supplement")
main5 <- captions[["federated_05_transfer_no_dfci__top_bottom_20_all_endpoints"]]
main6 <- captions[["federated_06_checklist_no_dfci"]]
stopifnot(length(captions)==15,setequal(names(captions),c(local_keys,federated_keys)),
  all(startsWith(unname(captions[local_keys]),paste0("Figure ",c(1,2,3),". "))),
  all(grepl("^Federated Figure ([3-6])[. ]",unname(captions[federated_keys[c(1,2,5)]]))),
  setequal(unique(manuscript_base_key(names(captions))),names(MANUSCRIPT_SECTIONS)),
  grepl("any dated platinum",captions[["02_llm_nepc_avpc__lm0"]],fixed=TRUE),
  !grepl("(f) DFCI patients",captions[["01_cohort_overview"]],fixed=TRUE),
  grepl("bottom and top 20%",captions[["federated_03_univariable"]],fixed=TRUE),
  !grepl("Kaplan-Meier",captions[["federated_05_transfer_no_dfci__no_d"]],fixed=TRUE),
  !grepl("Gleason score (d)",captions[["federated_05_transfer_no_dfci__no_d"]],fixed=TRUE),
  grepl("22,140 patients (665 platinum events)",captions[["federated_03_univariable"]],fixed=TRUE),
  grepl("Gleason score and age (b)",captions[["federated_05_transfer_no_dfci__no_d"]],fixed=TRUE),
  grepl("(c-e) Kaplan-Meier",captions[["federated_06_checklist_no_dfci"]],fixed=TRUE),
  grepl("same sequenced patients with a Gleason score",captions[["federated_06_checklist_no_dfci"]],fixed=TRUE),
  !any(grepl("C-index",unname(captions),fixed=TRUE)),
  grepl("4,429/133",captions[["federated_04_multivariable"]],fixed=TRUE),
  # Main Figure 5 is the manuscript caption verbatim (AUC a, KM b–d, Cox HRs e, probabilities f–h; 2026-12-16).
  startsWith(main5,"Figure 5. Transfer of platinum-trained federated models to DFCI. "),
  # 2026-12-16: panel a is XGBoost only; the three models moved to S6 (S9 until the reorder). No AUC values print above bars.
  grepl("federated XGBoost model at ADT days 0 and 180",main5,fixed=TRUE),
  !grepl("values above the bars",main5,fixed=TRUE),
  grepl("compared in Supplementary Figure 6",main5,fixed=TRUE),
  !grepl("dynamic DeepHit and Elastic-Net Cox models at",main5,fixed=TRUE),
  startsWith(captions[["federated_05_transfer_no_dfci__model_comparison"]],
    "Supplementary Figure 6. Transfer of the three platinum-trained federated models to DFCI."),
  grepl("federated XGBoost, dynamic DeepHit and Elastic-Net Cox models",
    captions[["federated_05_transfer_no_dfci__model_comparison"]],fixed=TRUE),
  !grepl("values above the bars",captions[["federated_04_multivariable"]],fixed=TRUE),
  # S5 = the models with adjustment terms (2026-12-16); Figure 4 points to it.
  startsWith(captions[["federated_04_multivariable__full_features"]],
    "Supplementary Figure 5. Federated elastic-net Cox and XGBoost models with adjustment terms at inference."),
  grepl("compared in Supplementary Figure 5",captions[["federated_04_multivariable"]],fixed=TRUE),
  grepl("for platinum, NEPC tier 1, NEPC tiers 1–2, NEPC tiers 1–3, and AVPC",main5,fixed=TRUE),
  grepl("(e) Separate univariable Cox HRs",main5,fixed=TRUE),
  grepl("(b–d) Platinum-free, NEPC tiers 1–3-free, and AVPC-free Kaplan–Meier curves",main5,fixed=TRUE),
  grepl("(f–h) Corresponding five-year event probabilities",main5,fixed=TRUE),
  !grepl("averaged over 1, 2, 3, and 5 years",main5,fixed=TRUE),
  # The unnumbered legacy checklist composite and the checklist grid show the same endpoint subsets.
  startsWith(main6,"Generalized federated checklist transfer. "),
  grepl("five-year",main5,fixed=TRUE),!grepl("10-year|10 years",main5),
  !grepl("displayed below panels c-e",main5,fixed=TRUE),
  all(vapply(grid_keys,function(k) grepl("(c-e) Kaplan-Meier platinum-free (c), NEPC (t1–t3)-free (d), and AVPC-free (e) survival",
    captions[[k]],fixed=TRUE),logical(1))),
  grepl("(NEPC) at three nested evidence tiers (t1; t1–t2; t1–t3), and aggressive-variant",main6,fixed=TRUE),
  grepl("(c-e) Kaplan-Meier platinum-free (c), NEPC (t1–t3)-free (d), and AVPC-free (e) survival",main6,fixed=TRUE),
  startsWith(captions[["federated_05_transfer_no_dfci__cox_hr_cohorts"]],"Supplementary Figure 9. Cox hazard ratios"),
  all(vapply(c("(a) ADT landmark cohort:","(b) ADT landmark cohort with Gleason score:","(c) Sequencing cohort:"),
    grepl,logical(1),captions[["federated_05_transfer_no_dfci__cox_hr_cohorts"]],fixed=TRUE)),
  !grepl("somatic status was not used on the ADT clock",captions[["federated_05_transfer_no_dfci__cox_hr_cohorts"]],fixed=TRUE),
  # S9: TSG count instead of per-gene effects; cells estimated from one event.
  grepl("transferred score and TSG count.",captions[["federated_05_transfer_no_dfci__cox_hr_cohorts"]],fixed=TRUE),
  grepl("at least one event",captions[["federated_05_transfer_no_dfci__cox_hr_cohorts"]],fixed=TRUE),
  !grepl("each of TP53, RB1, and PTEN",captions[["federated_05_transfer_no_dfci__cox_hr_cohorts"]],fixed=TRUE))
caption_root <- tempfile("manuscript-caption-test-")
caption_paths <- manuscript_write_captions(caption_root)
stopifnot(length(caption_paths)==30,all(file.exists(caption_paths)))
# The federated set is numbered on its own; each caption sits in the
# manuscript folder of its figure's section.
caption_md <- caption_paths[endsWith(caption_paths,".md")]
stopifnot(setequal(basename(caption_md),paste0(c("figure1","figure2_lm0","figure3_supplement",
  paste0("federated_figure",c(3,4,6)),"federated_figure4_full_features","federated_figure5_no_d",
  "federated_figure5_top_bottom_20_all_endpoints","federated_figure5_cox_hr_cohorts",
  "federated_figure5_model_comparison",
  paste0("federated_figure6_lm",rep(c(0,180),each=2),"_h",c(365,1825))),".md")))
for(path in caption_md) stopifnot(identical(readLines(path,warn=FALSE),
  readLines(sub("[.]md$",".txt",path),warn=FALSE)))
caption_file <- function(section,name) file.path(caption_root,section,
  "manuscript","captions",paste0(name,".md"))
stopifnot(startsWith(readLines(caption_file("03_univariate/federated","federated_figure3"),n=1,warn=FALSE),"Federated Figure 3. "),
  file.exists(caption_file("01_cohort","figure1")),!file.exists(caption_file("02_llm","figure2")),
  file.exists(caption_file("02_llm","figure2_lm0")),
  file.exists(caption_file("05_transfer_survival","federated_figure5_no_d")),
  startsWith(readLines(caption_file("06_transfer_checklists","federated_figure6"),n=1,warn=FALSE),"Generalized federated checklist transfer. "),
  file.exists(caption_file("03_univariate/cohort_sensitivity","figure3_supplement")),
  file.exists(caption_file("04_multivariate/federated","federated_figure4")),
  !dir.exists(file.path(caption_root,"03_univariate","internal")),
  !dir.exists(file.path(caption_root,"04_multivariate","internal")),
  setequal(names(MANUSCRIPT_SECTIONS),manuscript_base_key(names(captions))))
unlink(caption_root,recursive=TRUE)

site_incidence <- tibble(site_name=c("dana_farber_caia_1_1","fred_hutch_caia_1_1","jhu_caia_1_1"),
  site=c("Dana-Farber","Fred Hutch","Johns Hopkins"))
# Figure 1 site panel: every site with a day-0 result, events/patients labels,
# a dagger under 25 events; sites without a day-0 row are dropped.
fig1_sites <- tibble(site_name=c(site_incidence$site_name,"msk_caia_1_1"),
    site=c(site_incidence$site,"MSK"),landmark_days=c(0,0,0,180),endpoint="platinum",
    n_patients=c(200,100,50,80),n_events=c(30,8,2,5))
fig1_site_plot <- figure1_site_counts_plot(fig1_sites)
stopifnot(inherits(fig1_site_plot,"ggplot"),nrow(fig1_site_plot$data)==3,
  identical(fig1_site_plot$data$count_label[order(fig1_site_plot$data$site)],
    c("30/200","8/100†","2/50†")),
  grepl("fewer than 25 events",fig1_site_plot$labels$subtitle,fixed=TRUE))

# Federated extreme KM summaries: schema v3 carries its fraction; legacy
# quintile exports (q20/q80) read as 20%.
legacy <- federated_km_summary_cutoffs(tibble(q20=1,q80=9))
current <- federated_km_summary_cutoffs(tibble(q_low=1,q_high=9,extreme_fraction=.1))
from_manifest <- federated_km_summary_cutoffs(tibble(q_low=1,q_high=9),fraction=.1)
stopifnot(legacy$extreme_fraction==.2,identical(c(legacy$q_low,legacy$q_high),c(1,9)),
  current$extreme_fraction==.1,from_manifest$extreme_fraction==.1,
  inherits(tryCatch(federated_km_summary_cutoffs(tibble(q_low=1,q_high=9)),error=identity),"error"),
  inherits(tryCatch(federated_km_summary_cutoffs(tibble(q=1)),error=identity),"error"))
fed_km_fixture <- function(fraction) {
  labels <- figure_extreme_labels(fraction)
  list(km_summary=tibble(scope="pooled",site_name=NA_character_,cutoff_scope="pooled",landmark_days=180,
      lab="PSA",status="ok",n_bottom=50,n_top=50,events_bottom=2,events_top=12,logrank_p=.001,
      q_low=.2,q_high=9.6,extreme_fraction=fraction),
    km=tidyr::expand_grid(stratum=labels,time=c(0,100,200)) %>%
      mutate(scope="pooled",site_name=NA_character_,cutoff_scope="pooled",landmark_days=180,lab="PSA",
        survival=1-time/1000*(stratum==labels[2]),lower=survival-.02,upper=pmin(1,survival+.02)))
}
fed_km <- plot_federated_lab_km(fed_km_fixture(.1),"PSA",180)
fed_km_legacy <- plot_federated_lab_km(fed_km_fixture(.2),"PSA",180)
stopifnot(inherits(fed_km,"ggplot"),grepl("bottom vs top 10%",fed_km$labels$title,fixed=TRUE),
  grepl("middle 80% not shown",fed_km$labels$caption,fixed=TRUE),
  grepl("bottom vs top 20%",fed_km_legacy$labels$title,fixed=TRUE),
  federated_extreme_pct(fed_km_fixture(.1))==10)

# Figure 1 is panels a-e only; Figure 2
# keeps the cohort header in the sidecar only.
blank <- function(caption=NULL) list(plot=ggplot(tibble(x=1,y=1),aes(x,y))+geom_point()+labs(caption=caption))
cohort_items <- setNames(lapply(MANUSCRIPT_COHORT_MEMBERS,function(stem) blank()),MANUSCRIPT_COHORT_MEMBERS)
figure2_items <- setNames(lapply(figure2v3_stems("lm0"),function(stem)
  blank("DFCI analysis cohort (N=2,287; 2,100 with an LLM label)")),figure2v3_stems("lm0"))
built <- manuscript_build(c(cohort_items,figure2_items),character(),tempdir())
stopifnot(setequal(names(built),c("01_cohort_overview","02_llm_nepc_avpc__lm0")),
  max(built[["01_cohort_overview"]]$spec$layout)==5,
  is.null(built[["02_llm_nepc_avpc__lm0"]]$spec$header),
  built[["02_llm_nepc_avpc__lm0"]]$spec$height==8*1.05,
  inherits(built[["02_llm_nepc_avpc__lm0"]]$plot,"gtable"))

# Endpoint selection does not combine event definitions or invent missing cells.
incidence <- tibble(cohort=c("adt","adt","adt_noprecastrate"),
  endpoint=c("platinum","nepc","platinum"),landmark_days=180,
  n_patients=c(100,100,NA),n_events=c(10,30,NA),status=c("ok","ok","missing"))
result <- manuscript_incidence(incidence)
stopifnot(nrow(result$data)==3,setequal(result$data$endpoint,c("platinum","nepc")),
  result$data$n_events[1]==10,!result$data$available[3],
  grepl("NEPC",result$legend,fixed=TRUE),
  grepl("not censoring-adjusted",result$legend,fixed=TRUE))

association_plot <- ggplot(tibble(hazard_ratio_per_sd=c(.8,1.2),ci_lower=c(.7,1),
  ci_upper=c(.9,1.4),cohort=c("adt","adt_noprecastrate")),
  aes(hazard_ratio_per_sd,cohort)) + geom_point()
dfci_combined <- manuscript_dfci_cohort_sensitivity(result,association_plot)
stopifnot(dfci_combined$spec$key=="03_cohort_sensitivity_supplement",
  identical(dfci_combined$spec$layout,rbind(c(1,2),c(3,3))),
  setequal(unique(dfci_combined$data$figure_section),
    c("incidence_and_counts","laboratory_associations")))

# The cohort-sensitivity forest shows hazard ratios on a log10 axis (null at 1), labeled with the ratios.
log_axis_source <- ggplot(tibble(hazard_ratio_per_sd=c(.7,1.2),ci_lower=c(.6,1.0),
  ci_upper=c(.9,1.4),cohort=c("a","b")),aes(hazard_ratio_per_sd,cohort)) + geom_point()
log_axis_plot <- manuscript_log_hazard_axis(log_axis_source)
log_axis_scale <- log_axis_plot$scales$get_scales("x")
stopifnot(log_axis_plot$labels$x=="Hazard ratio per SD (95% CI; log scale)",
  any(abs(log_axis_scale$breaks-1)<sqrt(.Machine$double.eps)))

# Federated Figure 4 from the captured federated CSVs. A flagged
# identifier remains in the supplied importance input and audit note.
performance <- bind_rows(lapply(c("elastic_net","xgboost"),function(family)
  expand_grid(landmark_days=c(0,180),config=c("both","baseline")) %>%
    mutate(test_mean_auc_t=.7,test_c_index=.65,n_test=20,n_events_test=4) %>%
    prepare_federated_performance(family) %>%
    mutate(name=as.character(name),input_audit_note=if(.env$family=="xgboost")
      "CAUTION: person_id has nonzero gain; audit before interpretation." else NA_character_)))
coefficients <- expand_grid(landmark_days=c(0,180),feature=c("PSA__max","Testosterone__mean")) %>%
  mutate(lab_name=sub("__.*$","",feature),feature_stat=sub("^.*__","",feature),
    coefficient=rep(c(.2,-.3),2),coef=coefficient,displayed=TRUE,identifier_feature=FALSE,input_audit_note=NA)
importance <- expand_grid(landmark_days=c(0,180),feature=c("PSA__max","person_id")) %>%
  mutate(lab_name=if_else(feature=="person_id","person_id","PSA"),feature_stat="max",
    gain=10,displayed=TRUE,identifier_feature=feature=="person_id",
    input_audit_note=performance$input_audit_note[5])
federated_models <- manuscript_federated_multivariable(performance,coefficients,importance)
stopifnot(grepl("person_id",federated_models$legend,fixed=TRUE),
  federated_models$spec$key=="federated_04_multivariable",
  federated_models$spec$width==10,federated_models$spec$height==10.5,
  length(federated_models$spec$titles)==3,
  inherits(federated_models$plot,"gtable"),nrow(federated_models$data)==6,
  identical(levels(federated_models$data$name),intersect(names(FEDERATED_MODEL_COLORS),setdiff(performance$name,"XGBoost baseline (age)"))),
  grepl("Day 180, Cox baseline (age)",federated_models$legend,fixed=TRUE),
  identical(manuscript_federated_feature_label(c("Alkaline phosphatase (max)",
    "Neutrophils absolute (n_observations)","Diastolic blood pressure (min)")),
    c("ALP (max)","Neutrophils abs. (n obs.)","DBP (min)")))
# Main ranking excludes auxiliary features before applying the 15-feature limit.
extra <- tibble(landmark_days=0, feature=c("PSA__n_observations","PSA__mean__missing","age","Body_height__mean","PSA__mean"),
  lab_name=c("PSA","PSA","age","Body height","PSA"),
  feature_stat=c("n_observations","mean missing","","mean","mean"),
  coefficient=c(9,8,7,6,.1),coef=coefficient,displayed=FALSE,identifier_feature=FALSE,input_audit_note=NA_character_)
focused_coefficients <- bind_rows(coefficients,extra)
focused <- manuscript_federated_multivariable(performance,focused_coefficients,importance,
  key="federated_04_multivariable")
full <- manuscript_federated_multivariable(performance,focused_coefficients,importance,
  key="federated_04_multivariable__full_features",full=TRUE)
stopifnot(!"XGBoost baseline (age)" %in% as.character(focused$data$name),
  "XGBoost baseline (age)" %in% as.character(full$data$name),
  "PSA__mean" %in% focused$panels[[2]]$data$feature,
  !any(extra$feature[1:4] %in% focused$panels[[2]]$data$feature),
  # S5 (models with adjustment terms): observation counts and missingness kept, age excluded.
  all(setdiff(extra$feature,"age") %in% full$panels[[2]]$data$feature),
  !"age" %in% full$panels[[2]]$data$feature,
  "person_id" %in% full$panels[[4]]$data$feature,
  !"person_id" %in% focused$panels[[4]]$data$feature)
unknown_series <- tryCatch(manuscript_federated_multivariable(
  mutate(performance,name=if_else(row_number()==1,"Other",name)),coefficients,importance),error=identity)
stopifnot(inherits(unknown_series,"error"))
clinical_fixture <- function() tidyr::expand_grid(endpoint=c("NEPC","avpc","platinum"),landmark_days=c(0,180),
    subpopulation=c("gleason","trio","trio_gleason","other"),
    bundle=c("xgboost_federated_model_adt","cox_federated_elasticnet_model_adt"),
    model=c("transferred_labs","transferred_age","clinical_cox","combined_cox")) %>%
  mutate(model_family=if_else(startsWith(bundle,"xgboost"),"xgboost_cox","elastic_net_cox"),
    n_patients=if_else(subpopulation=="gleason",400,150),n_events=20,n_scored=n_patients,n_scored_events=n_events,
    c_index=case_when(model=="combined_cox"~.74,model=="clinical_cox"~.7,model=="transferred_labs"~.62,TRUE~.55),
    c_index_lo=c_index-.05,c_index_hi=c_index+.05,
    delta_c_vs_transferred=if_else(model=="transferred_labs",NA_real_,c_index-.62),
    delta_lo=delta_c_vs_transferred-.04,delta_hi=delta_c_vs_transferred+.04,
    mean_auc=c_index+.02,mean_auc_lo=mean_auc-.05,mean_auc_hi=mean_auc+.05,
    delta_auc_vs_transferred=if_else(model=="transferred_labs",NA_real_,mean_auc-.64),
    delta_auc_lo=delta_auc_vs_transferred-.04,delta_auc_hi=delta_auc_vs_transferred+.04,
    delta_auc_vs_clinical=if_else(model=="combined_cox",mean_auc-.72,NA_real_),
    delta_auc_vs_clinical_lo=delta_auc_vs_clinical-.03,delta_auc_vs_clinical_hi=delta_auc_vs_clinical+.03,
    c_index_apparent=NA_real_,mean_auc_apparent=NA_real_,n_folds=5,n_failed_folds=0,n_convergence_warnings=0,
    note=NA_character_)
# Federated Figure 5: a = full-cohort discrimination, b/c/d = vs Gleason, TP53/RB1/PTEN and both.
transfer_metrics <- tidyr::expand_grid(endpoint=c("nepc","avpc","platinum"),
    bundle=c("xgboost_federated_model_adt","cox_federated_elasticnet_model_adt"),
    landmark_days=c(0,180),config=c("both","baseline")) %>%
  mutate(model_family=if_else(startsWith(bundle,"xgboost"),"xgboost_cox","elastic_net_cox"),
    n_patients=1000,n_events=30,c_index=.6,c_index_lo=.55,c_index_hi=.65,
    delta_c_vs_baseline=if_else(config=="both",.05,NA_real_),delta_c_lo=.01,delta_c_hi=.09,
    mean_auc=.62,mean_auc_lo=.57,mean_auc_hi=.67,
    delta_auc_vs_baseline=if_else(config=="both",.06,NA_real_),delta_auc_lo=.02,delta_auc_hi=.1)
transfer_clinical <- mutate(filter(clinical_fixture(),subpopulation!="other"),endpoint=tolower(endpoint))
fig5 <- manuscript_federated_transfer_no_dfci(transfer_metrics,transfer_clinical)
fig5_strips <- levels(fig5$panels[[1]]$data$endpoint_label)
stopifnot(fig5$spec$key=="federated_05_transfer_no_dfci",inherits(fig5$plot,"gtable"),
  identical(fig5$spec$titles,c("Discrimination","Patients with Gleason score","Sequenced patients",
    "Sequenced patients with Gleason score")),
  abs(fig5$spec$height-sum(MANUSCRIPT_TRANSFER_ROW_HEIGHTS[c("first",rep("clinical",3))]))<1e-9,identical(dim(fig5$spec$layout),c(4L,6L)),
  all(apply(fig5$spec$layout,1,function(row) length(unique(row))==1)),
  grepl("b: patients with a Gleason score",fig5$legend,fixed=TRUE),
  grepl("c: sequenced patients,",fig5$legend,fixed=TRUE),
  grepl("d: sequenced patients with a Gleason score",fig5$legend,fixed=TRUE),
  grepl("combined Cox",fig5$legend,fixed=TRUE),!grepl("burden",fig5$legend,fixed=TRUE),
  grepl("PLATINUM: 0d 400/20",fig5$legend,fixed=TRUE),!grepl("ΔAUC",fig5$legend,fixed=TRUE),
  !grepl("ΔC",fig5$legend,fixed=TRUE),
  # Endpoint strips omit cohort counts; the source tables retain them.
  all(c("platinum","avpc","nepc") %in% names(FEDERATED_TRANSFER_ENDPOINTS)),
  identical(fig5_strips,unname(FEDERATED_TRANSFER_ENDPOINTS)))
fig5_no_d <- manuscript_federated_transfer_no_dfci(transfer_metrics,transfer_clinical,
  include=c("gleason","trio"),key="federated_05_transfer_no_dfci__no_d")
stopifnot(fig5_no_d$spec$key=="federated_05_transfer_no_dfci__no_d",
  identical(fig5_no_d$spec$titles,fig5$spec$titles[1:3]),
  !grepl("d: sequenced patients with a Gleason score",fig5_no_d$legend,fixed=TRUE))
fig5_trio <- manuscript_federated_transfer_no_dfci(transfer_metrics,filter(transfer_clinical,subpopulation=="trio"))
stopifnot(identical(fig5_trio$spec$titles,c("Discrimination","Sequenced patients")),
  grepl("b: sequenced patients,",fig5_trio$legend,fixed=TRUE))
fallback_message <- NULL
fig5_a <- withCallingHandlers(manuscript_federated_transfer_no_dfci(transfer_metrics,NULL),
  message=function(m) {fallback_message <<- c(fallback_message,conditionMessage(m)); invokeRestart("muffleMessage")})
stopifnot(length(fig5_a$spec$titles)==1,fig5_a$spec$height==MANUSCRIPT_TRANSFER_ROW_HEIGHTS[["first"]],
  any(grepl("clinical comparison unavailable",fallback_message,fixed=TRUE)))
# Figure 5a with rhino_data_v3: XGBoost and the dynamic DeepHit arm as dodged bars. A landmark-arm
# DeepHit full model never reaches the panel (load_federated_transfer drops it), and elastic-net is not shown.
dh_metrics <- dplyr::bind_rows(transfer_metrics,
  mutate(filter(transfer_metrics,model_family=="xgboost_cox"),bundle="deephit_federated_model_adt",
    model_family="dynamic_deephit",training_arm=if_else(config=="both","dynamic","landmark"),mean_auc=.66))
dh_dir <- tempfile("transfer-dh-"); dir.create(dh_dir)
readr::write_csv(dplyr::bind_rows(dh_metrics,mutate(filter(dh_metrics,model_family=="dynamic_deephit",config=="both"),
  training_arm="landmark",mean_auc=.6)),file.path(dh_dir,"transfer_metrics.csv"))
dh_loaded <- suppressWarnings(load_federated_transfer(dh_dir,"metrics"))
stopifnot(!any(dh_loaded$training_arm %in% "landmark" & dh_loaded$config!="baseline"),
  any(dh_loaded$model_family=="dynamic_deephit" & dh_loaded$training_arm %in% "dynamic"))
fig5_dh <- manuscript_federated_transfer_no_dfci(dh_metrics,NULL,include=character(),model_families="xgboost_cox",
  discrimination_families=c("xgboost_cox","dynamic_deephit"),discrimination_bars=TRUE)
fig5_dh_models <- levels(droplevels(fig5_dh$panels[[1]]$data$model))
stopifnot(identical(fig5_dh_models,c("Federated XGBoost","Federated dynamic DeepHit")),
  any(vapply(fig5_dh$panels[[1]]$layers,function(l) inherits(l$geom,"GeomCol") &&
    inherits(l$position,"PositionDodge"),logical(1))),
  fig5_dh$spec$height==MANUSCRIPT_TRANSFER_ROW_HEIGHTS[["single"]],
  grepl("Federated XGBoost and Federated dynamic DeepHit models",fig5_dh$legend,fixed=TRUE))
# Supplementary Figure 6 (2026-12-16; S9 before the reorder): the three transferred models as dodged bars, moved out of Figure 5a,
# which now shows XGBoost only. Every bar carries its mean AUC(t) above the CI.
three_models <- bind_rows(dh_metrics,mutate(filter(transfer_metrics,
    model_family=="xgboost_cox"),bundle="elastic_net_federated_model_adt",model_family="elastic_net_cox",mean_auc=.64))
fig5_en <- manuscript_federated_transfer_no_dfci(three_models,NULL,NULL,include=character(),
  key=FEDERATED_TRANSFER_MODEL_COMPARISON_KEY,model_families=FEDERATED_TRANSFER_MODEL_COMPARISON_FAMILIES,
  discrimination_bars=TRUE,endpoints=manuscript_transfer_endpoints())
fig5_xgb <- manuscript_federated_transfer_no_dfci(three_models,NULL,include=character(),model_families="xgboost_cox",
  discrimination_families="xgboost_cox",discrimination_bars=TRUE)
bar_labels <- function(p) unlist(lapply(ggplot2::ggplot_build(p)$data,function(layer) layer$label))
stopifnot(identical(levels(droplevels(fig5_en$panels[[1]]$data$model)),
    c("Federated XGBoost","Federated dynamic DeepHit","Federated elastic-net Cox")),
  grepl("Federated XGBoost, Federated dynamic DeepHit and Federated elastic-net Cox models",fig5_en$legend,fixed=TRUE),
  length(fig5_en$panels)==1L,fig5_en$spec$width==FIGURE_MANUSCRIPT_WIDTH*1.20*1.10,
  isTRUE(all.equal(fig5_en$spec$height,MANUSCRIPT_TRANSFER_ROW_HEIGHTS[["single"]]*1.3,check.attributes=FALSE)),
  identical(levels(droplevels(fig5_xgb$panels[[1]]$data$model)),"Federated XGBoost"),
  "0.64" %in% bar_labels(fig5_en$panels[[1]]),
  sum(nzchar(bar_labels(fig5_xgb$panels[[1]])))==sum(is.finite(fig5_xgb$panels[[1]]$data$value)),
  identical(figure_and_list(c("a","b")),"a and b"))
# Federated Figure 5 e-h: patient-level transfer scores -> aggregate KM tables.
km_patients_fixture <- function(n=900) {
  set.seed(11)
  score <- rnorm(n); score[1:60] <- 0
  gleason <- sample(c(6:10,NA),n,TRUE)
  sequenced <- seq_len(n)%%2==0
  # Sequenced before ADT + landmark (ADT_* columns, Supplementary Figure 9 e): every third patient.
  adt_sequenced <- seq_len(n)%%3==0
  trio <- matrix(rbinom(3*n,1,.3),n,dimnames=list(NULL,c("TP53_ANY","RB1_ANY","PTEN_ANY")))
  bind_rows(lapply(c(adt="adt",sequencing="sequencing"),function(clock) {
    rows <- if(clock=="adt") seq_len(n) else which(sequenced)
    rates <- c(platinum=4e-4,nepc=2e-4,avpc=1e-3)
    bind_rows(lapply(names(rates),function(endpoint) {
      t <- rexp(n,rates[[endpoint]]*exp(score)*ifelse(!is.na(gleason)&gleason>=8,2,1)); censor <- runif(n,300,3000)
      bind_rows(lapply(c(elastic_net_cox="cox_federated_elasticnet_model_adt",xgboost_cox="xgboost_federated_model_adt"),
        function(bundle) { xgb <- startsWith(bundle,"xgboost"); seq_clock <- clock=="sequencing"
          scale <- c(platinum=1,nepc=1+1e-9,avpc=1.5)[[endpoint]]
          tibble(clock=clock,endpoint=toupper(endpoint),bundle=bundle,
          model_family=if(xgb) "xgboost_cox" else "elastic_net_cox",landmark_days=180,
          person_id=seq_len(n),risk_score=if(xgb) round(score) else score*scale,
          duration_days=pmin(t,censor),event=as.integer(t<=censor),GLEASON_SCORE=gleason,
          HAS_SEQUENCING=if(seq_clock) "True" else NA_character_,
          TP53_ANY=if(seq_clock) trio[,1] else NA_real_,RB1_ANY=if(seq_clock) trio[,2] else NA_real_,
          PTEN_ANY=if(seq_clock) trio[,3] else NA_real_,SOMATIC_N_GENES_ALTERED=NA_real_,
          ADT_HAS_SEQUENCING=ifelse(!seq_clock & adt_sequenced,"True",NA_character_),
          ADT_TP53_ANY=ifelse(!seq_clock & adt_sequenced,trio[,1],NA_real_),
          ADT_RB1_ANY=ifelse(!seq_clock & adt_sequenced,trio[,2],NA_real_),
          ADT_PTEN_ANY=ifelse(!seq_clock & adt_sequenced,trio[,3],NA_real_))[rows,]}))
    }))
  }))
}
km_dir <- tempfile("transfer-km-"); dir.create(km_dir)
readr::write_csv(km_patients_fixture(),file.path(km_dir,FEDERATED_TRANSFER_KM_FILE))
km_input <- load_federated_transfer_km(km_dir)
km_groups <- federated_transfer_km_groups(km_input)
# Scores differ by endpoint (as transferred scores do); cutpoints are per clock x endpoint x bundle x landmark.
top <- km_groups %>% filter(model_family=="elastic_net_cox") %>% group_by(clock,endpoint,bundle) %>%
  summarise(top=mean(score_extreme %in% "Top 20%"),decile=mean(score_decile %in% "Top 10%"),
    high=mean(score_half %in% "high score"),.groups="drop")
tied <- filter(km_groups,clock=="adt",bundle=="cox_federated_elasticnet_model_adt",person_id<=60)
seq_rows <- filter(km_groups,clock=="sequencing")
# The 60 tied zero scores sit at the median and go low, so the half split is ~47% high.
stopifnot(nrow(top)==6,all(abs(top$top-.2)<.02),all(abs(top$decile-.1)<.02),all(abs(top$high-.5)<.04),
  n_distinct(tied$score_extreme)==1,n_distinct(tied$score_half)==1,n_distinct(tied$score_quartile)==1,
  all(is.na(km_groups$trio_group[km_groups$clock=="adt"])),
  all(is.na(km_groups$trio_pattern[km_groups$clock=="adt"])),
  identical(seq_rows$gleason_group,figure_gleason_groups(seq_rows$GLEASON_SCORE)),
  all(!is.na(seq_rows$trio_group)),
  identical(unname(FEDERATED_TRANSFER_GRADIENT$trio_pattern$levels),
    c("WT","TP53","PTEN","RB1","2 MT","3 MT")))
trio_n <- seq_rows$TP53_ANY+seq_rows$RB1_ANY+seq_rows$PTEN_ANY
stopifnot(all(seq_rows$trio_pattern[trio_n==0]=="WT"),
  all(seq_rows$trio_pattern[trio_n==1 & seq_rows$TP53_ANY==1]=="TP53"),
  all(seq_rows$trio_pattern[trio_n==1 & seq_rows$PTEN_ANY==1]=="PTEN"),
  all(seq_rows$trio_pattern[trio_n==1 & seq_rows$RB1_ANY==1]=="RB1"),
  all(seq_rows$trio_pattern[trio_n==2]=="2 MT"),
  all(seq_rows$trio_pattern[trio_n==3]=="3 MT"),
  setequal(unique(na.omit(seq_rows$trio_pattern)),FEDERATED_TRANSFER_GRADIENT$trio_pattern$levels),
  all(seq_rows$trio_group[trio_n==0]==FEDERATED_TRANSFER_TRIO[1]))
en <- filter(km_groups,clock=="adt",bundle=="cox_federated_elasticnet_model_adt",endpoint=="nepc")
stopifnot(abs(mean(en$score_extreme %in% "Top 20%")-.2)<.02,
  identical(sort(unique(na.omit(en$score_quartile))),paste0("Q",1:4)),
  all(abs(table(en$score_quartile)/nrow(en)-.25)<.03))
# Tied scores never straddle quartiles: a collapsed quartile means no quartile groups at all.
stopifnot(all(is.na(federated_transfer_score_quantile(c(rep(0,8),1,2)))),
  identical(federated_transfer_score_quantile(1:8),paste0("Q",rep(1:4,each=2))),
  identical(federated_transfer_score_quantile(c(1:5,NA,6:8))[6],NA_character_))
km_tables <- federated_transfer_km_tables(km_input)
stopifnot(identical(names(km_tables),names(FEDERATED_TRANSFER_KM_TABLES)),
  identical(names(FEDERATED_TRANSFER_KM_TABLES),c("curves","summary","gradient")),
  setequal(unique(km_tables$summary$view),setdiff(names(FEDERATED_TRANSFER_KM_VIEWS),c("checklist","checklist_seq"))),
  !any(c("score_gleason","hr") %in% names(FEDERATED_TRANSFER_KM_VIEWS)),
  all(km_tables$summary$clock[km_tables$summary$view %in% c("trio","score_trio")]=="sequencing"),
  setequal(unique(km_tables$gradient$stratifier),names(FEDERATED_TRANSFER_GRADIENT)),
  all(km_tables$gradient$clock=="sequencing"),
  setequal(unique(km_tables$gradient$group[km_tables$gradient$stratifier=="trio_pattern"]),
    FEDERATED_TRANSFER_GRADIENT$trio_pattern$levels),
  all(km_tables$gradient$horizon_days==1825),
  all(km_tables$gradient$event_free>=0 & km_tables$gradient$event_free<=1,na.rm=TRUE),
  identical(federated_transfer_horizon_label(),"5-year"))
mixed_km <- km_tables
mixed_row <- which(mixed_km$gradient$model_family=="xgboost_cox" &
  mixed_km$gradient$landmark_days==180)[[1]]
mixed_km$gradient$clock[[mixed_row]] <- "adt"
stopifnot(inherits(tryCatch(plot_federated_transfer_gradient(mixed_km,"xgboost_cox",180),
  error=identity),"error"))
# A group whose every patient has the event before 5 years is 0, not missing;
# follow-up censored before 5 years is not estimable.
stopifnot(federated_transfer_event_free(tibble(duration_days=c(100,400,900),event=1L))[["event_free"]]==0,
  is.na(federated_transfer_event_free(tibble(duration_days=c(100,400,900),event=c(1L,0L,0L)))[["event_free"]]))
# Panels below the event floor are dropped, not drawn.
stopifnot(is.null(federated_transfer_km_fit(mutate(en,event=0L),"score_extreme",c("Bottom 20%","Top 20%"))))
p_km <- plot_federated_transfer_km(km_tables,"score_decile","nepc","elastic_net_cox",180)
stopifnot(inherits(p_km,"ggplot"),identical(p_km$labels$y,"NEPC-free probability"),
  grepl("Log-rank",p_km$labels$subtitle,fixed=TRUE))
# a-d, then one row of platinum/AVPC/NEPC KM panels (XGBoost, day 180), then the gradient.
fig5_km <- manuscript_federated_transfer_no_dfci(transfer_metrics,transfer_clinical,km_tables)
panel_h <- manuscript_federated_transfer_km(km_tables)$gradient
stopifnot(FEDERATED_TRANSFER_KM_FIGURE$model_family=="xgboost_cox",
  FEDERATED_TRANSFER_KM_FIGURE$landmark_days==180L,
  FEDERATED_TRANSFER_KM_HORIZON==1825,
  inherits(panel_h,"ggplot"),
  all(panel_h$data$model_family=="xgboost_cox"),
  all(panel_h$data$landmark_days==180L),
  all(panel_h$data$horizon_days==1825),
  all(panel_h$data$clock=="sequencing"))
stopifnot(inherits(fig5_km$plot,"gtable"),length(fig5_km$spec$titles)==8,
  identical(fig5_km$spec$titles[1:4],fig5$spec$titles),
  identical(fig5_km$spec$titles[5:8],c("Platinum: score extremes","AVPC: score extremes","NEPC: score extremes",
    "5-year event-free probability")),
  identical(dim(fig5_km$spec$layout),c(6L,6L)),
  identical(fig5_km$spec$layout[5,],rep(5:7,each=2)),all(fig5_km$spec$layout[6,]==8),
  abs(fig5_km$spec$height-(sum(MANUSCRIPT_TRANSFER_ROW_HEIGHTS[c("first",rep("clinical",3))])+MANUSCRIPT_TRANSFER_ROW_HEIGHTS[["km"]]+MANUSCRIPT_TRANSFER_ROW_HEIGHTS[["gradient"]]))<1e-9,
  grepl("e: Kaplan-Meier platinum-free survival from the 180-day landmark",fig5_km$legend,fixed=TRUE),
  grepl("f: Kaplan-Meier AVPC-free survival",fig5_km$legend,fixed=TRUE),
  grepl("g: Kaplan-Meier NEPC-free survival",fig5_km$legend,fixed=TRUE),
  grepl("top vs bottom 10% of the transferred XGBoost score",fig5_km$legend,fixed=TRUE),
  grepl("h: Kaplan-Meier 5-year event-free probability (95% CI) from 180 days after the sequencing date",fig5_km$legend,fixed=TRUE),
  grepl("All use the sequencing clock (sequenced patients).",fig5_km$legend,fixed=TRUE),
  !grepl("hazard ratio",fig5_km$legend,ignore.case=TRUE))
fig5_km_no_d <- manuscript_federated_transfer_no_dfci(transfer_metrics,transfer_clinical,km_tables,
  include=c("gleason","trio"),key="federated_05_transfer_no_dfci__no_d")
stopifnot(length(fig5_km_no_d$spec$titles)==7,identical(fig5_km_no_d$spec$layout[4,],rep(4:6,each=2)),
  grepl("d: Kaplan-Meier platinum-free",fig5_km_no_d$legend,fixed=TRUE),
  grepl("g: Kaplan-Meier 5-year",fig5_km_no_d$legend,fixed=TRUE))
# Without the clinical comparison the KM panels follow panel a.
fig5_km_a <- suppressMessages(manuscript_federated_transfer_no_dfci(transfer_metrics,NULL,km_tables))
stopifnot(length(fig5_km_a$spec$titles)==5,grepl("b: Kaplan-Meier",fig5_km_a$legend,fixed=TRUE),
  identical(fig5_km_a$spec$layout[2,],rep(2:4,each=2)),all(fig5_km_a$spec$layout[3,]==5))
# Main Figure 5: XGBoost only, the KM panels, then 5-year platinum by score decile, Gleason and any alteration.
fig5_main <- manuscript_federated_transfer_no_dfci(transfer_metrics,NULL,km_tables,include=character(),
  model_families="xgboost_cox",probability=TRUE)
risk <- plot_federated_transfer_horizon_risk(km_tables,"xgboost_cox",180L)
risk_q <- plot_federated_transfer_horizon_risk(km_tables,"xgboost_cox",180L,score_stratifier="score_extreme")
stopifnot(identical(levels(risk_q$data$group)[1:2],c("Q1","Q5")),
  identical(levels(risk_q$data$stratifier_label)[1],"XGBoost Quintiles"))
# Optional median split (Figure 5 f-h used it 2026-12-11 to 12-16); still available via probability_half.
risk_half <- plot_federated_transfer_horizon_risk(km_tables,"xgboost_cox",180L,score_stratifier="score_half")
half_rows <- filter(km_tables$gradient,stratifier=="score_half",model_family=="xgboost_cox",landmark_days==180,endpoint=="platinum")
seq_platinum <- filter(km_input,clock=="sequencing",endpoint=="platinum",model_family=="xgboost_cox",landmark_days==180)
stopifnot(identical(levels(risk_half$data$group)[1:2],c("Bottom 50%","Top 50%")),
  identical(levels(risk_half$data$stratifier_label)[1],"XGBoost score"),
  setequal(half_rows$group,c("low score","high score")),all(half_rows$clock=="sequencing"),
  sum(half_rows$n)==sum(is.finite(seq_platinum$risk_score)))
fig5_half <- manuscript_federated_transfer_km(km_tables,probability=TRUE,extreme_percent=20L,
  probability_endpoints=TRUE,probability_half=TRUE)
stopifnot(all(vapply(fig5_half$km,function(p) setequal(as.character(p$data$stratum),c("Bottom 20%","Top 20%")),logical(1))),
  all(vapply(fig5_half$probability_panels,function(p) any(p$data$stratifier=="score_half") &&
    !any(p$data$stratifier=="score_extreme"),logical(1))),
  grepl("the top and bottom halves (above vs at or below the median)",paste(fig5_half$legend,collapse="\n"),fixed=TRUE),
  # Main Figure 5 f-h are back on Q1/Q5 (2026-12-16), matching the KM panels.
  grepl("bottom and top score quintiles (Q1 vs Q5)",manuscript_transfer_main_caption(),fixed=TRUE),
  !grepl("halves",manuscript_transfer_main_caption(),fixed=TRUE),
  inherits(try(manuscript_federated_transfer_km(km_tables,probability=TRUE,probability_endpoints=TRUE,
    probability_tertile=TRUE,probability_half=TRUE),silent=TRUE),"try-error"))
stopifnot(inherits(fig5_main$plot,"gtable"),length(fig5_main$spec$titles)==5,
  tail(fig5_main$spec$titles,1)=="5-year platinum probability",
  all(fig5_main$data$model_family=="xgboost_cox"),
  fig5_main$spec$row_heights[1]==MANUSCRIPT_TRANSFER_ROW_HEIGHTS[["single"]],
  identical(fig5_main$spec$layout[2,],rep(2:4,each=2)),all(fig5_main$spec$layout[3,]==5),
  grepl("e: Kaplan-Meier 5-year platinum probability",fig5_main$legend,fixed=TRUE),
  inherits(risk,"ggplot"),all(risk$data$endpoint=="platinum"),all(risk$data$clock=="sequencing"),
  setequal(unique(risk$data$stratifier),FEDERATED_TRANSFER_RISK_STRATIFIERS),
  setequal(as.character(risk$data$group),c(FEDERATED_TRANSFER_GRADIENT$score_decile$levels,
    "≤7","≥8","WT","≥1 MT")),
  identical(levels(risk$data$stratifier_label),c("XGBoost score","Gleason Score","TSG Status")),
  identical(risk$labels$y,"5-year platinum probability"),
  # 1 - KM swaps the interval: the event-free upper bound gives the lower probability bound.
  all(abs(risk$data$probability-(1-risk$data$event_free))<1e-12,na.rm=TRUE),
  all(abs(risk$data$probability_lo-(1-risk$data$hi))<1e-12,na.rm=TRUE),
  all(abs(risk$data$probability_hi-(1-risk$data$lo))<1e-12,na.rm=TRUE),
  all(risk$data$probability_lo<=risk$data$probability & risk$data$probability<=risk$data$probability_hi,na.rm=TRUE))
fig5_twenty <- manuscript_federated_transfer_no_dfci(transfer_metrics,NULL,km_tables,include=character(),
  model_families="xgboost_cox",probability=TRUE,extreme_percent=20L)
twenty <- manuscript_federated_transfer_km(km_tables,probability=TRUE,extreme_percent=20L)
score_twenty <- filter(twenty$gradient$data,stratifier=="score_extreme")
stopifnot(length(twenty$km)==3L,
  all(vapply(twenty$km,function(p) setequal(as.character(p$data$stratum),c("Bottom 20%","Top 20%")),logical(1))),
  setequal(as.character(score_twenty$group),c("Bottom 20%","Top 20%")),
  all(score_twenty$clock=="sequencing"),
  grepl("top vs bottom 20%",fig5_twenty$legend,fixed=TRUE),
  grepl("middle 60%",manuscript_transfer_xgboost_caption(20L),fixed=TRUE))
fig5_endpoints <- manuscript_federated_transfer_no_dfci(transfer_metrics,NULL,km_tables,include=character(),
  model_families="xgboost_cox",probability=TRUE,extreme_percent=20L,probability_endpoints=TRUE)
stopifnot(length(fig5_endpoints$panels)==7L,
  identical(fig5_endpoints$spec$layout[3,],rep(5:7,each=2)),
  all(vapply(fig5_endpoints$panels[5:7],function(p)
    p$theme$axis.text.x$angle==0 && p$theme$axis.text.y$angle==0,logical(1))),
  all(vapply(fig5_endpoints$panels[5:7],function(p)
    identical(levels(p$data$stratifier_label),c("XGBoost","Gleason","TSG")),logical(1))),
  identical(vapply(fig5_endpoints$panels[5:7],function(p) unique(p$data$endpoint),character(1)),
    names(FEDERATED_TRANSFER_ENDPOINTS)),
  all(vapply(fig5_endpoints$panels[5:7],function(p)
    setequal(unique(p$data$stratifier),c("score_extreme","gleason_group","trio_group")),logical(1))),
  grepl("(f–h)",manuscript_captions()$federated_05_transfer_no_dfci__top_bottom_20_all_endpoints,fixed=TRUE),
  !grepl("(e–g)",manuscript_captions()$federated_05_transfer_no_dfci__top_bottom_20_all_endpoints,fixed=TRUE))
wrong_clock <- km_tables; wrong_clock$gradient$clock <- "adt"
clock_error <- tryCatch(plot_federated_transfer_horizon_risk(wrong_clock,"xgboost_cox",180L),error=conditionMessage)
stopifnot(grepl("sequencing-landmark",clock_error,fixed=TRUE))
# Cox HRs: one row per endpoint x bundle x landmark x cohort x predictor, unpenalized and
# univariable; every predictor in a cohort cell is fit in the same patients and matches a direct coxph.
cox_hr <- federated_transfer_cox_hr(km_input)
all_hr_cohorts <- c(FEDERATED_TRANSFER_COX_HR_COHORTS,FEDERATED_TRANSFER_COX_HR_MAIN_COHORTS)
cohort_predictors <- lapply(all_hr_cohorts,`[[`,"predictors")
hr_cells <- 3L*2L  # endpoints x bundles at the fixture's single landmark
stopifnot(nrow(cox_hr)==hr_cells*sum(lengths(cohort_predictors)),
  !anyDuplicated(cox_hr[c("endpoint","bundle","landmark_days","cohort","predictor")]),
  identical(unique(cox_hr$cohort),names(all_hr_cohorts)),
  all(vapply(names(cohort_predictors),function(k) identical(unique(cox_hr$predictor[cox_hr$cohort==k]),cohort_predictors[[k]]),logical(1))),
  all(cox_hr$clock==ifelse(startsWith(cox_hr$cohort,"sequencing"),"sequencing","adt")),
  # Same patients for every predictor in a cohort cell.
  all((cox_hr %>% group_by(endpoint,bundle,landmark_days,cohort) %>% summarise(k=n_distinct(n,events),.groups="drop"))$k==1L),
  setequal(cox_hr$endpoint,names(FEDERATED_TRANSFER_ENDPOINTS)),
  all(abs(cox_hr$hazard_ratio-exp(cox_hr$log_hr))<1e-12),
  all(cox_hr$ci_lower<cox_hr$hazard_ratio & cox_hr$hazard_ratio<cox_hr$ci_upper),
  # The fixture's hazard rises with the score and Gleason >=8; the genes have no effect.
  all(cox_hr$hazard_ratio[cox_hr$predictor %in% c("score","gleason")]>1),
  all(cox_hr$p_value[cox_hr$predictor=="score"]<.05))
hr_one <- function(cohort,predictor) filter(cox_hr,endpoint=="platinum",model_family=="elastic_net_cox",
  cohort==!!cohort,predictor==!!predictor)
hr_direct <- function(data,f) survival::coxph(f,data=data)
cells <- list(
  adt=filter(km_input,clock=="adt",endpoint=="platinum",model_family=="elastic_net_cox"),
  adt_gleason=filter(km_input,clock=="adt",endpoint=="platinum",model_family=="elastic_net_cox",!is.na(GLEASON_SCORE)),
  sequencing=filter(km_input,clock=="sequencing",endpoint=="platinum",model_family=="elastic_net_cox"),
  sequencing_gleason=filter(km_input,clock=="sequencing",endpoint=="platinum",model_family=="elastic_net_cox",!is.na(GLEASON_SCORE)),
  # The ADT-anchored genes stand in for the trio columns in the direct fit.
  adt_sequenced=filter(km_input,clock=="adt",endpoint=="platinum",model_family=="elastic_net_cox",!is.na(ADT_TP53_ANY)) %>%
    mutate(TP53_ANY=ADT_TP53_ANY,RB1_ANY=ADT_RB1_ANY,PTEN_ANY=ADT_PTEN_ANY))
cells$adt_score <- cells$adt
cells$adt_gleason_available <- cells$adt_gleason
cells$sequencing_tsg <- cells$sequencing
formulas <- list(score=survival::Surv(duration_days,event)~as.vector(scale(risk_score)),
  # Gleason and TSG count are per SD (2026-12-17), like the score.
  gleason=survival::Surv(duration_days,event)~as.vector(scale(GLEASON_SCORE)),
  tp53=survival::Surv(duration_days,event)~I(TP53_ANY>0),rb1=survival::Surv(duration_days,event)~I(RB1_ANY>0),
  pten=survival::Surv(duration_days,event)~I(PTEN_ANY>0),
  tsg_count=survival::Surv(duration_days,event)~as.vector(scale((TP53_ANY>0)+(RB1_ANY>0)+(PTEN_ANY>0))))
# sd_score is the SD of the predictor that was standardized (log_hr / sd_score = log HR per raw unit).
raw_predictor <- list(score=function(z) z$risk_score,gleason=function(z) z$GLEASON_SCORE,
  tsg_count=function(z) (z$TP53_ANY>0)+(z$RB1_ANY>0)+(z$PTEN_ANY>0))
for(k in names(cohort_predictors)) for(x in cohort_predictors[[k]]) {
  row <- hr_one(k,x); fit <- hr_direct(cells[[k]],formulas[[x]])
  stopifnot(nrow(row)==1L,row$n==nrow(cells[[k]]),row$events==sum(cells[[k]]$event),
    abs(row$log_hr-unname(coef(fit)))<1e-8,abs(row$se-sqrt(vcov(fit)[1,1]))<1e-8,
    identical(row$unit,FEDERATED_TRANSFER_COX_HR_PREDICTORS[[x]]$type),
    identical(row$unit,if(x %in% names(raw_predictor)) "per SD" else "binary"),
    !x %in% names(raw_predictor) || abs(row$sd_score-stats::sd(raw_predictor[[x]](cells[[k]])))<1e-8)
}
# A table captured with Gleason per point / TSG count per gene is stale; score-only legacy tables are not.
stopifnot(federated_transfer_cox_hr_units_current(cox_hr),federated_transfer_cox_hr_units_current(NULL),
  !federated_transfer_cox_hr_units_current(mutate(cox_hr,unit=ifelse(predictor=="gleason","per point",unit))),
  !federated_transfer_cox_hr_units_current(mutate(cox_hr,unit=ifelse(predictor=="tsg_count","per gene",unit))),
  !federated_transfer_cox_hr_units_current(select(cox_hr,-unit)),
  federated_transfer_cox_hr_units_current(select(filter(cox_hr,predictor=="score"),-unit)),
  federated_transfer_cox_hr_units_current(select(filter(cox_hr,cohort=="adt",predictor=="score"),-predictor,-cohort)))
stopifnot(hr_one("adt_gleason","score")$n<hr_one("adt","score")$n,
  hr_one("sequencing_gleason","score")$n<hr_one("sequencing","score")$n,
  hr_one("adt_sequenced","score")$n==300L,is.numeric(km_input$ADT_TP53_ANY))
# Older exports without the ADT_* columns drop only the ADT-sequenced cohort.
hr_old <- federated_transfer_cox_hr(select(km_input,-starts_with("ADT_")))
stopifnot(identical(unique(hr_old$cohort),setdiff(names(all_hr_cohorts),"adt_sequenced")))
# Below the event floor the cell stays, with NA estimates labeled "Not estimable".
hr_none <- federated_transfer_cox_hr(mutate(km_input,event=0L))
hr_none_plot <- plot_federated_transfer_cox_hr(hr_none)
stopifnot(nrow(hr_none)==nrow(cox_hr),all(is.na(hr_none$hazard_ratio)),inherits(hr_none_plot,"ggplot"),
  all(startsWith(hr_none_plot$data$label,"Not estimable")),
  is.null(plot_federated_transfer_cox_hr(cox_hr,"no_such_model")))
# A gene group without events is not estimable.
no_tp53_events <- filter(km_input,!(clock=="sequencing" & TP53_ANY>0 & event==1L))
stopifnot(all(is.na(federated_transfer_cox_hr_cell(filter(no_tp53_events,clock=="sequencing",endpoint=="platinum",
  model_family=="elastic_net_cox") %>% mutate(tp53_mt=as.numeric(TP53_ANY>0)),"tp53_mt","binary")$hazard_ratio)))
# TSG count is one continuous 0-3 predictor; no variation is not estimable.
no_tsg_variation <- mutate(km_input,TP53_ANY=0, RB1_ANY=0, PTEN_ANY=0)
count_hr <- filter(federated_transfer_cox_hr(no_tsg_variation),predictor=="tsg_count")
stopifnot(nrow(count_hr)==hr_cells,all(is.na(count_hr$hazard_ratio)),all(count_hr$unit=="per SD"))
# The default panel uses full ADT score/Gleason cohorts and sequencing-clock TSG count.
hr_plot <- plot_federated_transfer_cox_hr(cox_hr)
stopifnot(all(hr_plot$data$model_family=="xgboost_cox"),setequal(hr_plot$data$cohort,names(FEDERATED_TRANSFER_COX_HR_MAIN_COHORTS)),
  all(hr_plot$data$clock==ifelse(hr_plot$data$predictor %in% c("score","gleason"),"adt","sequencing")),
  identical(levels(hr_plot$data$endpoint_label),unname(FEDERATED_TRANSFER_ENDPOINTS_SHORT)),
  identical(levels(hr_plot$data$predictor_label),
    unname(vapply(FEDERATED_TRANSFER_COX_HR_PREDICTORS[c("score","gleason","tsg_count")],`[[`,character(1),"label"))),
  identical(as.character(unique(hr_plot$data$landmark)),"Day 180"),
  all(grepl("\nP = ",hr_plot$data$label,fixed=TRUE)),
  identical(hr_plot$data$label[1],sprintf("%.2f (%.2f–%.2f)\nP = %.2g · %s/%s",hr_plot$data$hazard_ratio[1],
    hr_plot$data$ci_lower[1],hr_plot$data$ci_upper[1],hr_plot$data$p_value[1],
    scales::comma(hr_plot$data$n[1]),scales::comma(hr_plot$data$events[1]))))
# Figure 5b (compact): predictor labels sit midway between the Day 0 and Day 180 rows, not on Day 180.
compact_hr <- plot_federated_transfer_cox_hr(bind_rows(cox_hr,mutate(cox_hr,landmark_days=0)),compact=TRUE)
stopifnot(isTRUE(all.equal(compact_hr$theme$strip.text.y.left$vjust,(1.5+.25)/2.35)),
  identical(hr_plot$theme$strip.text.y.left$vjust,.5))
invisible(ggplotGrob(compact_hr))
# Missing gene status must not restrict score/Gleason, and missing Gleason must not
# restrict genes. Score/Gleason use all eligible ADT rows, including unsequenced patients.
missing_genes <- km_input
missing_genes$TP53_ANY[missing_genes$clock=="sequencing" & missing_genes$person_id %% 7L==0L] <- NA_real_
missing_hr <- plot_federated_transfer_cox_hr(federated_transfer_cox_hr(missing_genes))$data
missing_groups <- federated_transfer_km_groups(missing_genes)
for(endpoint in names(FEDERATED_TRANSFER_ENDPOINTS)) {
  z <- filter(missing_groups,clock=="sequencing",model_family=="xgboost_cox",endpoint==!!endpoint)
  a <- filter(missing_groups,clock=="adt",model_family=="xgboost_cox",endpoint==!!endpoint)
  h <- filter(missing_hr,endpoint==!!endpoint)
  stopifnot(h$n[h$predictor=="score"]==sum(is.finite(a$risk_score)),
    h$n[h$predictor=="gleason"]==sum(!is.na(a$gleason_group)),
    h$n[h$predictor=="tsg_count"]==sum(!is.na(z$trio_group)),
    h$n[h$predictor=="score"]>h$n[h$predictor=="gleason"],
    h$n[h$predictor=="score"]>h$n[h$predictor=="tsg_count"])
}
# Older score-only captures (no cohort/predictor columns, hazard_ratio_per_sd) still draw the
# score block, but cannot make the cohort supplement.
legacy <- filter(cox_hr,cohort=="adt",predictor=="score") %>% select(-predictor,-cohort) %>%
  rename(hazard_ratio_per_sd=hazard_ratio)
stopifnot(identical(levels(plot_federated_transfer_cox_hr(legacy)$data$predictor_label),
  FEDERATED_TRANSFER_COX_HR_PREDICTORS$score$label),
  is.null(manuscript_federated_transfer_cox_hr_cohorts(legacy)))
# Supplementary Figure 9: one stacked forest per cohort.
hr_supp <- manuscript_federated_transfer_cox_hr_cohorts(cox_hr)
stopifnot(inherits(hr_supp$plot,"gtable"),length(hr_supp$panels)==3L,
  identical(hr_supp$spec$key,"federated_05_transfer_no_dfci__cox_hr_cohorts"),
  identical(hr_supp$spec$titles,unname(vapply(FEDERATED_TRANSFER_COX_HR_COHORTS[c("adt","adt_gleason","sequencing")],`[[`,character(1),"title"))),
  identical(as.vector(hr_supp$spec$layout),1:3),
  identical(vapply(hr_supp$panels,function(p) nlevels(p$data$predictor_label),integer(1)),unname(lengths(cohort_predictors[c("adt","adt_gleason","sequencing")]))),
  all(diff(hr_supp$spec$row_heights[c(1,2,3)])>=0),abs(hr_supp$spec$height-sum(hr_supp$spec$row_heights))<1e-9,
  all(hr_supp$data$model_family=="xgboost_cox"),
  grepl("a: ADT landmark cohort (ADT clock); Score (per SD).",hr_supp$legend,fixed=TRUE),
  !grepl("d: Sequencing cohort with Gleason score (sequencing clock); Score (per SD), Gleason (per SD), TSG count (per SD).",
    hr_supp$legend,fixed=TRUE),
  !grepl("e: ADT landmark cohort sequenced before the landmark (ADT clock); Score (per SD), TSG count (per SD).",
    hr_supp$legend,fixed=TRUE),
  !any(c("tp53","rb1","pten") %in% unlist(lapply(FEDERATED_TRANSFER_COX_HR_COHORTS,`[[`,"predictors"))),
  FEDERATED_TRANSFER_COX_HR_MIN_EVENTS==1)
# One event is enough for a Cox cell (Supplementary Figure 9).
one_event <- filter(km_input,clock=="adt",endpoint=="platinum",model_family=="elastic_net_cox") %>%
  mutate(event=as.integer(seq_len(n())==which.max(risk_score)))
stopifnot(is.finite(federated_transfer_cox_hr_cell(one_event,"risk_score","per SD")$log_hr))
fig5_hr <- manuscript_federated_transfer_no_dfci(transfer_metrics,NULL,km_tables,include=character(),
  key="federated_05_transfer_no_dfci__top_bottom_20_all_endpoints",model_families="xgboost_cox",probability=TRUE,
  extreme_percent=20L,probability_endpoints=TRUE,cox_hr=cox_hr)
stopifnot(inherits(fig5_hr$plot,"gtable"),length(fig5_hr$panels)==8L,
  # 2026-12-16: KM row moved up to b-d, Cox HR forest down to e (above the f-h probabilities).
  identical(fig5_hr$spec$titles[-5],fig5_endpoints$spec$titles),fig5_hr$spec$titles[5]=="Cox hazard ratio",
  identical(fig5_hr$spec$layout[2,],rep(2:4,each=2)),all(fig5_hr$spec$layout[3,]==5L),
  identical(fig5_hr$spec$layout[4,],rep(6:8,each=2)),identical(fig5_hr$spec$km_panels,2:4),
  grepl("e: hazard ratios from unpenalized",fig5_hr$legend,fixed=TRUE),
  abs(fig5_hr$spec$height-fig5_endpoints$spec$height-MANUSCRIPT_TRANSFER_ROW_HEIGHTS[["hr"]])<1e-9,
  grepl("the transferred Federated XGBoost score per SD",fig5_hr$legend,fixed=TRUE),
  grepl("using three analysis sets: the full scored ADT cohort",fig5_hr$legend,fixed=TRUE),
  grepl("follow-up from sequencing report + landmark",fig5_hr$legend,fixed=TRUE),
  grepl("TSG count (0–3) per SD",fig5_hr$legend,fixed=TRUE),
  grepl("Gleason score per SD",fig5_hr$legend,fixed=TRUE),
  !grepl("per 1-point|per additional altered gene",fig5_hr$legend),
  grepl("b: Kaplan-Meier platinum-free survival",fig5_hr$legend,fixed=TRUE),
  grepl("f: Kaplan-Meier 5-year Platinum probability",fig5_hr$legend,fixed=TRUE),
  !grepl("hazard ratio",fig5_endpoints$legend,ignore.case=TRUE))
# Main Figure 5 endpoint subsets: endpoints limit panel a, km_endpoints limit the HR, KM and probability panels.
fig5_subset <- manuscript_federated_transfer_no_dfci(transfer_metrics,NULL,km_tables,include=character(),
  key="federated_05_transfer_no_dfci__top_bottom_20_all_endpoints",model_families="xgboost_cox",probability=TRUE,
  extreme_percent=20L,probability_endpoints=TRUE,cox_hr=cox_hr,
  endpoints=c("platinum","nepc","avpc"),km_endpoints=c("platinum","avpc"))
stopifnot(length(fig5_subset$panels)==6L,fig5_subset$spec$titles[4]=="Cox hazard ratio",
  !grepl("NEPC-free",fig5_subset$legend,fixed=TRUE),
  identical(length(manuscript_federated_transfer_km(km_tables,probability=TRUE,extreme_percent=20L,
    probability_endpoints=TRUE,endpoints="platinum")$plots),2L),
  identical(MANUSCRIPT_TRANSFER_KM_ENDPOINTS,c("platinum","nepc_t1_t2_t3","avpc")),
  all(MANUSCRIPT_TRANSFER_KM_ENDPOINTS %in% MANUSCRIPT_TRANSFER_AUC_ENDPOINTS),
  identical(MANUSCRIPT_TRANSFER_AUC_ENDPOINTS,c("platinum","nepc_t1","nepc_t1_t2","nepc_t1_t2_t3","avpc")))
# Checklist thresholds use supplied units or known canonical lab units.
checklist_labels <- federated_checklist_item_label(
  c("Prostate_specific_Ag__mean","Testosterone__last","age_at_anchor","Unknown__mean","RDW__mean"),
  rep(">=",5),c(2,50,70,1,15),c(NA,NA,NA,NA,"custom"))
stopifnot(endsWith(checklist_labels[1],"2 ng/mL"), endsWith(checklist_labels[2],"50 ng/dL"),
  endsWith(checklist_labels[3],"70 years"), endsWith(checklist_labels[4],"1"),
  endsWith(checklist_labels[5],"15 custom"))
# Figure 6: checklist card and rule accuracy above KM curves by checklist status.
checklist_dir <- tempfile("transfer-checklist-"); dir.create(checklist_dir)
set.seed(66)
checklist_patients <- tidyr::expand_grid(endpoint=c("PLATINUM","AVPC","NEPC"),person_id=seq_len(300)) %>%
  mutate(bundle="predictive_checklist_no_dfci",landmark_days=180,model_horizon_days=365,
    risk_score=rep(0:4,length.out=n()),flag=as.integer(risk_score>=2),
    duration_days=rexp(n(),.001*(1+flag)),event=rbinom(n(),1L,.4))
readr::write_csv(checklist_patients,file.path(checklist_dir,FEDERATED_CHECKLIST_PATIENTS_FILE))
readr::write_csv(tidyr::expand_grid(endpoint=names(FEDERATED_TRANSFER_ENDPOINTS),rule=names(FEDERATED_CHECKLIST_RULES)) %>%
  mutate(bundle="predictive_checklist_no_dfci",landmark_days=180,horizon_days=365,n_patients=400,n_events=30,
    n_positive=120,auc=.6,auc_lo=.52,auc_hi=.68,delta_auc_vs_checklist=if_else(rule=="checklist",0,-.02),
    delta_auc_lo=-.1,delta_auc_hi=.06),file.path(checklist_dir,FEDERATED_CHECKLIST_COMPARISON_FILE))
checklist_items <- tibble(landmark_days=180,horizon_days=365,config="both",position=1:5,
  display_item=paste("Lab item",1:5),M=2L,N=5L)
checklist_metrics <- tibble(landmark_days=180,horizon_days=365,config=c("both","baseline"),
  model=c("checklist","age_checklist"),status="ok",n=1200,n_cases=90,auc=c(.66,.55),auc_lower=c(.61,.5),
  auc_upper=c(.71,.6),brier=.07,sensitivity=.6,specificity=.7,ppv=.15,npv=.95)
real_load_federated_checklists <- load_federated_checklists
load_federated_checklists <- function(federated_path,variant) list(
  items=bind_rows(checklist_items,mutate(checklist_items,landmark_days=0,M=3L)),
  metrics=bind_rows(checklist_metrics,mutate(checklist_metrics,landmark_days=0)))
checklist_root <- tempfile("transfer-checklist-out-")
checklist_tables <- write_federated_checklist_tables(checklist_root,"unused",checklist_dir)
checklist_data <- setNames(file.path(checklist_root,FIGURE_SECTIONS[["transfer_checklists"]],"data",
  paste0(FEDERATED_CHECKLIST_TABLES,"__platinum.csv")),names(FEDERATED_CHECKLIST_TABLES))
stopifnot(all(file.exists(checklist_data)),
  !any(grepl("person_id",unlist(lapply(checklist_data,readLines,n=1L)),fixed=TRUE)),
  identical(as.integer(checklist_tables$items$position),1:5),all(checklist_tables$items$landmark_days==180),
  all(checklist_tables$items$horizon_days==365),all(checklist_tables$comparison$horizon_days==365),
  all(checklist_tables$summary$view=="checklist"),all(checklist_tables$summary$clock=="adt"),
  setequal(unique(checklist_tables$summary$endpoint),names(FEDERATED_TRANSFER_ENDPOINTS)),
  setequal(checklist_tables$summary$stratum,FEDERATED_CHECKLIST_GROUPS))
stopifnot(FEDERATED_CHECKLIST_FIGURE$landmark_days==180,
  FEDERATED_CHECKLIST_FIGURE$horizon_days==365,
  FEDERATED_FEATURE_SET_FIGURE$horizon_days==1825)
stale_patient <- tryCatch(validate_federated_checklist_cell(
  mutate(checklist_patients,model_horizon_days=1825),FEDERATED_CHECKLIST_FIGURE,
  "model_horizon_days","patients"),error=conditionMessage)
stale_comparison <- tryCatch(validate_federated_checklist_cell(
  mutate(checklist_tables$comparison,horizon_days=1825),FEDERATED_CHECKLIST_FIGURE,
  "horizon_days","comparison"),error=conditionMessage)
stopifnot(grepl("expected landmark 180 and horizon 365",stale_patient,fixed=TRUE),
  grepl("expected landmark 180 and horizon 365",stale_comparison,fixed=TRUE))
# Built from the sidecars, as manuscript_build does.
fig6 <- manuscript_federated_checklist(lapply(checklist_data,readr::read_csv,show_col_types=FALSE))
fig6_card <- federated_checklist_card_lines(checklist_tables$items,checklist_tables$metrics)
stopifnot(fig6$spec$key=="federated_06_checklist_no_dfci",inherits(fig6$plot,"gtable"),
  length(fig6$spec$titles)==5,fig6$spec$width==12.5,
  identical(fig6$spec$layout[1,],c(1,1,1,2,2,2)),identical(fig6$spec$layout[2,],rep(3:5,each=2L)),
  length(fig6$spec$row_heights)==2,fig6$spec$row_heights[2]==MANUSCRIPT_TRANSFER_ROW_HEIGHTS[["km"]],
  grepl("1-year platinum",fig6$legend,fixed=TRUE),grepl("1-year IPCW AUC",fig6$legend,fixed=TRUE),
  any(grepl("Flag when at least 2 of 5 items",fig6_card$text,fixed=TRUE)),
  sum(startsWith(fig6_card$text,"[ ] "))==5,
  grepl("positive at 2 of 5 items",fig6$legend,fixed=TRUE),
  grepl("Platinum Gleason ≥8 120, 0.60 (0.52-0.68), -0.02 (-0.10 to 0.06)",fig6$legend,fixed=TRUE),
  !grepl("Checklist positive 120, 0.60 (0.52-0.68),",fig6$legend,fixed=TRUE),
  grepl("c: Kaplan-Meier platinum-free survival",fig6$legend,fixed=TRUE),
  grepl("e: Kaplan-Meier NEPC-free survival",fig6$legend,fixed=TRUE))
# Checklist transfer supplement: one figure per landmark x horizon, cut from the checklist_grid/ tables.
grid_dir <- file.path(checklist_dir,FEDERATED_CHECKLIST_GRID_DIR); dir.create(grid_dir)
readr::write_csv(bind_rows(checklist_patients,mutate(checklist_patients,landmark_days=0,flag=as.integer(risk_score>=3))),
  file.path(grid_dir,FEDERATED_CHECKLIST_PATIENTS_FILE))
grid_comparison <- readr::read_csv(file.path(checklist_dir,FEDERATED_CHECKLIST_COMPARISON_FILE),show_col_types=FALSE)
readr::write_csv(bind_rows(grid_comparison,mutate(grid_comparison,landmark_days=0)),
  file.path(grid_dir,FEDERATED_CHECKLIST_COMPARISON_FILE))
grid_root <- tempfile("transfer-checklist-grid-")
suppressWarnings(write_federated_checklist_grid_tables(grid_root,"unused",checklist_dir))
grid_cell <- federated_checklist_cell(0L,365L)
grid_tables <- lapply(setNames(file.path(grid_root,FIGURE_SECTIONS[["transfer_checklists"]],"data",
  paste0(FEDERATED_CHECKLIST_TABLES,federated_checklist_cell_suffix(grid_cell),"__platinum.csv")),
  names(FEDERATED_CHECKLIST_TABLES)),readr::read_csv,show_col_types=FALSE)
grid_figure <- manuscript_federated_checklist(grid_tables,federated_checklist_grid_key(grid_cell),grid_cell)
stopifnot(length(list.files(file.path(grid_root,FIGURE_SECTIONS[["transfer_checklists"]],"data"),
    pattern="_lm[0-9]+_h[0-9]+__platinum[.]csv$"))==length(FEDERATED_CHECKLIST_TABLES)*2L,
  nrow(FEDERATED_CHECKLIST_GRID)==4L,
  grid_figure$spec$key=="federated_06_checklist_no_dfci__lm0_h365",
  all(grid_tables$summary$landmark_days==0),
  any(grepl("Flag when at least 3 of 5 items",federated_checklist_card_lines(grid_tables$items,grid_tables$metrics,grid_cell)$text,fixed=TRUE)),
  grepl("from the 0-day ADT landmark",grid_figure$legend,fixed=TRUE),
  identical(manuscript_checklist_caption(),manuscript_checklist_caption_text()),
  grepl("5-year platinum checklist from 0 days after ADT initiation",
    captions[["federated_06_checklist_no_dfci__lm0_h1825"]],fixed=TRUE),
  grepl("within 5 years",captions[["federated_06_checklist_no_dfci__lm0_h1825"]],fixed=TRUE),
  !grepl("180|1-year|1 year",captions[["federated_06_checklist_no_dfci__lm0_h1825"]]),
  identical(manuscript_folder("root","federated_06_checklist_no_dfci__lm0_h365"),
    manuscript_folder("root","federated_06_checklist_no_dfci")))
# manuscript_renders/: main and supplement (the checklist transfer grid was dropped 2026-12-03).
renders_plan <- manuscript_renders_plan()
selection_root <- file.path(tempdir(),"ADT_figures")
stopifnot(figure_selected_export(file.path(selection_root,sub("[.]pdf$","",renders_plan$source[1])),
    selection_root,renders_plan$source),
  !figure_selected_export(file.path(selection_root,"01_cohort","unrelated"),selection_root,renders_plan$source),
  figure_selected_export(file.path(selection_root,"01_cohort","unrelated"),selection_root,NULL))
expected_names <- c(
  "main/02_llm_phenotyping.pdf"="02_llm/manuscript/02_llm_nepc_avpc__lm0.pdf",
  "main/03_federated_lab_associations.pdf"="03_univariate/federated/manuscript/federated_03_univariable.pdf",
  "main/04_federated_predictions.pdf"="04_multivariate/federated/manuscript/federated_04_multivariable.pdf",
  "main/05_federated_transfer_to_DFCI.pdf"="05_transfer_survival/manuscript/federated_05_transfer_no_dfci__top_bottom_20_all_endpoints.pdf",
  "supplement/S1_cohort_overview.pdf"="01_cohort/manuscript/01_cohort_overview.pdf",
  "supplement/S2_llm_metastatic_vs_adt_intent.pdf"="03_univariate/cohort_sensitivity/adt_vs_llm__platinum__all__incl.pdf",
  "supplement/S3_cohort_sensitivity.pdf"="03_univariate/cohort_sensitivity/manuscript/03_cohort_sensitivity_supplement.pdf",
  "supplement/S4_checklist_supplement_platinum.pdf"="04_multivariate/federated/checklist_supplement__platinum.pdf",
  "supplement/S5_models_with_adjustment_terms.pdf"="04_multivariate/federated/manuscript/federated_04_multivariable__full_features.pdf",
  "supplement/S6_transfer_model_comparison.pdf"="05_transfer_survival/manuscript/federated_05_transfer_no_dfci__model_comparison.pdf")
stopifnot(!any(grepl("S6_full_transfer", renders_plan$target)),
  nrow(renders_plan)==4L+1L+4L+1L,!anyDuplicated(renders_plan$target),
  identical(unname(renders_plan$source[match(names(expected_names),renders_plan$target)]),unname(expected_names)),
  setequal(dirname(renders_plan$target),c("main","supplement")),
  !any(grepl("extension|guideline|cox_hr[.]pdf$",renders_plan$source)),
  !any(grepl("lm90",renders_plan$source,fixed=TRUE)),
  !any(grepl("__v2[.]pdf$", renders_plan$source)),
  sum(dirname(renders_plan$target)=="main")==4L,
  !any(grepl("^main/06_",renders_plan$target)),
  !any(grepl("__full_transfer|S7_full_checklist",c(renders_plan$source,renders_plan$target))),
  !any(grepl("S7_federated_checklist|S9_transfer_cox",renders_plan$target)),
  !any(grepl("federated_checklist_transfer|federated_06_checklist",renders_plan$target)),
  all(renders_plan$source %in% readLines("COMPASS/figures/retained_exports.txt")))
renders_root <- tempfile("renders-")
resolved <- vapply(renders_plan$source, function(source)
  figure_manuscript_destination(file.path(renders_root, "ADT_figures", sub("[.]pdf$", "", source)), renders_root), character(1))
expected <- file.path(renders_root, "ADT_figures", tools::file_path_sans_ext(renders_plan$target))
stopifnot(identical(unname(resolved), unname(expected)), !anyDuplicated(resolved))
stopifnot(!exists("manuscript_full_checklist_transfer"))
# The drawn items must be the rule that assigned the patient groups.
readr::write_csv(mutate(checklist_patients,flag=1L-flag),file.path(checklist_dir,FEDERATED_CHECKLIST_PATIENTS_FILE))
flag_error <- tryCatch(write_federated_checklist_tables(checklist_root,"unused",checklist_dir),error=conditionMessage)
stopifnot(grepl("2-of-5 checklist",flag_error,fixed=TRUE),
  is.null(suppressWarnings(write_federated_checklist_tables(checklist_root,"unused",tempfile()))))
load_federated_checklists <- real_load_federated_checklists
# Feature-set supplement: real files on the delivery layout, regular rows beside them.
fs_root <- tempfile("feature-set-"); dir.create(fs_root)
fs_fed <- file.path(fs_root,"cox_federated_univariate_adt.csv")
fs_put <- function(d,...) {
  path <- file.path(fs_root,...)
  dir.create(dirname(path),recursive=TRUE,showWarnings=FALSE)
  readr::write_csv(d,path)
}
fs_survival <- function(model,auc,n_test=1000) tidyr::expand_grid(landmark_days=c(0,180),config=c("both","baseline")) %>%
  mutate(analysis_label="adt",endpoint="platinum",model=model,cohort="all",test_mean_auc_t=auc,test_c_index=auc,
    n_test=n_test,n_events_test=40)
# Standalone pages land in 05_transfer_survival/km/ with aggregate (not patient-level) sidecars.
km_root <- tempfile("transfer-km-out-")
render_federated_transfer_km(km_root,km_dir,dpi=40,overwrite=TRUE)
km_out <- file.path(km_root,FIGURE_SECTIONS[["transfer"]],"km")
stopifnot(file.exists(file.path(km_out,c("transfer_km_score_decile_nepc_elasticnet_landmark180__platinum.pdf",
    "transfer_km_score_trio_avpc_xgboost_landmark180__platinum.pdf","transfer_km_grid_elasticnet_landmark180__platinum.pdf",
    "transfer_km_gradient_xgboost_landmark180__platinum.pdf"))),
  !any(grepl("^transfer_km_(hr|score_gleason)_",list.files(km_out))),
  file.exists(file.path(km_out,"data",paste0(FEDERATED_TRANSFER_KM_TABLES,"__platinum.csv"))),
  !any(grepl("person_id",unlist(lapply(file.path(km_out,"data",paste0(FEDERATED_TRANSFER_KM_TABLES,"__platinum.csv")),
    readLines,n=1L)),fixed=TRUE)))
missing_km <- tryCatch(load_federated_transfer_km(tempdir()),warning=identity)
stopifnot(inherits(missing_km,"warning"))
cat("Manuscript data fidelity, missing cells, audit notes and isolated styling passed.\n")

# w_avpc_adj variant: separate arm roots, the AVPC + adjacent transfer endpoint, and caption notes.
local({
  old <- options(compass.subtype_label_variant = "w_avpc_adj"); on.exit(options(old))
  stopifnot(identical(figure_arm_root("/F"), file.path("/F", "ADT_figures", "w_avpc_adj")),
            identical(figure_arm_data_root("/F"), file.path("/F", "ADT_figure_data", "w_avpc_adj")),
            identical(figure_arm_root("/F", "Desktop"), file.path("/F", "Desktop_figures")),
            identical(manuscript_transfer_endpoints(),
                      append(MANUSCRIPT_TRANSFER_AUC_ENDPOINTS, "avpc_or_adjacent", after = match("avpc", MANUSCRIPT_TRANSFER_AUC_ENDPOINTS))),
            "avpc_or_adjacent" %in% manuscript_transfer_endpoints(km = TRUE),
            grepl("w_avpc_adj", manuscript_captions()$federated_05_transfer_no_dfci__top_bottom_20_all_endpoints, fixed = TRUE))
  options(compass.subtype_label_variant = "default")
  stopifnot(identical(figure_arm_root("/F"), file.path("/F", "ADT_figures")),
            identical(manuscript_transfer_endpoints(), MANUSCRIPT_TRANSFER_AUC_ENDPOINTS),
            !grepl("w_avpc_adj", manuscript_captions()$federated_05_transfer_no_dfci__top_bottom_20_all_endpoints, fixed = TRUE))
})
cat("w_avpc_adj manuscript variant checks passed.\n")
