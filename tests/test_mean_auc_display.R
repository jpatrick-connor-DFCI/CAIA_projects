# Run from the repository root: Rscript tests/test_mean_auc_display.R
source("COMPASS/figures/COMPASS_generate_figures_pipeline.R")
source("COMPASS/figures/figure_workflow.R")
source("COMPASS/figures/ihc_validation.R")

local({
  previous <- Sys.getenv("COMPASS_MEAN_AUC_DISPLAY",unset=NA_character_)
  on.exit(if(is.na(previous)) Sys.unsetenv("COMPASS_MEAN_AUC_DISPLAY") else
    Sys.setenv(COMPASS_MEAN_AUC_DISPLAY=previous))
  Sys.unsetenv("COMPASS_MEAN_AUC_DISPLAY")
  stopifnot(figure_mean_auc_display()=="values")
  Sys.setenv(COMPASS_MEAN_AUC_DISPLAY="invalid")
  stopifnot(inherits(tryCatch(figure_mean_auc_display(),error=identity),"error"))

  metrics <- tidyr::expand_grid(endpoint=c("platinum","avpc","nepc"),landmark_days=c(0,180)) %>%
    mutate(bundle="xgb",model_family="xgboost_cox",config="both",n_patients=1000,n_events=30,
      mean_auc=.7,mean_auc_lo=.6,mean_auc_hi=.8)
  prepared <- prepare_federated_transfer(metrics)
  clinical <- metrics %>% mutate(subpopulation="gleason",model="transferred_labs")
  clinical <- prepare_federated_transfer_clinical(clinical,"gleason")
  performance <- tibble(name="XGBoost Survival",landmark=c(0,180),auc=c(.7,1),
    auc_lo=c(.6,.9),auc_hi=c(.8,1))
  validation <- data.frame(outcome="test",landmark_days=c(0,180),n=100,events=10,
    mean_auc=.7,mean_auc_lo=.6,mean_auc_hi=.8,hr_per_sd=1.5,hr_lo=1.1,hr_hi=2)
  ihc <- data.frame(outcome="ihc_any",landmark_days=c(0,180),
    landmark=factor(c("Day 0","Day 180")),plottable=TRUE,
    auc_raw_score=.65,auc_raw_score_lo=.55,auc_raw_score_hi=.75,
    mean_auc=.7,mean_auc_lo=.6,mean_auc_hi=.8)
  intervals <- function(p) sum(vapply(p$layers,function(layer)
    inherits(layer$geom,"GeomErrorbar") || inherits(layer$geom,"GeomLinerange"),logical(1)))
  labels <- function(p) unlist(lapply(ggplot2::ggplot_build(p)$data,function(layer) layer$label))
  for(mode in c("values","ci")) {
    Sys.setenv(COMPASS_MEAN_AUC_DISPLAY=mode)
    plots <- list(
      plot_federated_transfer_bars(prepared),
      plot_federated_transfer(prepared,NULL),
      plot_federated_transfer_clinical(clinical,NULL),
      plot_federated_transfer_intervals(prepared),
      plot_federated_transfer_intervals(clinical,clinical=TRUE),
      plot_model_discrimination(performance,"auc","Mean AUC(t)",FEDERATED_MODEL_COLORS),
      figure_validation_panel(validation,c(test="Test"),"mean_auc","mean_auc_lo","mean_auc_hi",
        "Validation","Mean AUC(t)")$plot)
    for(p in plots) {
      stopifnot(intervals(p)==as.integer(mode=="ci"),all(p$data$value %in% c(.7,1)))
      text <- labels(p)
      stopifnot(if(mode=="values") "0.700" %in% text else !"0.700" %in% text)
      invisible(figure_plot_grob(p))
    }
    # The global mode reaches manuscript panel a and leaves the source CIs intact.
    figure <- manuscript_federated_transfer_no_dfci(metrics,include=character(),model_families="xgboost_cox")
    stopifnot(intervals(figure$panels[[1]])==as.integer(mode=="ci"),all(figure$data$mean_auc_lo==.6))
    # Binary AUC and hazard-ratio CIs are unaffected by the mean AUC(t) switch.
    map <- ihc_discrimination_panel(ihc,"ihc_any","a")$plot
    stopifnot(intervals(map)==1L+as.integer(mode=="ci"))
    invisible(figure_plot_grob(map))
    hr <- figure_validation_panel(validation,c(test="Test"),"hr_per_sd","hr_lo","hr_hi",
      "HR","HR",log_scale=TRUE)$plot
    stopifnot(intervals(hr)==1L)
    # Point-only exports cannot manufacture uncertainty, and missing estimates
    # must never become zero-valued labels.
    missing <- performance
    missing$auc_lo <- missing$auc_hi <- NA_real_; missing$auc[2] <- NA_real_
    p <- plot_model_discrimination(missing,"auc","Mean AUC(t)",FEDERATED_MODEL_COLORS)
    text <- labels(p)
    stopifnot(!any(text %in% c("NA","NaN","0.000")),
      if(mode=="ci") "CI unavailable" %in% text else "0.700" %in% text)
  }
})
cat("Mean AUC(t) display modes passed.\n")
