# Run from the repository root: Rscript tests/test_mean_auc_display.R
source("COMPASS/figures/COMPASS_generate_figures_pipeline.R")
source("COMPASS/figures/figure_workflow.R")
source("COMPASS/figures/ihc_validation.R")
source("COMPASS/figures/nepc_tier_specificity.R")

local({
  previous <- Sys.getenv("COMPASS_MEAN_AUC_DISPLAY",unset=NA_character_)
  on.exit(if(is.na(previous)) Sys.unsetenv("COMPASS_MEAN_AUC_DISPLAY") else
    Sys.setenv(COMPASS_MEAN_AUC_DISPLAY=previous))
  Sys.unsetenv("COMPASS_MEAN_AUC_DISPLAY")
  stopifnot(figure_mean_auc_display()=="ci")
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
  # Figure 4/S5 can suppress annotations without discarding exported estimates/CIs.
  unlabelled <- plot_model_discrimination(performance,"auc","Mean AUC(t)",
    FEDERATED_MODEL_COLORS,mean_auc_display="unlabelled")
  stopifnot(intervals(unlabelled)==0L,length(labels(unlabelled))==0L,
    identical(unlabelled$data$value,performance$auc),identical(unlabelled$data$lo,performance$auc_lo))
  # rhino_data_v3 CI columns reach the Figure 4/S5 error bars; bad intervals are rejected.
  v3 <- tibble(name="XGBoost Survival",landmark=c(0,180),auc=c(.7,.75),test_mean_auc_t=c(.7,.75),
    test_mean_auc_t_ci_lower=c(.6,.65),test_mean_auc_t_ci_upper=c(.8,.85))
  v3_plot <- plot_model_discrimination(v3,"auc","Mean AUC(t)",FEDERATED_MODEL_COLORS,mean_auc_display="ci")
  stopifnot(intervals(v3_plot)==1L,identical(v3_plot$data$lo,c(.6,.65)),identical(v3_plot$data$hi,c(.8,.85)),
    identical(federated_check_auc_ci(v3,"test")$test_mean_auc_t_ci_lower,c(.6,.65)),
    all(is.na(federated_check_auc_ci(v3[c("test_mean_auc_t")],"test")$test_mean_auc_t_ci_upper)),
    inherits(tryCatch(federated_check_auc_ci(mutate(v3,test_mean_auc_t_ci_upper=.5),"test"),
      error=identity),"error"))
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
    # Figure 6's two AUC CIs and hazard-ratio CIs are unaffected by the switch.
    map <- ihc_discrimination_panel(ihc,"ihc_any","a")$plot
    stopifnot(intervals(map)==2L,!"0.700" %in% labels(map))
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

  # Figures 4 and 5 (2026-12-16): in ci mode, values=TRUE prints each estimate (2 dp) above its CI top.
  Sys.setenv(COMPASS_MEAN_AUC_DISPLAY="ci")
  bars <- plot_federated_transfer_bars(prepared)
  fig4 <- plot_model_discrimination(performance,"auc","Mean AUC(t)",FEDERATED_MODEL_COLORS,values=TRUE)
  plain4 <- plot_model_discrimination(performance,"auc","Mean AUC(t)",FEDERATED_MODEL_COLORS)
  above <- function(p) {
    built <- ggplot2::ggplot_build(p)$data
    built[[which(vapply(built,function(x) "label" %in% names(x) && any(x$label %in% c("0.70","1.00")),logical(1)))[1]]]
  }
  stopifnot(intervals(bars)==1L,"0.70" %in% labels(bars),all(above(bars)$y==.8),
    all(c("0.70","1.00") %in% labels(fig4)),isTRUE(all.equal(sort(above(fig4)$y),c(.8,1))),
    !any(c("0.70","1.00") %in% labels(plain4)))
  missing_ci <- performance; missing_ci$auc_lo <- missing_ci$auc_hi <- NA_real_
  stopifnot("0.70\nCI unavailable" %in% labels(plot_model_discrimination(missing_ci,"auc","Mean AUC(t)",
    FEDERATED_MODEL_COLORS,values=TRUE)))
  invisible(figure_plot_grob(bars)); invisible(figure_plot_grob(fig4))

  # A fresh Rscript inherits shell variables too. Execute the actual entry
  # script's display configuration with the old values-mode environment.
  Sys.setenv(COMPASS_MEAN_AUC_DISPLAY="values")
  configuration <- new.env()
  for(expr in parse("COMPASS/figures/figure_run.R")) {
    if(!is.call(expr)) next
    if(identical(expr[[1]],as.name("<-")) && identical(expr[[2]],as.name("MEAN_AUC_DISPLAY")))
      eval(expr,configuration)
    if(identical(expr[[1]],as.name("Sys.setenv")) && "COMPASS_MEAN_AUC_DISPLAY" %in% names(expr)) {
      eval(expr,configuration)
      break
    }
  }
  stopifnot(figure_mean_auc_ci())
  fig5 <- manuscript_federated_transfer_no_dfci(metrics,include=character(),model_families="xgboost_cox")
  s6 <- manuscript_federated_transfer_no_dfci(metrics,include=character(),key="federated_05_transfer_no_dfci__no_d")
  tier_data <- do.call(rbind,lapply(names(NEPC_TIER_SHOWN),function(outcome)
    transform(validation,outcome=outcome,p_wald=.01)))
  s8 <- nepc_tier_panels(list(summary=tier_data,auc=tier_data))[[2]]$plot
  for(p in list(fig5$panels[[1]],s6$panels[[1]],s8)) {
    ci <- which(vapply(p$layers,function(layer) inherits(layer$geom,"GeomErrorbar"),logical(1)))
    stopifnot(length(ci)==1L,!"0.700" %in% labels(p))
    built <- ggplot2::ggplot_build(p)$data[[ci]]
    bounds <- if(isTRUE(built$flipped_aes[1])) c("xmin","xmax") else c("ymin","ymax")
    stopifnot(nrow(built)>0,all(is.finite(as.matrix(built[bounds]))),
      all(built[[bounds[2]]]>built[[bounds[1]]]))
    invisible(figure_plot_grob(p))
  }
})
cat("Mean AUC(t) display modes passed.\n")
