# Synthetic end-to-end Supplementary Figure S10 (models with adjustment terms vs the primary refits without):
#   Rscript tests/test_adjustment_terms_figure.R
local({
  root <- tempfile("adjustment-terms-",tmpdir=Sys.getenv("COMPASS_TEST_OUTPUT_ROOT",tempdir()))
  dir.create(root)
  if(Sys.getenv("COMPASS_TEST_KEEP_OUTPUT")=="1") message("Synthetic S10: ",root)
  else on.exit(unlink(root,recursive=TRUE))
  input <- file.path(root,"adjustment_terms"); dir.create(input)
  families <- c("elastic_net_cox","xgboost_cox")
  # Federated held-out metrics, as adj.heldout_metrics writes them: every pool x family x adjustment x landmark x config,
  # the with-Dana-Farber elastic-net refit not yet delivered (empty placeholder), the regular-model rows written as Python booleans.
  h <- expand.grid(config=c("both","baseline"),landmark_days=c(0,180),adjustment=c("with","without"),
    model_family=families,pool=c("w_DFCI","no_DFCI"),stringsAsFactors=FALSE)[,5:1]
  h$delivered <- ifelse(h$pool=="w_DFCI" & h$model_family=="elastic_net_cox" & h$adjustment=="without","False","True")
  live <- h$delivered=="True"
  h$n_test <- ifelse(live,ifelse(h$pool=="w_DFCI",4429,3258)-h$landmark_days,NA)
  h$n_events_test <- ifelse(live,ifelse(h$pool=="w_DFCI",133,87),NA)
  h$test_mean_auc_t <- ifelse(live,ifelse(h$config=="baseline",.62,ifelse(h$adjustment=="with",.82,.80)),NA)
  h$test_mean_auc_t_ci_lower <- h$test_mean_auc_t-.05; h$test_mean_auc_t_ci_upper <- h$test_mean_auc_t+.05
  h$test_bootstrap_samples <- ifelse(live,1000,NA); h$source <- "x.csv"
  # DFCI transfer of the no-Dana-Farber models; nepc_t1 is in the export but never drawn.
  t <- expand.grid(config=c("both","baseline"),landmark_days=c(0,180),endpoint=c("platinum","nepc_t1_t2_t3","avpc","nepc_t1"),
    adjustment=c("with","without"),model_family=families,stringsAsFactors=FALSE)[,5:1]
  t$bundle <- paste0(ifelse(t$model_family=="xgboost_cox","xgboost","cox"),ifelse(t$adjustment=="without","_wo_adjustment_terms",""))
  t$n_patients <- 2287-t$landmark_days; t$n_events <- ifelse(t$endpoint=="avpc",12,60)
  t$mean_auc <- ifelse(t$config=="baseline",.55,ifelse(t$adjustment=="with",.74,.71))
  t$mean_auc_lo <- t$mean_auc-.06; t$mean_auc_hi <- t$mean_auc+.06
  # One inestimable cell (drawn n/e, kept in both adjustment rows).
  low <- t$endpoint=="avpc" & t$landmark_days==180 & t$model_family=="elastic_net_cox"
  t[low,c("mean_auc","mean_auc_lo","mean_auc_hi")] <- NA
  d <- unique(t[t$config=="both" & t$endpoint!="nepc_t1",c("model_family","endpoint","landmark_days","n_patients","n_events")])
  key <- function(x) paste(x$model_family,x$endpoint,x$landmark_days)
  both <- t[t$config=="both",]
  d$mean_auc_with <- both$mean_auc[both$adjustment=="with"][match(key(d),key(both[both$adjustment=="with",]))]
  d$mean_auc_without <- both$mean_auc[both$adjustment=="without"][match(key(d),key(both[both$adjustment=="without",]))]
  d$delta_auc <- d$mean_auc_without-d$mean_auc_with; d$delta_auc_lo <- d$delta_auc-.03; d$delta_auc_hi <- d$delta_auc+.03
  d$n_bootstrap_valid <- 200
  tables <- list(federated_heldout_metrics=h,transfer_metrics=t,transfer_paired_delta=d)
  publish <- function(set=tables) {
    for(name in names(set)) write.csv(set[[name]],file.path(input,paste0(name,".csv")),row.names=FALSE,na="")
    paths <- file.path(input,paste0(names(set),".csv"))
    jsonlite::write_json(list(schema_version=1L,status="complete",figure="S10_models_with_adjustment_terms",primary="without",
      landmarks=c(0,180),config="both",endpoints=c("platinum","nepc_t1_t2_t3","avpc"),n_bootstrap=200L,seed=0L,
      federated_n_bootstrap=1000L,not_delivered="w_DFCI/elastic_net_cox",
      files=data.frame(name=basename(paths),md5=unname(tools::md5sum(paths)))),
      file.path(input,"figure_manifest.json"),auto_unbox=TRUE)
  }
  publish()
  Sys.setenv(COMPASS_DATA_ROOT=file.path(root,"data"),COMPASS_FIGURE_DATA_ROOT=file.path(root,"cache"),
    COMPASS_FIG_ROOT=file.path(root,"exports"),COMPASS_MANUSCRIPT_FIG_ROOT=file.path(root,"figures"),
    COMPASS_ADJUSTMENT_TERMS_ROOT=input,COMPASS_FIGURE_GROUPS="adjustment_terms")
  entry <- function(name,success=TRUE) {
    log <- file.path(root,paste0(name,".log"))
    status <- suppressWarnings(system2(file.path(R.home("bin"),"Rscript"),
      file.path("COMPASS/notebooks/figures",paste0(name,".R")),stdout=log,stderr=log))
    if(success && status!=0) stop(paste(readLines(log),collapse="\n"))
    if(!success) stopifnot(status!=0)
  }
  entry("final_figure_data_prep")
  prepared <- readRDS(file.path(root,"cache","adjustment_terms","prepared.rds"))
  p <- prepared$tables
  stopifnot(identical(names(p),c("federated_heldout","transfer","paired_delta")),
    nrow(p$federated_heldout)==16L,is.logical(p$federated_heldout$delivered),sum(!p$federated_heldout$delivered)==2L,
    nrow(p$transfer)==24L,!"nepc_t1" %in% p$transfer$endpoint,nrow(prepared$source_tables$transfer_metrics)==nrow(t),
    nrow(p$paired_delta)==12L,
    identical(unique(p$transfer$endpoint),c("platinum","nepc_t1_t2_t3","avpc")))
  source("COMPASS/figures/figure_typography.R"); source("COMPASS/figures/reviewer_supplements.R")
  panels <- adjustment_terms_panels(p)
  a <- ggplot2::layer_data(panels$federated,3); b <- ggplot2::layer_data(panels$transfer,3)
  labels <- ggplot2::layer_data(panels$federated,length(panels$federated$layers))
  caption <- paste(adjustment_terms_caption(prepared$manifest),collapse=" ")
  stopifnot(identical(c(panels$federated$labels$tag,panels$transfer$labels$tag),c("a","b")),
    sum(a$label=="Not yet\navailable")==2L,sum(b$label=="n/e")==2L,
    # Mean AUC(t) printed above each estimable bar: 14 federated (16 less 2 undelivered).
    sum(nzchar(labels$label))==14L,"0.82" %in% labels$label,"0.80" %in% labels$label,
    grepl("^Supplementary Figure S10\\. Federated elastic-net Cox and XGBoost models with adjustment terms at inference\\.",caption),
    grepl("The primary elastic-net Cox and XGBoost models",caption,fixed=TRUE),
    grepl("Blue bars repeat the primary models",caption,fixed=TRUE),
    # The primary (without) is the first level: left bar, first legend key, blue.
    identical(names(ADJUSTMENT_LEVELS),c("without","with")),
    identical(unname(ADJUSTMENT_COLORS[ADJUSTMENT_LEVELS[["without"]]]),"#0072B2"),
    identical(levels(panels$federated$data$adjustment_label),unname(ADJUSTMENT_LEVELS)),
    grepl("Not yet available (empty placeholder until delivered): the elastic-net Cox refit trained with Dana-Farber.",
      caption,fixed=TRUE),
    grepl("1000 patient bootstrap draws stratified by site",caption,fixed=TRUE),
    grepl("200 patient bootstrap draws stratified by event status",caption,fixed=TRUE))
  stopifnot(file.rename(input,paste0(input,".hidden")))
  # The pre-2026-12-16 S10 (refits without adjustment terms) is archived after the renamed figure publishes.
  old_pdf <- file.path(root,"figures","supplement","S10_models_without_adjustment_terms.pdf")
  old_bundle <- file.path(root,"figures","manuscript_data","supplement","S10_models_without_adjustment_terms")
  dir.create(old_bundle,recursive=TRUE); writeLines("old",file.path(old_bundle,"caption.txt")); writeLines("old",old_pdf)
  entry("run_figure_render")
  pdf <- file.path(root,"figures","supplement","S10_models_with_adjustment_terms.pdf")
  bundle <- file.path(root,"figures","manuscript_data","supplement","S10_models_with_adjustment_terms")
  stopifnot(!file.exists(old_pdf),!dir.exists(old_bundle),
    length(list.files(file.path(root,"cache","adjustment_terms","previous_exports"),
      pattern="S10_models_without_adjustment_terms[.]pdf$",recursive=TRUE))==1L)
  stopifnot(file.info(pdf)$size>1000,file.exists(file.path(bundle,"caption.txt")),
    file.exists(file.path(root,"figures_data","supplement","adjustment_terms",
      c("federated_heldout.csv","transfer.csv","paired_delta.csv","caption.txt","provenance.json"))),
    !length(list.files(file.path(root,"figures","supplement"),pattern="[.](csv|txt|json|md)$")))
  stopifnot(file.rename(paste0(input,".hidden"),input))
  # Incomplete, inconsistent or changed exports are refused.
  bad <- tables; bad$federated_heldout_metrics <- h[-1,]; publish(bad); entry("final_figure_data_prep",success=FALSE)
  bad <- tables; bad$transfer_metrics$n_events[1] <- bad$transfer_metrics$n_patients[1]+1
  publish(bad); entry("final_figure_data_prep",success=FALSE)
  bad <- tables; i <- which(t$adjustment=="without" & t$config=="both")[1]; bad$transfer_metrics$n_patients[i] <- 10
  publish(bad); entry("final_figure_data_prep",success=FALSE)
  bad <- tables; bad$transfer_paired_delta$mean_auc_with[1] <- .5; publish(bad); entry("final_figure_data_prep",success=FALSE)
  bad <- tables; bad$federated_heldout_metrics$test_mean_auc_t[!live][1] <- .7; publish(bad); entry("final_figure_data_prep",success=FALSE)
  bad <- tables; j <- which(h$pool=="no_DFCI" & h$adjustment=="without" & h$config=="both")[1]
  bad$federated_heldout_metrics$n_test[j] <- 10; publish(bad); entry("final_figure_data_prep",success=FALSE)
  publish(); write("",file.path(input,"transfer_metrics.csv"),append=TRUE); entry("final_figure_data_prep",success=FALSE)
  publish(); entry("final_figure_data_prep")
  message("S10 adjustment-terms workflow passed")
})
