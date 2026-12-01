# Rscript tests/test_ihc_figures.R — synthetic end-to-end notebook-11 figure contract.
local({
  root <- tempfile("ihc-figures-",tmpdir=Sys.getenv("COMPASS_TEST_OUTPUT_ROOT",tempdir()))
  dir.create(root)
  if(Sys.getenv("COMPASS_TEST_KEEP_OUTPUT")=="1") message("SYNTHETIC figure outputs: ",root)
  else on.exit(unlink(root,recursive=TRUE))
  input <- file.path(root,"data","ihc_extraction","lr")
  dir.create(input,recursive=TRUE)
  keys <- expand.grid(cohort="all",landmark_days=c(0,180),
    outcome=c("ihc_any","ne_marker_pos","ne_pos_ar_neg","ne_marker_pos_wo_ne_pos_ar_neg","ar_marker_neg"),stringsAsFactors=FALSE)
  binary <- keys
  binary$n <- 800L; binary$events <- rep(c(70,50),5)
  binary$auc <- .67; binary$auc_lo <- .58; binary$auc_hi <- .75
  binary$auc_raw_score <- .72; binary$auc_raw_score_lo <- .63; binary$auc_raw_score_hi <- .8
  binary$note <- ""
  binary[1,c("auc_raw_score","auc_raw_score_lo","auc_raw_score_hi")] <- NA
  binary$note[1] <- "synthetic single-class population"
  summary <- keys
  summary$n <- 710L; summary$events <- 40L
  summary$hr_per_sd <- 1.5; summary$hr_lo <- 1.1; summary$hr_hi <- 2.05
  summary$p_wald <- .012; summary$cox_converged <- TRUE; summary$cox_note <- ""
  summary$raw_c <- .68
  # Figure 6 draws all five outcomes; AR marker-negative gets a null HR.
  summary[summary$outcome=="ar_marker_neg",c("hr_per_sd","hr_lo","hr_hi")] <- list(.95,.61,1.48)
  summary$p_wald[summary$outcome=="ar_marker_neg"] <- .7
  summary[summary$outcome=="ne_marker_pos" & summary$landmark_days==180,c("hr_per_sd","hr_lo","hr_hi","p_wald")] <- list(1.1,.8,1.5,.4)
  summary[2,c("hr_per_sd","hr_lo","hr_hi","p_wald")] <- NA
  summary$cox_converged[2] <- FALSE; summary$cox_note[2] <- "synthetic failed fit"
  auc <- merge(keys,data.frame(horizon_days=c(365,730,1095,1825)))
  auc$n <- 710L; auc$n_cases <- 20L; auc$n_controls <- 300L
  auc$raw_auc <- .70+.02*auc$horizon_days/365
  auc$raw_auc_lo <- auc$raw_auc-.1; auc$raw_auc_hi <- auc$raw_auc+.08; auc$note <- ""
  missing <- auc$outcome=="ar_marker_neg" & auc$horizon_days==1095 & auc$landmark_days==0
  auc[missing,c("raw_auc","raw_auc_lo","raw_auc_hi")] <- NA
  auc$note[missing] <- "unsupported synthetic horizon"
  auc[auc$outcome=="ne_marker_pos" & auc$horizon_days==1825,c("raw_auc_lo","raw_auc_hi")] <- NA
  counts <- summary[,c(names(keys),"n","events")]
  mean_auc <- counts
  mean_auc$mean_auc <- .69; mean_auc$mean_auc_lo <- .6; mean_auc$mean_auc_hi <- .77
  mean_auc$auc_bootstrap_valid <- 200L; mean_auc$n_auc_horizons_requested <- 25L
  mean_auc$n_auc_horizons_valid <- 25L; mean_auc$auc_start_days <- 90; mean_auc$auc_end_days <- 2400
  mean_auc$note <- ""
  thin <- mean_auc$outcome=="ne_marker_pos" & mean_auc$landmark_days==0
  mean_auc[thin,c("mean_auc","mean_auc_lo","mean_auc_hi")] <- NA
  mean_auc$n_auc_horizons_valid[thin] <- 0L; mean_auc$note[thin] <- "no estimable AUC(t) horizon"
  tables <- list(lr_models=binary,tte_summary=summary,tte_auc=auc,tte_mean_auc=mean_auc,tte_counts=counts)
  schema <- 2L
  settings <- list(cohorts="all",landmarks=c(0,180),min_events=1L,n_bootstrap=200L,seed=0L,
    ne_pos_ar_neg_rule="NEPC_ihc only (strict)",population="every scored patient",alpha=.05,oncopanel_only=FALSE)
  publish <- function() {
    for(name in names(tables)) write.csv(tables[[name]],file.path(input,paste0(name,".csv")),row.names=FALSE,na="")
    for(name in c("run_meta","tte_meta")) jsonlite::write_json(settings,file.path(input,paste0(name,".json")),auto_unbox=TRUE)
    paths <- file.path(input,c(paste0(names(tables),".csv"),"run_meta.json","tte_meta.json"))
    jsonlite::write_json(list(schema_version=schema,status="complete",
      files=data.frame(name=basename(paths),md5=unname(tools::md5sum(paths)))),
      file.path(input,"figure_manifest.json"),auto_unbox=TRUE)
  }
  publish()
  writeLines("person_id,score\n12345,2",file.path(input,"lr_oof_predictions.csv"))
  Sys.setenv(COMPASS_DATA_ROOT=file.path(root,"data"),COMPASS_FIG_ROOT=file.path(root,"exports"),
    COMPASS_FIGURE_DATA_ROOT=file.path(root,"cache"),COMPASS_MANUSCRIPT_FIG_ROOT=file.path(root,"figures"),
    COMPASS_IHC_LR_ROOT=input,COMPASS_FIGURE_GROUPS="ihc_validation")
  entry <- function(name,success=TRUE) {
    log <- file.path(root,paste0(name,".log"))
    status <- suppressWarnings(system2(file.path(R.home("bin"),"Rscript"),
      file.path("COMPASS/notebooks/figures",paste0(name,".R")),stdout=log,stderr=log))
    if(success && status!=0) stop(paste(readLines(log),collapse="\n"))
    if(!success) stopifnot(status!=0)
    invisible(readLines(log))
  }
  entry("final_figure_data_prep")
  stopifnot(!dir.exists(file.path(root,"figures")))
  prepared <- readRDS(file.path(root,"cache","ihc_validation","prepared.rds"))
  # Figure 6 keeps all five outcomes at days 0 and 180; year-by-year AUC(t) is not carried.
  stopifnot(identical(sort(names(prepared$tables)),sort(c("lr_models","tte_summary","tte_mean_auc","tte_counts"))),
    all(vapply(prepared$tables,nrow,integer(1))==10L),
    all(vapply(prepared$tables,function(d) setequal(d$outcome,unique(keys$outcome)),logical(1))),
    !"raw_c" %in% names(prepared$tables$tte_summary),
    # Panel a plots the raw risk-score AUC; out-of-fold LR AUC is not carried into the figure.
    !any(c("auc","auc_lo","auc_hi","n_failed_folds") %in% names(prepared$tables$lr_models)),
    anyNA(prepared$tables$lr_models$auc_raw_score),any(prepared$tables$tte_summary$p_wald>.05,na.rm=TRUE),
    anyNA(prepared$tables$tte_mean_auc$mean_auc),
    all(prepared$tables$lr_models$n==800),all(prepared$tables$tte_summary$n==710),
    all(prepared$tables$tte_mean_auc$n==710))
  # Rendering must work with only the prepared snapshot, no clinical/notebook inputs.
  stopifnot(file.rename(input,paste0(input,".hidden")))
  entry("run_figure_render")
  files <- list.files(file.path(root,"figures"),pattern="[.]pdf$",recursive=TRUE,full.names=TRUE)
  stopifnot(length(files)==1,all(file.info(files)$size>1000),
    any(grepl("main/06_ihc_validation.pdf",files,fixed=TRUE)),
    !any(grepl("ihc_lm0_180",files,fixed=TRUE)),
    !dir.exists(file.path(root,"figures","supplement","ihc_validation")))
  before <- file.info(files)$mtime
  entry("run_figure_render")
  stopifnot(identical(before,file.info(files)$mtime))
  writeLines("broken",files[1]); entry("run_figure_render")
  stopifnot(file.info(files[1])$size>1000)
  for(part in "main") {
    output <- file.path(root,"figures",part,"ihc_validation","data")
    d <- read.csv(file.path(output,"tte_mean_auc.csv"))
    stopifnot(setequal(d$landmark_days,c(0,180)),setequal(d$outcome,unique(keys$outcome)),
      !file.exists(file.path(output,"tte_auc.csv")),
      !any(grepl("person_id|raw_c",readLines(file.path(output,"tte_summary.csv")),fixed=FALSE)),
      # The caption defines every plotted outcome and no longer lists any as analysed-but-not-shown.
      any(grepl("^Outcomes.*AR marker-negative",readLines(file.path(output,"caption.txt")))),
      !any(grepl("not shown",readLines(file.path(output,"caption.txt")),fixed=TRUE)))
  }
  stopifnot(file.rename(paste0(input,".hidden"),input))
  write("",file.path(input,"lr_models.csv"),append=TRUE)
  entry("final_figure_data_prep",success=FALSE)
  publish()
  tables$lr_models <- rbind(binary,binary[1,])
  publish(); entry("final_figure_data_prep",success=FALSE)
  tables$lr_models <- binary[-1,]
  publish(); entry("final_figure_data_prep",success=FALSE)
  tables$lr_models <- binary
  tables$tte_counts$n[1] <- 999
  publish(); entry("final_figure_data_prep",success=FALSE)
  tables$tte_counts <- counts
  # The mean AUC(t) population must be the Cox population.
  tables$tte_mean_auc$events[1] <- 41L
  publish(); entry("final_figure_data_prep",success=FALSE)
  tables$tte_mean_auc <- mean_auc
  # Exports from before the mean AUC(t) column are stale.
  schema <- 1L; publish(); entry("final_figure_data_prep",success=FALSE)
  schema <- 2L; publish()
  # Inspect layers: one facet per outcome, landmarks on x; missing estimates are labeled, never zeros.
  source("COMPASS/figures/figure_typography.R")
  source("COMPASS/figures/ihc_validation.R")
  p <- ihc_bar_panel(prepared$tables$lr_models,"auc_raw_score","a","Risk-score AUC (95% CI)")
  stopifnot(identical(levels(p$data$outcome_label),unname(IHC_FIGURE_OUTCOMES)),length(IHC_FIGURE_OUTCOMES)==5L,
    identical(levels(p$data$landmark),c("Day 0","Day 180")),
    sum(is.na(p$data$value))==1,!any(p$data$value==0,na.rm=TRUE),
    sum(startsWith(p$data$label,"Not estimable"))==1,is.null(p$labels$subtitle))
  p <- ihc_bar_panel(prepared$tables$tte_mean_auc,"mean_auc","c","Mean AUC(t) (95% CI)")
  stopifnot(sum(is.na(p$data$value))==1,sum(startsWith(p$data$label,"Not estimable"))==1)
  p <- ihc_hr_panel(prepared$tables)
  stopifnot(nrow(p$data)==10L,setequal(as.character(p$data$landmark),c("Day 0","Day 180")),
    sum(startsWith(p$data$label,"Not estimable"))==1,any(grepl("P = 0.4",p$data$label,fixed=TRUE)),any(grepl("P = 0.7",p$data$label,fixed=TRUE)))
  ggplot2::ggsave(file.path(root,"synthetic_main.pdf"),prepared$plots$main,width=15,height=10.5,bg="white")
  message("IHC figure workflow passed")
})
