# Rscript tests/test_ihc_figures.R — synthetic end-to-end notebook-11 figure contract.
local({
  root <- tempfile("ihc-figures-",tmpdir=Sys.getenv("COMPASS_TEST_OUTPUT_ROOT",tempdir()))
  dir.create(root)
  if(Sys.getenv("COMPASS_TEST_KEEP_OUTPUT")=="1") message("SYNTHETIC figure outputs: ",root)
  else on.exit(unlink(root,recursive=TRUE))
  input <- file.path(root,"data","ihc_extraction","lr")
  dir.create(input,recursive=TRUE)
  keys <- expand.grid(cohort="all",landmark_days=c(0,90,180),
    outcome=c("ihc_any","ne_pos","nepc_like","ar_low"),stringsAsFactors=FALSE)
  binary <- keys
  binary$n <- 800L; binary$events <- rep(c(70,60,50),4)
  binary$auc <- .67; binary$auc_lo <- .58; binary$auc_hi <- .75
  binary$auc_raw_score <- .72; binary$auc_raw_score_lo <- .63; binary$auc_raw_score_hi <- .8
  binary$note <- ""
  binary[1,c("auc","auc_lo","auc_hi")] <- NA
  binary$note[1] <- "failed fold; raw score remains available"
  summary <- keys
  summary$n <- 710L; summary$events <- 40L
  summary$hr_per_sd <- 1.5; summary$hr_lo <- 1.1; summary$hr_hi <- 2.05
  summary$p_wald <- .012; summary$cox_converged <- TRUE; summary$cox_note <- ""
  summary$raw_c <- .68
  summary[summary$outcome=="ar_low",c("hr_per_sd","hr_lo","hr_hi")] <- list(.95,.61,1.48)
  summary$p_wald[summary$outcome=="ar_low"] <- .7
  summary[2,c("hr_per_sd","hr_lo","hr_hi","p_wald")] <- NA
  summary$cox_converged[2] <- FALSE; summary$cox_note[2] <- "synthetic failed fit"
  auc <- merge(keys,data.frame(horizon_days=c(365,730,1095,1825)))
  auc$n <- 710L; auc$n_cases <- 20L; auc$n_controls <- 300L
  auc$raw_auc <- .70+.02*auc$horizon_days/365
  auc$raw_auc_lo <- auc$raw_auc-.1; auc$raw_auc_hi <- auc$raw_auc+.08; auc$note <- ""
  missing <- auc$outcome=="ar_low" & auc$horizon_days==1095 & auc$landmark_days==0
  auc[missing,c("raw_auc","raw_auc_lo","raw_auc_hi")] <- NA
  auc$note[missing] <- "unsupported synthetic horizon"
  auc[auc$outcome=="ne_pos" & auc$horizon_days==1825,c("raw_auc_lo","raw_auc_hi")] <- NA
  counts <- summary[,c(names(keys),"n","events")]
  tables <- list(lr_models=binary,tte_summary=summary,tte_auc=auc,tte_counts=counts)
  settings <- list(cohorts="all",landmarks=c(0,90,180),min_events=1L,n_bootstrap=200L,seed=0L,
    nepc_like_rule="NE_any_pos OR NEPC_ihc",population="every scored patient",alpha=.05,oncopanel_only=FALSE)
  publish <- function() {
    for(name in names(tables)) write.csv(tables[[name]],file.path(input,paste0(name,".csv")),row.names=FALSE,na="")
    for(name in c("run_meta","tte_meta")) jsonlite::write_json(settings,file.path(input,paste0(name,".json")),auto_unbox=TRUE)
    paths <- file.path(input,c(paste0(names(tables),".csv"),"run_meta.json","tte_meta.json"))
    jsonlite::write_json(list(schema_version=1L,status="complete",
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
  stopifnot(nrow(prepared$tables$lr_models)==9,nrow(prepared$tables$tte_auc)==36,
    !"raw_c" %in% names(prepared$tables$tte_summary),
    !any(prepared$tables$lr_models$outcome=="nepc_like"),
    anyNA(prepared$tables$lr_models$auc),any(prepared$tables$tte_summary$p_wald>.05,na.rm=TRUE),
    all(prepared$tables$lr_models$n==800),all(prepared$tables$tte_summary$n==710))
  # Rendering must work with only the prepared snapshot, no clinical/notebook inputs.
  stopifnot(file.rename(input,paste0(input,".hidden")))
  entry("run_figure_render")
  files <- list.files(file.path(root,"figures"),pattern="[.]pdf$",recursive=TRUE,full.names=TRUE)
  stopifnot(length(files)==2,all(file.info(files)$size>1000),
    any(grepl("main/ihc_validation/ihc_lm0_180.pdf",files)),
    any(grepl("supplement/ihc_validation/ihc_lm90.pdf",files)))
  before <- file.info(files)$mtime
  entry("run_figure_render")
  stopifnot(identical(before,file.info(files)$mtime))
  writeLines("broken",files[1]); entry("run_figure_render")
  stopifnot(file.info(files[1])$size>1000)
  for(part in c("main","supplement")) {
    output <- file.path(root,"figures",part,"ihc_validation","data")
    d <- read.csv(file.path(output,"tte_auc.csv"))
    stopifnot(setequal(d$landmark_days,if(part=="main") c(0,180) else 90),
      !any(grepl("person_id|raw_c|nepc_like",readLines(file.path(output,"tte_summary.csv")),fixed=FALSE)))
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
  publish()
  # Inspect layers: distinct raw/LR values, unsupported horizons never become zeros.
  source("COMPASS/figures/figure_typography.R")
  source("COMPASS/figures/ihc_validation.R")
  p <- ihc_auc_panel(prepared$tables,0,"test")
  stopifnot(all(p$data$auc[p$data$method=="Raw score"]==.72),
    sum(is.na(p$data$auc[p$data$method=="Out-of-fold LR"]))==1)
  p <- ihc_time_auc_panel(prepared$tables,c(0,180))
  stopifnot(sum(is.na(p$data$raw_auc))==1,!any(p$data$raw_auc==0,na.rm=TRUE))
  ggplot2::ggsave(file.path(root,"synthetic_main.png"),prepared$plots$main,width=13,height=11.5,dpi=130,bg="white")
  message("IHC figure workflow passed")
})
