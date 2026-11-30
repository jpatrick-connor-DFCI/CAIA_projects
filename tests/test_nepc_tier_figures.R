# Synthetic end-to-end supplement: Rscript tests/test_nepc_tier_figures.R
local({
  root <- tempfile("nepc-tier-figures-",tmpdir=Sys.getenv("COMPASS_TEST_OUTPUT_ROOT",tempdir()))
  dir.create(root)
  if(Sys.getenv("COMPASS_TEST_KEEP_OUTPUT")=="1") message("Synthetic NEPC tier figure: ",root)
  else on.exit(unlink(root,recursive=TRUE))
  input <- file.path(root,"inputs"); dir.create(input)
  keys <- expand.grid(cohort="all",landmark_days=c(0,180),outcome=c("t2_t3_no_t1","t3_no_t1_t2"),stringsAsFactors=FALSE)
  summary <- keys
  summary$n <- 100; summary$events <- 10
  summary$hr_per_sd <- c(1.6,1.5,1.3,NA); summary$hr_lo <- c(1.1,1.05,.85,NA); summary$hr_hi <- c(2.2,2.1,2,NA)
  summary$p_wald <- c(.02,.03,.2,NA); summary$cox_note <- c("","","","synthetic non-estimable fit")
  auc <- merge(keys,data.frame(horizon_days=c(365,730,1095,1825)))
  auc$n <- 100; auc$n_cases <- 8; auc$n_controls <- 60
  auc$raw_auc <- .68+.02*auc$horizon_days/365-.02*(auc$landmark_days==180)
  auc$raw_auc_lo <- auc$raw_auc-.1; auc$raw_auc_hi <- auc$raw_auc+.1; auc$note <- ""
  auc[1,c("raw_auc","raw_auc_lo","raw_auc_hi")] <- NA; auc$note[1] <- "unsupported synthetic horizon"
  counts <- keys
  counts$n <- 100; counts$events <- 10; counts$n_scored <- 125
  counts$n_case_history <- 12; counts$n_non_nepc_controls <- 88
  counts$excluded_higher_tier <- 5; counts$excluded_missing_labels <- 10; counts$excluded_untiered_nepc <- 10
  tables <- list(summary=summary,auc=auc,counts=counts)
  publish <- function() {
    for(name in names(tables)) write.csv(tables[[name]],file.path(input,paste0(name,".csv")),row.names=FALSE,na="")
    paths <- file.path(input,paste0(names(tables),".csv"))
    jsonlite::write_json(list(schema_version=1L,status="complete",landmarks=c(0,180),
      model_family="xgboost_cox",config="both",score_endpoint="nepc_t1_t2_t3",
      contrasts=list(t2_t3_no_t1="Tiers 2+3; exclude tier 1",t3_no_t1_t2="Tier 3; exclude tiers 1/2"),
      files=data.frame(name=basename(paths),md5=unname(tools::md5sum(paths)))),
      file.path(input,"figure_manifest.json"),auto_unbox=TRUE)
  }
  publish()
  writeLines("person_id,score\n12345,1",file.path(input,"patient_audit.parquet"))
  Sys.setenv(COMPASS_DATA_ROOT=file.path(root,"data"),COMPASS_FIGURE_DATA_ROOT=file.path(root,"cache"),
    COMPASS_FIG_ROOT=file.path(root,"exports"),COMPASS_MANUSCRIPT_FIG_ROOT=file.path(root,"figures"),
    COMPASS_NEPC_TIER_ROOT=input,COMPASS_FIGURE_GROUPS="nepc_tier_specificity")
  entry <- function(name,success=TRUE) {
    log <- file.path(root,paste0(name,".log"))
    status <- suppressWarnings(system2(file.path(R.home("bin"),"Rscript"),
      file.path("COMPASS/notebooks/figures",paste0(name,".R")),stdout=log,stderr=log))
    if(success && status!=0) stop(paste(readLines(log),collapse="\n"))
    if(!success) stopifnot(status!=0)
  }
  entry("final_figure_data_prep")
  stopifnot(!dir.exists(file.path(root,"figures")))
  prepared <- readRDS(file.path(root,"cache","nepc_tier_specificity","prepared.rds"))
  stopifnot(nrow(prepared$tables$summary)==4,nrow(prepared$tables$auc)==16,
    sum(is.na(prepared$tables$summary$hr_per_sd))==1,any(prepared$tables$summary$p_wald>.05,na.rm=TRUE))
  stopifnot(file.rename(input,paste0(input,".hidden")))
  entry("run_figure_render")
  output <- file.path(root,"figures","supplement","nepc_tier_specificity")
  pdf <- file.path(output,"nepc_tiers_excluding_higher.pdf")
  stopifnot(file.info(pdf)$size>1000,!dir.exists(file.path(root,"figures","main")),
    !any(grepl("patient|person_id|raw_c",list.files(output,recursive=TRUE))))
  before <- file.info(pdf)$mtime
  entry("run_figure_render"); stopifnot(identical(before,file.info(pdf)$mtime))
  writeLines("broken",pdf); entry("run_figure_render"); stopifnot(file.info(pdf)$size>1000)
  stopifnot(file.rename(paste0(input,".hidden"),input))
  write("",file.path(input,"summary.csv"),append=TRUE)
  entry("final_figure_data_prep",success=FALSE)
  tables$summary <- rbind(summary,summary[1,]); publish()
  entry("final_figure_data_prep",success=FALSE)
  tables$summary <- summary; tables$counts$n[1] <- 999; publish()
  entry("final_figure_data_prep",success=FALSE)
  tables$counts <- counts; publish()
  ggplot2::ggsave(file.path(root,"synthetic_preview.png"),prepared$plot,width=11.5,height=8.5,dpi=120,bg="white")
  message("NEPC tier supplement workflow passed")
})
