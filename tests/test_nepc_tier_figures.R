# Synthetic end-to-end supplement: Rscript tests/test_nepc_tier_figures.R
local({
  root <- tempfile("nepc-tier-figures-",tmpdir=Sys.getenv("COMPASS_TEST_OUTPUT_ROOT",tempdir()))
  dir.create(root)
  if(Sys.getenv("COMPASS_TEST_KEEP_OUTPUT")=="1") message("Synthetic NEPC tier figure: ",root)
  else on.exit(unlink(root,recursive=TRUE))
  input <- file.path(root,"inputs"); dir.create(input)
  keys <- expand.grid(cohort="all",landmark_days=c(0,180),outcome=c("t1_t2_t3","t2_t3_no_t1","t1_only","t2_only","t3_no_t1_t2","t1_t2_no_t3"),stringsAsFactors=FALSE)
  summary <- keys
  summary$n <- 100; summary$events <- 10
  summary$hr_per_sd <- c(rep(1.5,9),NA,1.4,1.4); summary$hr_lo <- c(rep(.9,9),NA,.8,.8); summary$hr_hi <- c(rep(2.1,9),NA,2,2)
  summary$p_wald <- c(rep(c(.02,.2),4),.03,NA,.04,.3); summary$cox_note <- c(rep("",9),"synthetic non-estimable fit","","")
  auc <- keys
  auc$n <- 100; auc$events <- 10
  auc$mean_auc <- .72-.02*(auc$landmark_days==180)
  auc$mean_auc_lo <- auc$mean_auc-.1; auc$mean_auc_hi <- auc$mean_auc+.1; auc$note <- ""
  auc$auc_bootstrap_valid <- 200L; auc$n_auc_horizons_requested <- 25L; auc$n_auc_horizons_valid <- 25L
  auc$auc_start_days <- 350; auc$auc_end_days <- 1302
  auc[1,c("mean_auc","mean_auc_lo","mean_auc_hi")] <- NA; auc$note[1] <- "unsupported synthetic grid"
  counts <- keys
  counts$n <- 100; counts$events <- 10; counts$n_scored <- 125
  counts$n_case_history <- 12; counts$n_non_nepc_controls <- 88
  counts$excluded_other_tier <- 5; counts$excluded_missing_labels <- 10; counts$excluded_untiered_nepc <- 10
  tables <- list(summary=summary,auc=auc,counts=counts)
  publish <- function() {
    for(name in names(tables)) write.csv(tables[[name]],file.path(input,paste0(name,".csv")),row.names=FALSE,na="")
    paths <- file.path(input,paste0(names(tables),".csv"))
    jsonlite::write_json(list(schema_version=2L,status="complete",landmarks=c(0,180),
      model_family="xgboost_cox",config="both",score_endpoint="nepc_t1_t2_t3",
      contrasts=as.list(stats::setNames(unique(keys$outcome),unique(keys$outcome))),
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
  # The R toggle must override a values-mode variable inherited by fresh processes.
  Sys.setenv(COMPASS_MEAN_AUC_DISPLAY="values")
  entry("final_figure_data_prep")
  stopifnot(!dir.exists(file.path(root,"figures")))
  prepared <- readRDS(file.path(root,"cache","nepc_tier_specificity","prepared.rds"))
  # S6 shows tiers 1-3, 2-3 excluding 1, and 3 excluding 1-2; S6a shows tiers 1-3, 1-2 excluding 3, and
  # 1 excluding 2-3. The snapshot keeps the union of both (five outcomes); t2_only is validated but not drawn.
  s6 <- c("t1_t2_t3","t2_t3_no_t1","t3_no_t1_t2"); s6a <- c("t1_t2_t3","t1_t2_no_t3","t1_only")
  stopifnot(identical(prepared$signature$mean_auc_display,"ci"),setequal(names(prepared$plots),c("S6","S6a")),
    all(vapply(prepared$tables,nrow,integer(1))==10L),
    all(vapply(prepared$tables,function(d) setequal(d$outcome,union(s6,s6a)),logical(1))),
    !"horizon_days" %in% names(prepared$tables$auc),sum(is.na(prepared$tables$auc$mean_auc))==1,
    sum(is.na(prepared$tables$summary$hr_per_sd))==1,any(prepared$tables$summary$p_wald>.05,na.rm=TRUE))
  # Panel letters at the top left; no panel titles or numeric-column headers.
  source("COMPASS/figures/figure_typography.R"); source("COMPASS/figures/nepc_tier_specificity.R")
  for(shown in list(NEPC_TIER_SHOWN,NEPC_TIER_SHOWN_A)) {
    panels <- nepc_tier_panels(prepared$tables,shown)
    stopifnot(identical(vapply(panels,function(p) p$plot$labels$tag,character(1)),c("a","b")),
      all(vapply(panels,function(p) is.null(p$plot$labels$title) && is.null(p$labels$labels$title) &&
        is.null(p$labels$labels$subtitle),logical(1))))
  }
  stopifnot(setequal(names(NEPC_TIER_SHOWN),s6),setequal(names(NEPC_TIER_SHOWN_A),s6a))
  stopifnot(file.rename(input,paste0(input,".hidden")))
  # Renumbering retires the former S8 only after a successful S6 render.
  old_pdf <- file.path(root,"figures","supplement","S8_nepc_tier_specificity.pdf")
  dir.create(dirname(old_pdf),recursive=TRUE,showWarnings=FALSE)
  writeLines("previous S8",old_pdf)
  entry("run_figure_render")
  stopifnot(!file.exists(old_pdf),length(list.files(file.path(root,"cache"),
    pattern="S8_nepc_tier_specificity[.]pdf$",recursive=TRUE))==1L)
  output <- file.path(root,"figures","supplement","nepc_tier_specificity")
  pdf <- file.path(root,"figures","supplement","S6_nepc_tier_specificity.pdf")
  pdf_a <- file.path(root,"figures","supplement","S6a_nepc_tier_specificity_excluding_tier3.pdf")
  stopifnot(file.info(pdf)$size>1000,file.info(pdf_a)$size>1000,!dir.exists(file.path(root,"figures","main")),
    !file.exists(file.path(output,"nepc_tiers_excluding_higher.pdf")),
    !dir.exists(output),!length(list.files(file.path(root,"figures","supplement"),recursive=TRUE,pattern="[.](csv|txt|json|md)$")),
    file.exists(file.path(root,"figures_data","supplement","nepc_tier_specificity",c("summary.csv","caption.txt","provenance.json"))),
    file.exists(file.path(root,"figures_data","supplement","nepc_tier_specificity_excluding_tier3",c("summary.csv","caption.txt","provenance.json"))),
    setequal(read.csv(file.path(root,"figures_data","supplement","nepc_tier_specificity","summary.csv"))$outcome,s6),
    setequal(read.csv(file.path(root,"figures_data","supplement","nepc_tier_specificity_excluding_tier3","summary.csv"))$outcome,s6a),
    any(grepl("^Supplementary Figure S6a[.]",readLines(file.path(root,"figures_data","supplement","nepc_tier_specificity_excluding_tier3","caption.txt")))),
    !any(grepl("patient|person_id|raw_c",list.files(file.path(root,"figures_data"),recursive=TRUE))))
  for(name in c("S6_nepc_tier_specificity","S6a_nepc_tier_specificity_excluding_tier3")) {
    bundle <- file.path(root,"figures","manuscript_data","supplement",name)
    stopifnot(nrow(read.csv(file.path(bundle,"statistics","source_summary.csv")))==12L,
      nrow(read.csv(file.path(bundle,"statistics","shown_summary.csv")))==6L,
      file.exists(file.path(bundle,"plot_data","component_01_values.csv")))
    registry <- read.csv(file.path(bundle,"manifest.csv"))
    stopifnot(identical(registry$md5,unname(tools::md5sum(file.path(bundle,registry$file)))))
  }
  before <- file.info(c(pdf,pdf_a))$mtime
  entry("run_figure_render"); stopifnot(identical(before,file.info(c(pdf,pdf_a))$mtime))
  writeLines("broken",pdf); entry("run_figure_render"); stopifnot(file.info(pdf)$size>1000)
  stopifnot(file.rename(paste0(input,".hidden"),input))
  write("",file.path(input,"summary.csv"),append=TRUE)
  entry("final_figure_data_prep",success=FALSE)
  tables$summary <- rbind(summary,summary[1,]); publish()
  entry("final_figure_data_prep",success=FALSE)
  tables$summary <- summary; tables$counts$n[1] <- 999; publish()
  entry("final_figure_data_prep",success=FALSE)
  tables$counts <- counts; publish()
  source("COMPASS/figures/figure_typography.R")
  for(key in names(prepared$plots))
    ggplot2::ggsave(file.path(root,paste0("synthetic_preview_",key,".pdf")),prepared$plots[[key]],width=14,height=5.8,bg="white",device=figure_pdf_device)
  message("NEPC tier supplement workflow passed")
})
