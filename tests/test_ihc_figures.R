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
  # Figure 6 draws four outcomes; AR marker-negative gets a null HR.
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
  # Figure 6 keeps four outcomes at days 0 and 180; year-by-year AUC(t) is not carried.
  stopifnot(identical(sort(names(prepared$tables)),sort(c("lr_models","tte_summary","tte_mean_auc","tte_counts"))),
    all(vapply(prepared$tables,nrow,integer(1))==8L),
    all(vapply(prepared$tables,function(d) setequal(d$outcome,c("ihc_any","ne_marker_pos","ar_marker_neg","ne_pos_ar_neg")),logical(1))),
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
    # Working sidecars remain separate; the publication bundle accompanies PDFs.
    stopifnot(!dir.exists(file.path(root,"figures",part,"ihc_validation")),
      !length(list.files(file.path(root,"figures",part),recursive=TRUE,pattern="[.](csv|txt|json|md)$")))
    output <- file.path(root,"figures_data",part,"ihc_validation")
    d <- read.csv(file.path(output,"tte_mean_auc.csv"))
    stopifnot(setequal(d$landmark_days,c(0,180)),setequal(d$outcome,c("ihc_any","ne_marker_pos","ar_marker_neg","ne_pos_ar_neg")),
      !file.exists(file.path(output,"tte_auc.csv")),
      !any(grepl("person_id|raw_c",readLines(file.path(output,"tte_summary.csv")),fixed=FALSE)),
      # The caption defines every plotted outcome and no longer lists any as analysed-but-not-shown.
      any(grepl("^Outcomes.*AR marker-negative",readLines(file.path(output,"caption.txt")))),
      !any(grepl("not shown",readLines(file.path(output,"caption.txt")),fixed=TRUE)))
  }
  bundle <- file.path(root,"figures","manuscript_data","main","06_ihc_validation")
  stopifnot(file.exists(file.path(bundle,"plot_data","component_01_values.csv")),
    nrow(read.csv(file.path(bundle,"statistics","source_tte_summary.csv")))==10L,
    nrow(read.csv(file.path(bundle,"statistics","shown_tte_summary.csv")))==8L,
    nrow(read.csv(file.path(bundle,"statistics","source_tte_auc.csv")))==40L,
    !any(grepl("person_id",readLines(file.path(bundle,"columns.csv")))))
  registry <- read.csv(file.path(bundle,"manifest.csv"))
  stopifnot(identical(registry$md5,unname(tools::md5sum(file.path(bundle,registry$file)))))
  missing <- file.path(bundle,"statistics","source_tte_auc.csv")
  unlink(missing); before <- file.info(files)$mtime
  entry("run_figure_render")
  stopifnot(file.exists(missing),identical(before,file.info(files)$mtime))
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
  # Keyed pairing keeps binary/survival denominators distinct even if rows move.
  source("COMPASS/figures/figure_typography.R")
  source("COMPASS/figures/ihc_validation.R")
  d <- ihc_discrimination_data(prepared$tables)
  shuffled <- lapply(prepared$tables,function(x) x[rev(seq_len(nrow(x))),,drop=FALSE])
  stopifnot(identical(d,ihc_discrimination_data(shuffled)),nrow(d)==8L,
    all(d$binary_n==800),all(d$survival_n==710),sum(!d$plottable)==2L,
    sum(grepl("not estimable",d$note))==2L)
  panels <- lapply(seq_along(IHC_FIGURE_OUTCOMES),function(i)
    ihc_discrimination_panel(d,names(IHC_FIGURE_OUTCOMES)[i],letters[i]))
  stopifnot(length(panels)==4L,nrow(panels[[1]]$connector)==0L,
    nrow(panels[[2]]$connector)==0L,nrow(panels[[3]]$connector)==2L)
  stopifnot(identical(names(IHC_FIGURE_OUTCOMES),c("ihc_any","ne_marker_pos","ar_marker_neg","ne_pos_ar_neg")))
  for(panel in panels) {
    plotted <- panel$plot$data
    stopifnot(all(is.finite(plotted$auc_raw_score)),all(is.finite(plotted$mean_auc)),
      identical(panel$plot$coordinates$ratio,1),
      auc_break_plot(panel$plot,"x"),auc_break_plot(panel$plot,"y"),
      identical(panel$plot$scales$get_scales("x")$limits,auc_break_transform()$transform(c(0,1))),
      identical(panel$plot$scales$get_scales("y")$limits,auc_break_transform()$transform(c(0,1))))
  }
  # Both marks must survive grob styling, including intervals below 0.25.
  low <- d
  low[low$outcome=="ar_marker_neg",c("auc_raw_score_lo","mean_auc_lo")] <- .1
  low_panel <- ihc_discrimination_panel(low,"ar_marker_neg","c")
  g <- figure_plot_grob(low_panel$plot)
  stopifnot(all(c("auc-axis-break","auc-axis-break-x") %in% g$layout$name))
  built <- ggplot2::ggplot_build(low_panel$plot)
  stopifnot(all(abs(built$data[[4]]$xmin-auc_break_transform()$transform(.1))<1e-10),
    all(abs(built$data[[5]]$ymin-auc_break_transform()$transform(.1))<1e-10))
  # Missing CIs keep valid point coordinates and a diagnostic for the missing interval.
  no_ci <- prepared$tables
  no_ci$lr_models[2,c("auc_raw_score_lo","auc_raw_score_hi")] <- NA
  d_no_ci <- ihc_discrimination_data(no_ci)
  stopifnot(sum(grepl("Binary AUC CI unavailable",d_no_ci$note))==1L,
    sum(d_no_ci$plottable)==sum(d$plottable))
  # All unavailable outcomes must still render their axes.
  unavailable <- prepared$tables
  unavailable$lr_models[,c("auc_raw_score","auc_raw_score_lo","auc_raw_score_hi")] <- NA
  stopifnot(inherits(ihc_figure_scene(unavailable),"gtable"))
  ggplot2::ggsave(file.path(root,"synthetic_main.pdf"),prepared$plots$main,
    width=IHC_FIGURE_SIZE[["width"]],height=IHC_FIGURE_SIZE[["height"]],bg="white",device=figure_pdf_device)
  message("IHC figure workflow passed")
})
