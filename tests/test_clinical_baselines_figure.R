# Synthetic end-to-end Supplementary Figure S9 (notebook 04 clinical-baseline export; panels a-c,
# written as S9_clinical_increment_alternate.pdf):
# Rscript tests/test_clinical_baselines_figure.R
local({
  root <- tempfile("clinical-baselines-",tmpdir=Sys.getenv("COMPASS_TEST_OUTPUT_ROOT",tempdir()))
  dir.create(root)
  if(Sys.getenv("COMPASS_TEST_KEEP_OUTPUT")=="1") message("Synthetic S9 figure: ",root)
  else on.exit(unlink(root,recursive=TRUE))
  input <- file.path(root,"transfer","clinical_baselines")
  dir.create(input,recursive=TRUE)
  sets <- list(gleason=c("adt","Age + Gleason"),somatic=c("sequencing","Age + TSG count"))
  d <- expand.grid(model=c("compass","baseline","combined"),landmark_days=c(0,180),
    endpoint=c("platinum","nepc_t1_t2_t3","avpc"),analysis_set=names(sets),stringsAsFactors=FALSE)[,4:1]
  d$clock <- vapply(sets[d$analysis_set],`[`,character(1),1)
  base <- vapply(sets[d$analysis_set],`[`,character(1),2)
  d$label <- ifelse(d$model=="compass","COMPASS XGBoost",ifelse(d$model=="baseline",base,paste(base,"+ COMPASS")))
  d$n <- ifelse(d$analysis_set=="gleason",1800,600)+d$landmark_days
  d$events <- ifelse(d$endpoint=="nepc_t1_t2_t3",25,90)
  d$mean_auc <- c(compass=.72,baseline=.66,combined=.76)[d$model]+.01*(d$landmark_days==180)
  d$lower <- d$mean_auc-.06; d$upper <- d$mean_auc+.05; d$harrell_c <- d$mean_auc-.02
  cell <- interaction(d$analysis_set,d$endpoint,d$landmark_days)
  auc <- function(model) d$mean_auc[d$model==model][match(cell,cell[d$model==model])]
  d$delta <- ifelse(d$model=="compass",NA,auc("compass")-d$mean_auc)
  d$delta_lower <- d$delta-.04; d$delta_upper <- d$delta+.05; d$p_boot <- ifelse(is.na(d$delta),NA,.03)
  d$gain_over_baseline <- ifelse(d$model=="combined",d$mean_auc-auc("baseline"),NA)
  d$gain_lower <- d$gain_over_baseline-.03; d$gain_upper <- d$gain_over_baseline+.04
  d$gain_p_boot <- ifelse(is.na(d$gain_over_baseline),NA,.004); d$note <- NA_character_
  # A sparse cell with estimates, plus a zero-event cell with counts only.
  d$events[d$analysis_set=="somatic" & d$endpoint=="nepc_t1_t2_t3"] <- 8
  low <- d$analysis_set=="somatic" & d$endpoint=="nepc_t1_t2_t3" & d$landmark_days==180
  estimates <- c("mean_auc","lower","upper","harrell_c","delta","delta_lower","delta_upper","p_boot",
    "gain_over_baseline","gain_lower","gain_upper","gain_p_boot")
  d$events[low] <- 0; d[low,estimates] <- NA; d$note[low] <- "no events"
  publish <- function(table=d,figure="S9_clinical_baselines") {
    path <- file.path(input,"clinical_baselines.csv")
    write.csv(table,path,row.names=FALSE,na="")
    jsonlite::write_json(list(schema_version=1L,status="complete",figure=figure,landmarks=c(0,180),config="both",
      model_family="xgboost_cox",n_bootstrap=1000L,seed=0L,n_folds=5L,penalizer=.01,min_events=0L,
      files=data.frame(name=basename(path),md5=unname(tools::md5sum(path)))),
      file.path(input,"figure_manifest.json"),auto_unbox=TRUE)
  }
  publish()
  # The default input is <transfer no-DFCI>/clinical_baselines, as notebook 04 writes it.
  Sys.setenv(COMPASS_DATA_ROOT=file.path(root,"data"),COMPASS_FIGURE_DATA_ROOT=file.path(root,"cache"),
    COMPASS_FIG_ROOT=file.path(root,"exports"),COMPASS_MANUSCRIPT_FIG_ROOT=file.path(root,"figures"),
    COMPASS_FEDERATED_TRANSFER_NO_DFCI=file.path(root,"transfer"),COMPASS_FIGURE_GROUPS="clinical_baselines")
  Sys.unsetenv("COMPASS_CLINICAL_BASELINES_ROOT")
  entry <- function(name,success=TRUE) {
    log <- file.path(root,paste0(name,".log"))
    status <- suppressWarnings(system2(file.path(R.home("bin"),"Rscript"),
      file.path("COMPASS/notebooks/figures",paste0(name,".R")),stdout=log,stderr=log))
    if(success && status!=0) stop(paste(readLines(log),collapse="\n"))
    if(!success) stopifnot(status!=0)
  }
  entry("final_figure_data_prep")
  stopifnot(!dir.exists(file.path(root,"figures")))
  prepared <- readRDS(file.path(root,"cache","clinical_baselines","prepared.rds"))
  shown <- prepared$tables$clinical_baselines; contrasts <- prepared$tables$clinical_baseline_contrasts
  stopifnot(nrow(shown)==36L,sum(is.na(shown$mean_auc))==3L,nrow(contrasts)==36L,sum(is.na(contrasts$difference))==3L,
    identical(unique(contrasts$contrast),c("compass_vs_baseline","combined_vs_baseline","combined_vs_compass")))
  # The three plotted differences: COMPASS - baseline, combined - baseline, and combined - COMPASS (sign reversed).
  one <- function(t,set="gleason",endpoint="platinum",day=0) t[t$analysis_set==set & t$endpoint==endpoint & t$landmark_days==day,]
  x <- one(contrasts); y <- one(shown)
  stopifnot(isTRUE(all.equal(x$difference,c(.72-.66,.76-.66,.76-.72))),
    isTRUE(all.equal(x$lower[3],-(y$delta_upper[y$model=="combined"]))),
    isTRUE(all.equal(x$upper[3],-(y$delta_lower[y$model=="combined"]))),
    all(x$lower<=x$difference & x$difference<=x$upper),identical(x$p_boot,c(.03,.004,.03)))
  source("COMPASS/figures/figure_typography.R"); source("COMPASS/figures/reviewer_supplements.R")
  panels <- clinical_gain_panels(prepared$tables)
  caption <- paste(clinical_gain_caption(prepared$manifest),collapse=" ")
  paired <- contrasts[contrasts$contrast=="combined_vs_baseline",]
  strip <- function(p) ggplot2::calc_element("strip.text.x.top",ggplot2::theme_get()+p$theme)
  stopifnot(length(panels)==3L,identical(vapply(panels,function(p) p$labels$tag,character(1)),c("a","b","c")),
    identical(levels(panels[[1]]$data$model_label),c("COMPASS XGBoost","Age + Gleason","Age + Gleason + COMPASS")),
    identical(levels(panels[[2]]$data$model_label),c("COMPASS XGBoost","Age + TSG count","Age + TSG count + COMPASS")),
    # Events/patients under each landmark; no subpanel titles and one set of endpoint strips (panel a).
    "Day 0\n90/1,800" %in% levels(panels[[1]]$data$landmark),all(c("Day 0\n8/600","Day 180\n0/780") %in% levels(panels[[2]]$data$landmark)),
    all(vapply(panels,function(p) is.null(p$labels$title),logical(1))),
    !inherits(strip(panels[[1]]),"element_blank"),inherits(strip(panels[[2]]),"element_blank"),
    inherits(strip(panels[[3]]),"element_blank"),
    identical(panels[[3]]$data$difference,paired$difference),
    identical(panels[[3]]$data$lower,paired$lower),identical(panels[[3]]$data$upper,paired$upper),
    nrow(paired)==12L,sum(is.na(paired$difference))==1L,
    grepl("Supplementary Figure S9.",caption,fixed=TRUE),grepl("1,000 patient bootstrap draws",caption,fixed=TRUE),
    grepl("5-fold cross-validation",caption,fixed=TRUE),grepl("no minimum event count",caption,fixed=TRUE))
  # The three panels share column widths, so the endpoint columns line up down the page.
  grobs <- lapply(panels,figure_plot_grob)
  scene <- clinical_gain_scene(prepared$tables)
  stopifnot(inherits(scene,"gtable"),length(unique(vapply(grobs,function(g) length(g$widths),integer(1))))==1L)
  # A four-panel S9 from an earlier run is retired by the next render.
  dir.create(file.path(root,"figures","supplement"),recursive=TRUE)
  old <- file.path(root,"figures","supplement","S9_clinical_baselines.pdf")
  writeLines("old",old)
  old_bundle <- file.path(root,"figures","manuscript_data","supplement","S9_clinical_baselines")
  old_data <- file.path(root,"figures_data","supplement","clinical_increment")
  for(stale in c(old_bundle,old_data)) {dir.create(stale,recursive=TRUE); writeLines("old",file.path(stale,"caption.txt"))}
  # Render works from the snapshot with the notebook export offline.
  stopifnot(file.rename(input,paste0(input,".hidden")))
  entry("run_figure_render")
  name <- "S9_clinical_increment_alternate"
  pdf <- file.path(root,"figures","supplement",paste0(name,".pdf"))
  bundle <- file.path(root,"figures","manuscript_data","supplement",name)
  registry <- read.csv(file.path(bundle,"manifest.csv"))
  stopifnot(file.info(pdf)$size>1000,file.exists(file.path(bundle,"caption.txt")),!file.exists(old),
    !dir.exists(old_bundle),!dir.exists(old_data),
    !any(grepl("S9_clinical_baselines",read.csv(file.path(root,"figures","manuscript_data","index.csv"))$file,fixed=TRUE)),
    identical(list.files(file.path(root,"figures","supplement")),paste0(name,".pdf")),
    identical(registry$md5,unname(tools::md5sum(file.path(bundle,registry$file)))),
    file.exists(file.path(bundle,"plot_data","component_03_values.csv")),
    file.exists(file.path(root,"figures_data","supplement","clinical_baselines",
      c("clinical_baselines.csv","clinical_baseline_contrasts.csv","caption.txt","provenance.json"))))
  before <- file.info(pdf)$mtime
  entry("run_figure_render"); stopifnot(identical(before,file.info(pdf)$mtime))
  stopifnot(file.rename(paste0(input,".hidden"),input))
  # Refused: edited files, a missing cell, a difference that does not match its rows, models of one cell with
  # different cohorts, an out-of-range AUC, an unknown label and another figure's manifest.
  write("",file.path(input,"clinical_baselines.csv"),append=TRUE); entry("final_figure_data_prep",success=FALSE)
  publish(d[!(d$analysis_set=="somatic" & d$endpoint=="avpc" & d$model=="combined"),]); entry("final_figure_data_prep",success=FALSE)
  bad <- d; bad$delta[which(bad$model=="baseline")[1]] <- .5; publish(bad); entry("final_figure_data_prep",success=FALSE)
  bad <- d; bad$gain_over_baseline[which(bad$model=="combined")[1]] <- -.2; publish(bad); entry("final_figure_data_prep",success=FALSE)
  bad <- d; bad[which(bad$model=="combined")[1],c("gain_over_baseline","gain_lower","gain_upper")] <- NA
  publish(bad); entry("final_figure_data_prep",success=FALSE)
  bad <- d; bad$n[1] <- bad$n[1]+1; publish(bad); entry("final_figure_data_prep",success=FALSE)
  bad <- d; bad$upper[2] <- 1.2; publish(bad); entry("final_figure_data_prep",success=FALSE)
  bad <- d; bad$label[bad$model=="baseline" & bad$analysis_set=="somatic"] <- "Age + TP53"; publish(bad); entry("final_figure_data_prep",success=FALSE)
  publish(figure="S7_metastatic_transfer"); entry("final_figure_data_prep",success=FALSE)
  publish(); entry("final_figure_data_prep")
  message("S9 clinical baselines workflow passed")
})
