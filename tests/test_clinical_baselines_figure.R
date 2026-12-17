# Synthetic end-to-end Supplementary Figure S9 (notebook 04 clinical-baseline export; panels a-d):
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
  # One cell under the event floor: counts only, drawn as n/e.
  low <- d$analysis_set=="somatic" & d$endpoint=="nepc_t1_t2_t3" & d$landmark_days==180
  estimates <- c("mean_auc","lower","upper","harrell_c","delta","delta_lower","delta_upper","p_boot",
    "gain_over_baseline","gain_lower","gain_upper","gain_p_boot")
  d$events[low] <- 8; d[low,estimates] <- NA; d$note[low] <- "fewer than 10 events"
  publish <- function(table=d,figure="S9_clinical_baselines") {
    path <- file.path(input,"clinical_baselines.csv")
    write.csv(table,path,row.names=FALSE,na="")
    jsonlite::write_json(list(schema_version=1L,status="complete",figure=figure,landmarks=c(0,180),config="both",
      model_family="xgboost_cox",n_bootstrap=1000L,seed=0L,n_folds=5L,penalizer=.01,min_events=10L,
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
  panels <- clinical_baseline_panels(prepared$tables)
  legend <- function(p,aesthetic) as.character(p$scales$get_scales(aesthetic)$get_limits())
  caption <- paste(clinical_baseline_caption(prepared$manifest),collapse=" ")
  stopifnot(length(panels)==4L,identical(vapply(panels,function(p) p$labels$tag,character(1)),c("a","b","c","d")),
    identical(levels(panels[[1]]$data$model_label),c("COMPASS XGBoost","Age + Gleason","Age + Gleason + COMPASS")),
    identical(levels(panels[[3]]$data$model_label),c("COMPASS XGBoost","Age + TSG count","Age + TSG count + COMPASS")),
    identical(levels(panels[[2]]$data$contrast_label),c("COMPASS − baseline","Combined − baseline","Combined − COMPASS")),
    # Events/patients under each landmark; the clock is named on the difference panels' x-axis.
    "Day 0\n90/1,800" %in% levels(panels[[1]]$data$landmark),"Day 180\n8/780" %in% levels(panels[[3]]$data$landmark),
    identical(c(panels[[2]]$labels$x,panels[[4]]$labels$x),c("Landmark after ADT initiation","Landmark after sequencing")),
    grepl("ADT clock",panels[[1]]$labels$title,fixed=TRUE),grepl("Sequencing clock",panels[[3]]$labels$title,fixed=TRUE),
    grepl("Supplementary Figure S9.",caption,fixed=TRUE),grepl("1,000 patient bootstrap draws",caption,fixed=TRUE),
    grepl("5-fold cross-validation",caption,fixed=TRUE),grepl("fewer than 10 events",caption,fixed=TRUE))
  gain <- clinical_gain_panels(prepared$tables)
  paired <- contrasts[contrasts$contrast=="combined_vs_baseline",]
  stopifnot(length(gain)==3L,identical(gain[[3]]$data$difference,paired$difference),
    identical(gain[[3]]$data$lower,paired$lower),identical(gain[[3]]$data$upper,paired$upper),
    nrow(paired)==12L,sum(is.na(paired$difference))==1L)
  # Run the same composition as the joint transfer job on eight identifiable panels.
  source("COMPASS/figures/COMPASS_generate_figures_pipeline.R")
  source("COMPASS/figures/figure_workflow.R")
  panels5 <- lapply(1:8,function(i) ggplot(data.frame(value=i),aes(value,value))+geom_point())
  main <- list(panels=panels5,spec=list(width=13.2,km_panels=2:4,
    titles=c(letters[1:4],"Cox hazard ratio",letters[6:8])))
  variants <- clinical_transfer_alternates(main,prepared)
  stopifnot(length(variants)==2L,identical(main$panels,panels5),
    identical(lengths(lapply(variants,`[[`,"panels")),c(7L,6L)),
    identical(variants[[1]]$panels[1:4],panels5[1:4]),identical(variants[[2]]$panels[1:4],panels5[5:8]),
    identical(variants[[1]]$panels[[7]]$data$difference,paired$difference),
    identical(variants[[1]]$spec$km_panels,2:4),!length(variants[[2]]$spec$km_panels),
    all(vapply(variants,function(x) inherits(x$plot,"gtable"),logical(1))),
    !length(suppressWarnings(clinical_transfer_alternates(NULL,prepared))))
  # Render works from the snapshot with the notebook export offline.
  stopifnot(file.rename(input,paste0(input,".hidden")))
  entry("run_figure_render")
  name <- "S9_clinical_baselines"
  pdf <- file.path(root,"figures","supplement",paste0(name,".pdf"))
  bundle <- file.path(root,"figures","manuscript_data","supplement",name)
  registry <- read.csv(file.path(bundle,"manifest.csv"))
  stopifnot(file.info(pdf)$size>1000,file.exists(file.path(bundle,"caption.txt")),
    identical(registry$md5,unname(tools::md5sum(file.path(bundle,registry$file)))),
    # The figure folder holds the PDF only; tables, caption and provenance go to the data root.
    !length(list.files(file.path(root,"figures","supplement"),recursive=FALSE,pattern="[.](csv|txt|json|md|png|svg)$")),
    file.exists(file.path(root,"figures_data","supplement","clinical_baselines",
      c("clinical_baselines.csv","clinical_baseline_contrasts.csv","caption.txt","provenance.json"))))
  alt <- "S9_clinical_increment_alternate"
  alternate <- file.path(root,"figures","supplement",paste0(alt,".pdf"))
  bundle_alt <- file.path(root,"figures","manuscript_data","supplement",alt)
  stopifnot(file.info(alternate)$size>1000,file.exists(file.path(bundle_alt,"caption.txt")),
    file.exists(file.path(bundle_alt,"plot_data","component_03_values.csv")))
  before <- file.info(c(pdf,alternate))$mtime
  entry("run_figure_render"); stopifnot(identical(before,file.info(c(pdf,alternate))$mtime))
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
