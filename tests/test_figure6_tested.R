# Synthetic end-to-end alternate Figure 6 among tested patients (notebook 05_NE_specificity, tested_subset/ exports;
# panels a-d): Rscript tests/test_figure6_tested.R
local({
  root <- tempfile("figure6-tested-",tmpdir=Sys.getenv("COMPASS_TEST_OUTPUT_ROOT",tempdir()))
  dir.create(root)
  if(Sys.getenv("COMPASS_TEST_KEEP_OUTPUT")=="1") message("Synthetic alternate Figure 6: ",root)
  else on.exit(unlink(root,recursive=TRUE))
  # The alternate figure reads the tested_subset/ folder inside the Figure 6 export root.
  main_root <- file.path(root,"figure_6_testing"); input <- file.path(main_root,"tested_subset")
  dir.create(input,recursive=TRUE)
  outcomes <- c("ne_ihc_positive","pr_loss","ar_loss")
  d <- expand.grid(landmark_days=c(0,180),outcome=outcomes,stringsAsFactors=FALSE)[,2:1]
  d$population <- "ihc_tested"; d$label <- "synthetic"; d$n <- rep(c(420,350),3); d$events <- c(100,90,80,70,60,50)
  d$odds_ratio <- c(1.2,1.6,1.1,2.1,1.0,1.7); d$or_low <- d$odds_ratio-.2; d$or_high <- d$odds_ratio+.3
  d$p_lrt <- c(.1,1e-5,.6,1e-6,.8,.002)
  d$high_n <- c(24,44,21,36,12,24); d$high_N <- rep(c(90,117),3); d$high_pct <- 100*d$high_n/d$high_N
  d$low_n <- c(17,4,16,0,12,2); d$low_N <- rep(c(86,34),3); d$low_pct <- 100*d$low_n/d$low_N
  # Every outcome has an out-of-fold LR AUC and a ROC panel (b-d).
  d$auc <- c(.52,.64,.5,.68,.48,.62); d$auc_low <- d$auc-.05; d$auc_high <- d$auc+.05; d$n_folds <- 5
  roc <- do.call(rbind,lapply(seq_len(nrow(d)),function(i) {
    x <- seq(0,1,length.out=21)
    data.frame(landmark_days=d$landmark_days[i],population="ihc_tested",outcome=d$outcome[i],fpr=x,tpr=pmin(1,x^.7),threshold=rev(x))
  }))
  caption <- "Figure 6 (alternate, tested patients). Synthetic. (A) ORs. (B) NE-positive IHC, (C) prostate-lineage loss and (D) AR loss: ROC curves."
  publish <- function(compiled=d,curves=roc,figure="06_ihc_validation_tested",population=compiled$population[1]) {
    write.csv(compiled,file.path(input,"figure6_compiled_data.csv"),row.names=FALSE,na="")
    write.csv(curves,file.path(input,"roc_points.csv"),row.names=FALSE,na="")
    paths <- file.path(input,c("figure6_compiled_data.csv","roc_points.csv"))
    jsonlite::write_json(list(schema_version=1L,status="complete",figure=figure,landmarks=c(0,180),
      config="both",caption=caption,tail_fraction=.2,population=population,outcomes=outcomes,
      files=data.frame(name=basename(paths),md5=unname(tools::md5sum(paths)))),
      file.path(input,"figure_manifest.json"),auto_unbox=TRUE)
  }
  publish()
  Sys.setenv(COMPASS_DATA_ROOT=file.path(root,"data"),COMPASS_FIGURE_DATA_ROOT=file.path(root,"cache"),
    COMPASS_FIG_ROOT=file.path(root,"exports"),COMPASS_MANUSCRIPT_FIG_ROOT=file.path(root,"figures"),
    COMPASS_FIGURE6_TESTING_ROOT=main_root,COMPASS_FIGURE_GROUPS="ihc_validation_tested")
  entry <- function(name,success=TRUE) {
    log <- file.path(root,paste0(name,".log"))
    status <- suppressWarnings(system2(file.path(R.home("bin"),"Rscript"),
      file.path("COMPASS/notebooks/figures",paste0(name,".R")),stdout=log,stderr=log))
    if(success && status!=0) stop(paste(readLines(log),collapse="\n"))
    if(!success) stopifnot(status!=0)
  }
  entry("final_figure_data_prep")
  prepared <- readRDS(file.path(root,"cache","ihc_validation_tested","prepared.rds"))
  stopifnot(nrow(prepared$tables$figure6_compiled_data)==6L,all(prepared$tables$figure6_compiled_data$population=="ihc_tested"),
    !"threshold" %in% names(prepared$tables$roc_points),!"threshold" %in% names(prepared$source_tables$roc_points),
    setequal(prepared$tables$roc_points$outcome,outcomes),nrow(prepared$tables$roc_points)==6L*21L)
  source("COMPASS/figures/figure_typography.R"); source("COMPASS/figures/reviewer_supplements.R")
  p <- figure6_tested_panels(prepared$tables)
  table_columns <- unique(ggplot2::layer_data(p$association$labels,2)$label)
  full_caption <- paste(figure6_tested_caption(prepared$manifest),collapse=" ")
  stopifnot(identical(names(p),c("association",paste0("roc_",outcomes))),
    identical(c(p$association$plot$labels$tag,vapply(p[-1],function(x) x$labels$tag,character(1),USE.NAMES=FALSE)),c("a","b","c","d")),
    identical(p$association$data$outcome,rep(outcomes,each=2)),
    # No IHC-testing rows: three outcome blocks, spaced like Figure 6's.
    identical(p$association$data$y,-(0:5)-.45*rep(0:2,each=2)),
    identical(table_columns,c("Events/N","OR (95% CI)","P (LRT)","Top 20%","Bottom 20%")),
    identical(as.character(p$association$plot$scales$get_scales("y")$labels),c("NE-positive IHC","Prostate-lineage loss","AR loss")),
    identical(vapply(p[-1],function(x) x$labels$title,character(1),USE.NAMES=FALSE),
      c("Documented NE-positive IHC","Prostate-lineage loss","AR loss")),
    grepl("(b) NE-positive IHC, (c) prostate-lineage loss and (d) AR loss",full_caption,fixed=TRUE),
    grepl("among patients with lineage-panel IHC.",full_caption,fixed=TRUE),
    # The main Figure 6 tables reject a tested export, and the reverse.
    inherits(try(figure6_v2_tables(prepared$source_tables),silent=TRUE),"try-error"))
  stopifnot(file.rename(main_root,paste0(main_root,".hidden")))
  entry("run_figure_render")
  pdf <- file.path(root,"figures","main","06_ihc_validation_tested.pdf")
  bundle <- file.path(root,"figures","manuscript_data","main","06_ihc_validation_tested")
  stopifnot(file.info(pdf)$size>1000,!file.exists(file.path(root,"figures","main","06_ihc_validation.pdf")),
    file.exists(file.path(root,"figures_data","main","ihc_validation_tested",c("figure6_compiled_data.csv","roc_points.csv","caption.txt"))),
    file.exists(file.path(bundle,"caption.txt")),
    !any(grepl("threshold",unlist(lapply(list.files(bundle,pattern="[.]csv$",recursive=TRUE,full.names=TRUE),
      function(f) names(read.csv(f,check.names=FALSE)))))))
  stopifnot(file.rename(paste0(main_root,".hidden"),main_root))
  # Another tested cohort renders with its own wording.
  full <- transform(d,population="full_panel"); publish(full,transform(roc,population="full_panel")); entry("final_figure_data_prep")
  prepared <- readRDS(file.path(root,"cache","ihc_validation_tested","prepared.rds"))
  stopifnot(grepl("among patients with a full lineage panel.",paste(figure6_tested_caption(prepared$manifest),collapse=" "),fixed=TRUE))
  # Refused: all-scored rows, mixed populations, a missing outcome, unequal cohorts, a missing curve, the main
  # figure's manifest, inconsistent counts and edited files.
  publish(transform(d,population="all_scored"),transform(roc,population="all_scored")); entry("final_figure_data_prep",success=FALSE)
  bad <- d; bad$population[1] <- "ne_tested"; publish(bad); entry("final_figure_data_prep",success=FALSE)
  publish(d[d$outcome!="ar_loss",]); entry("final_figure_data_prep",success=FALSE)
  bad <- d; bad$n[d$outcome=="ar_loss" & d$landmark_days==0] <- 400; publish(bad); entry("final_figure_data_prep",success=FALSE)
  publish(curves=roc[roc$outcome!="pr_loss",]); entry("final_figure_data_prep",success=FALSE)
  publish(figure="06_ihc_validation"); entry("final_figure_data_prep",success=FALSE)
  bad <- d; bad$events[1] <- bad$n[1]+1; publish(bad); entry("final_figure_data_prep",success=FALSE)
  publish(); write("",file.path(input,"roc_points.csv"),append=TRUE); entry("final_figure_data_prep",success=FALSE)
  publish(); entry("final_figure_data_prep")
  message("Alternate Figure 6 (tested patients) workflow passed")
})
