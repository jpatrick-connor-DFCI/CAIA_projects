# Synthetic end-to-end main Figure 6 v2 (notebook 05_IHC_v2 panels): Rscript tests/test_figure6_v2.R
local({
  root <- tempfile("figure6-v2-",tmpdir=Sys.getenv("COMPASS_TEST_OUTPUT_ROOT",tempdir()))
  dir.create(root)
  if(Sys.getenv("COMPASS_TEST_KEEP_OUTPUT")=="1") message("Synthetic Figure 6 v2: ",root)
  else on.exit(unlink(root,recursive=TRUE))
  input <- file.path(root,"figure_6_testing"); dir.create(input)
  outcomes <- c("ihc_tested","ne_ihc_positive","pr_loss","ar_loss")
  d <- expand.grid(landmark_days=c(0,180),outcome=outcomes,stringsAsFactors=FALSE)[,2:1]
  d$population <- "all_scored"; d$label <- "synthetic"; d$n <- 2200; d$events <- c(400,380,60,55)
  d$odds_ratio <- c(1.4,1.5,1.8,2.1); d$or_low <- d$odds_ratio-.2; d$or_high <- d$odds_ratio+.3; d$p_lrt <- c(1e-5,.002,.01,.2)
  d$high_n <- c(120,118,25,24); d$high_N <- 440; d$high_pct <- 100*d$high_n/d$high_N
  d$low_n <- c(50,48,4,3); d$low_N <- 441; d$low_pct <- 100*d$low_n/d$low_N
  d$auc <- c(.62,.64,.70,.73); d$auc_low <- d$auc-.04; d$auc_high <- d$auc+.04
  d$tte_n_scored <- d$n; d$tte_n <- 2150; d$tte_events <- d$events-10
  d$tte_hr_per_sd <- c(1.3,1.35,1.7,NA); d$tte_hr_low <- d$tte_hr_per_sd-.1; d$tte_hr_high <- d$tte_hr_per_sd+.2
  d$tte_p_lrt <- c(1e-4,.001,.02,NA); d$tte_c_index <- c(.6,.61,.69,.7); d$tte_c_low <- d$tte_c_index-.05
  d$tte_c_high <- d$tte_c_index+.05
  roc <- do.call(rbind,lapply(seq_len(nrow(d)),function(i) {
    x <- seq(0,1,length.out=21)
    data.frame(landmark_days=d$landmark_days[i],population="all_scored",outcome=d$outcome[i],fpr=x,tpr=pmin(1,x^.6),threshold=rev(x))
  }))
  roc <- rbind(roc,transform(roc[roc$outcome=="ne_ihc_positive",],population="ne_tested"))
  caption <- "Figure 6. Synthetic. (A) ORs. (B–E) ROC curves. (F) Time to event, as panel A. Tested independent of testing."
  publish <- function(compiled=d) {
    write.csv(compiled,file.path(input,"figure6_compiled_data.csv"),row.names=FALSE,na="")
    write.csv(roc,file.path(input,"roc_points.csv"),row.names=FALSE,na="")
    paths <- file.path(input,c("figure6_compiled_data.csv","roc_points.csv"))
    jsonlite::write_json(list(schema_version=1L,status="complete",figure="06_ihc_validation_v2",landmarks=c(0,180),
      config="both",caption=caption,tail_fraction=.2,files=data.frame(name=basename(paths),md5=unname(tools::md5sum(paths)))),
      file.path(input,"figure_manifest.json"),auto_unbox=TRUE)
  }
  publish()
  Sys.setenv(COMPASS_DATA_ROOT=file.path(root,"data"),COMPASS_FIGURE_DATA_ROOT=file.path(root,"cache"),
    COMPASS_FIG_ROOT=file.path(root,"exports"),COMPASS_MANUSCRIPT_FIG_ROOT=file.path(root,"figures"),
    COMPASS_FIGURE6_TESTING_ROOT=input,COMPASS_FIGURE_GROUPS="ihc_validation_v2")
  entry <- function(name,success=TRUE) {
    log <- file.path(root,paste0(name,".log"))
    status <- suppressWarnings(system2(file.path(R.home("bin"),"Rscript"),
      file.path("COMPASS/notebooks/figures",paste0(name,".R")),stdout=log,stderr=log))
    if(success && status!=0) stop(paste(readLines(log),collapse="\n"))
    if(!success) stopifnot(status!=0)
  }
  entry("final_figure_data_prep")
  prepared <- readRDS(file.path(root,"cache","ihc_validation_v2","prepared.rds"))
  stopifnot(nrow(prepared$tables$figure6_compiled_data)==8L,
    !"threshold" %in% names(prepared$tables$roc_points),!"threshold" %in% names(prepared$source_tables$roc_points),
    setequal(prepared$tables$roc_points$outcome,outcomes),
    nrow(prepared$tables$roc_points)==8L*21L)
  source("COMPASS/figures/figure_typography.R"); source("COMPASS/figures/reviewer_supplements.R")
  p <- figure6_v2_panels(prepared$tables)
  stopifnot(identical(c(p$association$plot$labels$tag,p$roc_ihc$labels$tag,p$roc_ne$labels$tag,
      p$roc_pr$labels$tag,p$roc_ar$labels$tag,p$survival$plot$labels$tag),c("a","b","c","d","e","f")),
    identical(p$association$data$outcome,rep(outcomes,each=2)),
    identical(p$survival$data$outcome,rep(outcomes,each=2)),
    identical(p$roc_pr$labels$title,"Prostate-lineage loss"),identical(p$roc_ar$labels$title,"AR loss"),
    grepl("(b–e)",paste(figure6_v2_caption(prepared$manifest),collapse=" "),fixed=TRUE),
    grepl("^Figure 6 \\(v2\\)\\.",figure6_v2_caption(prepared$manifest)[1]))
  stopifnot(file.rename(input,paste0(input,".hidden")))
  entry("run_figure_render")
  pdf <- file.path(root,"figures","main","06_ihc_validation_v2.pdf")
  bundle <- file.path(root,"figures","manuscript_data","main","06_ihc_validation_v2")
  stopifnot(file.info(pdf)$size>1000,!file.exists(file.path(root,"figures","main","06_ihc_validation.pdf")),
    file.exists(file.path(root,"figures_data","main","ihc_validation_v2",c("figure6_compiled_data.csv","roc_points.csv","caption.txt"))),
    file.exists(file.path(bundle,"caption.txt")),
    !any(grepl("threshold",unlist(lapply(list.files(bundle,pattern="[.]csv$",recursive=TRUE,full.names=TRUE),
      function(f) names(read.csv(f,check.names=FALSE)))))))
  stopifnot(file.rename(paste0(input,".hidden"),input))
  bad <- d; bad$tte_events[1] <- bad$events[1]+1; publish(bad); entry("final_figure_data_prep",success=FALSE)
  publish(d[-1,]); entry("final_figure_data_prep",success=FALSE)
  publish(d[d$outcome %in% c("ihc_tested","ne_ihc_positive"),]); entry("final_figure_data_prep",success=FALSE)
  publish(); write("",file.path(input,"roc_points.csv"),append=TRUE); entry("final_figure_data_prep",success=FALSE)
  message("Figure 6 v2 workflow passed")
})
