# Synthetic end-to-end Supplementary Figure S10 (notebook 04 score-driver export, panels a-b,
# written as S10_score_drivers.pdf):
# Rscript tests/test_score_drivers_figure.R
local({
  root <- tempfile("score-drivers-",tmpdir=Sys.getenv("COMPASS_TEST_OUTPUT_ROOT",tempdir()))
  dir.create(root)
  if(Sys.getenv("COMPASS_TEST_KEEP_OUTPUT")=="1") message("Synthetic S10 figure: ",root)
  else on.exit(unlink(root,recursive=TRUE))
  input <- file.path(root,"transfer","score_drivers")
  dir.create(input,recursive=TRUE)
  set.seed(1)
  endpoints <- c("nepc_t1_t2_t3","avpc","platinum")
  counts <- data.frame(endpoint=endpoints,n_cases=c(34,117,158),n_flagged_cases=c(14,45,83),n_event_free=c(2169,2074,2039))
  features <- c("ALP__max","ALP__delta","age","EOS__delta","PSA__last","DBP__min","MCHC__delta","LYM__delta","PSA__max",
    "TESTO__last","MCV__delta","NEU__max")
  flabels <- c("Alkaline phosphatase (max)","Alkaline phosphatase (change)","Age","Eosinophils (change)","PSA (last)",
    "Diastolic blood pressure (min)","MCHC (change)","Lymphocytes (change)","PSA (max)","Testosterone (last)",
    "MCV (change)","Neutrophils (max)")
  m <- merge(counts[,1:3],data.frame(rank=seq_along(features),feature=features,label=flabels))
  m$lab <- sub("__.*","",m$feature)
  m$mean_abs_shap <- .5/m$rank^.6 + runif(nrow(m),0,.03); m$mean_shap <- m$mean_abs_shap*runif(nrow(m),-.5,.9)
  m$pct_positive <- 50
  labs <- c("ALP","ALT","EOS","NEU","AST","PLT","PSA","RDW","age")
  llabels <- c("Alkaline phosphatase","ALT","Eosinophils","Neutrophils","AST","Platelets","PSA","RDW","Age")
  rows <- c(labs,"All other inputs","Score gap (total)"); rlabels <- c(llabels,"All other inputs","Score gap (total)")
  g <- do.call(rbind,lapply(endpoints,function(ep) do.call(rbind,lapply(
    c("All cases","Caught cases","Missed cases","Flagged without event"),function(group) {
      x <- rnorm(length(rows)-1,.02,.08); x[1] <- x[1]+.3
      d <- c(x,sum(x)); w <- c(rep(.07,length(x)),.25)
      n <- c(`All cases`=counts$n_cases[counts$endpoint==ep],`Caught cases`=counts$n_flagged_cases[counts$endpoint==ep],
        `Missed cases`=counts$n_cases[counts$endpoint==ep]-counts$n_flagged_cases[counts$endpoint==ep],`Flagged without event`=420)[[group]]
      data.frame(endpoint=ep,group=group,n_group=n,n_event_free=counts$n_event_free[counts$endpoint==ep],
        row_type=ifelse(rows=="Score gap (total)","total",ifelse(rows=="All other inputs","remainder","lab")),
        lab=rows,label=rlabels,mean_group=d,mean_event_free=0,difference=d,ci_lo=d-w,ci_hi=d+w)
    }))))
  publish <- function(gap=g,landmarks=180) {
    paths <- file.path(input,c("score_driver_magnitude.csv","score_driver_gap.csv"))
    write.csv(m,paths[1],row.names=FALSE,na=""); write.csv(gap,paths[2],row.names=FALSE,na="")
    jsonlite::write_json(list(schema_version=1L,status="complete",figure="S10_score_drivers",landmarks=I(landmarks),config="both",
      model_family="xgboost_cox",flag_quantile=.8,n_bootstrap=1000L,seed=0L,min_n=5L,n_features=12L,n_labs=8L,
      risk_sets=list(nepc_t1_t2_t3=list(n=2203L,events=34L),avpc=list(n=2191L,events=117L),platinum=list(n=2197L,events=158L)),
      files=data.frame(name=basename(paths),md5=unname(tools::md5sum(paths)))),
      file.path(input,"figure_manifest.json"),auto_unbox=TRUE)
  }
  publish()
  # The default input is <transfer no-DFCI>/score_drivers, as notebook 04 writes it.
  Sys.setenv(COMPASS_DATA_ROOT=file.path(root,"data"),COMPASS_FIGURE_DATA_ROOT=file.path(root,"cache"),
    COMPASS_FIG_ROOT=file.path(root,"exports"),COMPASS_MANUSCRIPT_FIG_ROOT=file.path(root,"figures"),
    COMPASS_FEDERATED_TRANSFER_NO_DFCI=file.path(root,"transfer"),COMPASS_FIGURE_GROUPS="score_drivers")
  Sys.unsetenv("COMPASS_SCORE_DRIVERS_ROOT")
  entry <- function(name,success=TRUE) {
    log <- file.path(root,paste0(name,".log"))
    status <- suppressWarnings(system2(file.path(R.home("bin"),"Rscript"),
      file.path("COMPASS/notebooks/figures",paste0(name,".R")),stdout=log,stderr=log))
    if(success && status!=0) stop(paste(readLines(log),collapse="\n"))
    if(!success) stopifnot(status!=0)
    readLines(log)
  }
  entry("final_figure_data_prep")
  stopifnot(!dir.exists(file.path(root,"figures")))
  prepared <- readRDS(file.path(root,"cache","score_drivers","prepared.rds"))
  stopifnot(nrow(prepared$tables$score_driver_magnitude)==36L,nrow(prepared$tables$score_driver_gap)==132L,
    identical(unique(prepared$tables$score_driver_gap$endpoint),endpoints))
  log <- entry("run_figure_render")
  stopifnot(!any(grepl("Warning",log)))
  pdf <- file.path(root,"figures","supplement","S10_score_drivers.pdf")
  stopifnot(file.exists(pdf),file.size(pdf)>5000)
  stopifnot(all(file.exists(file.path(root,"figures_data","supplement","score_drivers",
    c("score_driver_magnitude.csv","score_driver_gap.csv","caption.txt","provenance.json")))))
  caption <- readLines(file.path(root,"figures_data","supplement","score_drivers","caption.txt"))
  stopifnot(grepl("^Supplementary Figure S10",caption[1]),any(grepl("NEPC (t1–t3) 34 events/2,203 patients",caption,fixed=TRUE)),
    any(grepl("1,000 bootstrap",caption,fixed=TRUE)))
  if(Sys.getenv("COMPASS_TEST_KEEP_OUTPUT")=="1") file.copy(pdf,file.path(Sys.getenv("COMPASS_TEST_OUTPUT_ROOT",tempdir()),"S10_score_drivers.pdf"),overwrite=TRUE)
  # Rows that do not add up, a two-landmark manifest and a changed table are all refused.
  bad <- g; bad$difference[1] <- bad$difference[1]+.5; publish(bad); entry("final_figure_data_prep",success=FALSE)
  publish(landmarks=c(0,180)); entry("final_figure_data_prep",success=FALSE)
  publish(); write("",file.path(input,"score_driver_gap.csv"),append=TRUE); entry("final_figure_data_prep",success=FALSE)
  message("S10 score drivers workflow passed")
})
