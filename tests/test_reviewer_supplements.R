# Synthetic end-to-end S7 supplement: Rscript tests/test_reviewer_supplements.R
# (S8, the AVPC-criteria supplement, was retired 2026-12-16.)
local({
  root <- tempfile("reviewer-supplements-",tmpdir=Sys.getenv("COMPASS_TEST_OUTPUT_ROOT",tempdir()))
  dir.create(root)
  if(Sys.getenv("COMPASS_TEST_KEEP_OUTPUT")=="1") message("Synthetic S7 figure: ",root)
  else on.exit(unlink(root,recursive=TRUE))
  # Notebook 04 (manuscript) exports S7 next to the transfer outputs; no figure reads the testing notebooks.
  inputs <- file.path(root,"transfer")
  s7_dir <- file.path(inputs,"metastatic_transfer")
  dir.create(s7_dir,recursive=TRUE)
  cohorts <- c("Full","Metastatic (LLM)","Metastatic (ADT intent)","Metastatic at landmark")
  s7 <- expand.grid(model_family=c("elastic_net_cox","xgboost_cox","dynamic_deephit"),landmark_days=c(0,180),
    endpoint=c("platinum","nepc_t1_t2_t3","avpc","nepc_t1"),cohort=cohorts,stringsAsFactors=FALSE)
  s7$n <- ifelse(s7$cohort=="Full",2200,1200); s7$events <- ifelse(s7$cohort=="Full",150,120)
  s7$mean_auc <- .7-.03*match(s7$cohort,cohorts); s7$lower <- s7$mean_auc-.06; s7$upper <- s7$mean_auc+.06
  s7$uno_c <- s7$mean_auc
  # One cell under the event floor: estimates missing, drawn as n/e.
  low <- s7$model_family=="dynamic_deephit" & s7$endpoint=="nepc_t1_t2_t3" & s7$cohort=="Metastatic at landmark" & s7$landmark_days==180
  s7$events[low] <- 8; s7[low,c("mean_auc","lower","upper","uno_c")] <- NA
  tables <- list(metastatic_mean_auc=s7)
  publish <- function() {
    for(name in names(tables)) write.csv(tables[[name]],file.path(s7_dir,paste0(name,".csv")),row.names=FALSE,na="")
    paths <- file.path(s7_dir,paste0(names(tables),".csv"))
    jsonlite::write_json(list(schema_version=1L,status="complete",figure="S7_metastatic_transfer",landmarks=c(0,180),
      config="both",n_bootstrap=50L,min_events=10L,
      files=data.frame(name=basename(paths),md5=unname(tools::md5sum(paths)))),
      file.path(s7_dir,"figure_manifest.json"),auto_unbox=TRUE)
  }
  publish()
  Sys.setenv(COMPASS_DATA_ROOT=file.path(root,"data"),COMPASS_FIGURE_DATA_ROOT=file.path(root,"cache"),
    COMPASS_FIG_ROOT=file.path(root,"exports"),COMPASS_MANUSCRIPT_FIG_ROOT=file.path(root,"figures"),
    COMPASS_METASTATIC_TRANSFER_ROOT=s7_dir,COMPASS_FIGURE_GROUPS="metastatic_transfer")
  entry <- function(name,success=TRUE) {
    log <- file.path(root,paste0(name,".log"))
    status <- suppressWarnings(system2(file.path(R.home("bin"),"Rscript"),
      file.path("COMPASS/notebooks/figures",paste0(name,".R")),stdout=log,stderr=log))
    if(success && status!=0) stop(paste(readLines(log),collapse="\n"))
    if(!success) stopifnot(status!=0)
  }
  entry("final_figure_data_prep")
  stopifnot(!dir.exists(file.path(root,"figures")))
  s7_prepared <- readRDS(file.path(root,"cache","metastatic_transfer","prepared.rds"))
  # S7 keeps 3 families x 3 endpoints x 4 cohorts x 2 landmarks; nepc_t1 is in the source table only.
  stopifnot(nrow(s7_prepared$tables$metastatic_mean_auc)==72L,
    !"nepc_t1" %in% s7_prepared$tables$metastatic_mean_auc$endpoint,
    nrow(s7_prepared$source_tables$metastatic_mean_auc)==96L,
    sum(is.na(s7_prepared$tables$metastatic_mean_auc$mean_auc))==1L)
  source("COMPASS/figures/figure_typography.R"); source("COMPASS/figures/reviewer_supplements.R")
  panels <- metastatic_transfer_panels(s7_prepared$tables)
  # One shared x-axis title under the stack (no per-panel x titles); endpoint strips and legend on panel a only.
  stopifnot(identical(vapply(panels,function(p) p$labels$tag,character(1)),c("a","b","c")),
    all(vapply(panels,function(p) is.null(p$labels$x),logical(1))),
    !inherits(panels[[1]]$theme$strip.text,"element_blank"),
    all(vapply(panels[-1],function(p) inherits(p$theme$strip.text,"element_blank"),logical(1))),
    identical(vapply(panels,function(p) p$theme$legend.position,character(1)),c("top","none","none")))
  # Render works from the snapshot with the notebook inputs offline.
  stopifnot(file.rename(inputs,paste0(inputs,".hidden")))
  entry("run_figure_render")
  name <- "S7_metastatic_transfer"
  pdf <- file.path(root,"figures","supplement",paste0(name,".pdf"))
  bundle <- file.path(root,"figures","manuscript_data","supplement",name)
  registry <- read.csv(file.path(bundle,"manifest.csv"))
  stopifnot(file.info(pdf)$size>1000,file.exists(file.path(bundle,"caption.txt")),
    identical(registry$md5,unname(tools::md5sum(file.path(bundle,registry$file)))),
    !length(list.files(file.path(root,"figures","supplement"),recursive=FALSE,pattern="[.](csv|txt|json|md)$")))
  stopifnot(file.exists(file.path(root,"figures_data","supplement","metastatic_transfer",
    c("metastatic_mean_auc.csv","caption.txt","provenance.json"))))
  before <- file.info(pdf)$mtime
  entry("run_figure_render"); stopifnot(identical(before,file.info(pdf)$mtime))
  stopifnot(file.rename(paste0(inputs,".hidden"),inputs))
  # Changed or incomplete exports are refused.
  write("",file.path(s7_dir,"metastatic_mean_auc.csv"),append=TRUE)
  entry("final_figure_data_prep",success=FALSE)
  tables$metastatic_mean_auc <- s7[!(s7$model_family=="dynamic_deephit" & s7$cohort=="Full"),]; publish()
  entry("final_figure_data_prep",success=FALSE)
  tables$metastatic_mean_auc <- s7; publish()
  entry("final_figure_data_prep")
  message("S7 reviewer supplement workflow passed")
})
