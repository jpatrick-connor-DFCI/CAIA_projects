# Synthetic end-to-end S7/S8 supplements: Rscript tests/test_reviewer_supplements.R
local({
  root <- tempfile("reviewer-supplements-",tmpdir=Sys.getenv("COMPASS_TEST_OUTPUT_ROOT",tempdir()))
  dir.create(root)
  if(Sys.getenv("COMPASS_TEST_KEEP_OUTPUT")=="1") message("Synthetic S7/S8 figures: ",root)
  else on.exit(unlink(root,recursive=TRUE))
  inputs <- file.path(root,"reviewer_v3_data")
  s7_dir <- file.path(inputs,"04_metastatic_transfer"); s8_dir <- file.path(inputs,"07_avpc_criteria")
  dir.create(s7_dir,recursive=TRUE); dir.create(s8_dir,recursive=TRUE)
  cohorts <- c("Full","Metastatic (LLM)","Metastatic (ADT intent)","Metastatic at landmark")
  s7 <- expand.grid(model_family=c("elastic_net_cox","xgboost_cox","dynamic_deephit"),landmark_days=c(0,180),
    endpoint=c("platinum","nepc_t1_t2_t3","avpc","nepc_t1"),cohort=cohorts,stringsAsFactors=FALSE)
  s7$n <- ifelse(s7$cohort=="Full",2200,1200); s7$events <- ifelse(s7$cohort=="Full",150,120)
  s7$mean_auc <- .7-.03*match(s7$cohort,cohorts); s7$lower <- s7$mean_auc-.06; s7$upper <- s7$mean_auc+.06
  s7$uno_c <- s7$mean_auc
  # One cell under the event floor: estimates missing, drawn as n/e.
  low <- s7$model_family=="dynamic_deephit" & s7$endpoint=="nepc_t1_t2_t3" & s7$cohort=="Metastatic at landmark" & s7$landmark_days==180
  s7$events[low] <- 8; s7[low,c("mean_auc","lower","upper","uno_c")] <- NA
  # Exact combinations first; per-criterion counts are derived from them, as notebook 07 does.
  patterns <- data.frame(pattern=c("C4","C1","C1+C4","C7","C3","C3+C4+C7","C5"),cases=c(6,4,2,2,1,1,1),
    n_criteria=c(1,1,2,1,1,3,1))
  members <- strsplit(patterns$pattern,"+",fixed=TRUE)
  counts <- data.frame(criterion=c(paste0("C",1:7),"C7 only"),
    cases=c(vapply(paste0("C",1:7),function(k) sum(patterns$cases[vapply(members,function(x) k %in% x,logical(1))]),numeric(1)),
      sum(patterns$cases[patterns$pattern=="C7"])),total_cases=sum(patterns$cases))
  perf <- expand.grid(endpoint=c("AVPC (strict)","AVPC without C7-only",paste0("C",1:7)),landmark_days=c(0,180),
    stringsAsFactors=FALSE)
  perf$n <- 2200; perf$events <- 40; perf$mean_auc <- .68; perf$lower <- .6; perf$upper <- .76; perf$uno_c <- .66
  perf$excluded <- 0
  perf[perf$endpoint=="C7" & perf$landmark_days==180,c("events","mean_auc","lower","upper")] <- list(3,NA,NA,NA)
  tables <- list(s7=list(metastatic_mean_auc=s7),
    s8=list(avpc_criterion_counts=counts,avpc_criterion_patterns=patterns,transfer_by_avpc_criterion=perf))
  publish <- function() {
    write_one <- function(dir,set,figure,extra) {
      for(name in names(set)) write.csv(set[[name]],file.path(dir,paste0(name,".csv")),row.names=FALSE,na="")
      paths <- file.path(dir,paste0(names(set),".csv"))
      jsonlite::write_json(c(list(schema_version=1L,status="complete",figure=figure,landmarks=c(0,180),config="both",
        n_bootstrap=50L,min_events=10L),extra,
        list(files=data.frame(name=basename(paths),md5=unname(tools::md5sum(paths))))),
        file.path(dir,"figure_manifest.json"),auto_unbox=TRUE)
    }
    write_one(s7_dir,tables$s7,"S7_metastatic_transfer",list())
    write_one(s8_dir,tables$s8,"S8_avpc_criteria",list(n_avpc_cases=counts$total_cases[1]))
  }
  publish()
  Sys.setenv(COMPASS_DATA_ROOT=file.path(root,"data"),COMPASS_FIGURE_DATA_ROOT=file.path(root,"cache"),
    COMPASS_FIG_ROOT=file.path(root,"exports"),COMPASS_MANUSCRIPT_FIG_ROOT=file.path(root,"figures"),
    COMPASS_REVIEWER_V3_DATA_ROOT=inputs,COMPASS_FIGURE_GROUPS="metastatic_transfer,avpc_criteria")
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
  s8_prepared <- readRDS(file.path(root,"cache","avpc_criteria","prepared.rds"))
  # S7 keeps 3 families x 3 endpoints x 4 cohorts x 2 landmarks; nepc_t1 is in the source table only.
  stopifnot(nrow(s7_prepared$tables$metastatic_mean_auc)==72L,
    !"nepc_t1" %in% s7_prepared$tables$metastatic_mean_auc$endpoint,
    nrow(s7_prepared$source_tables$metastatic_mean_auc)==96L,
    sum(is.na(s7_prepared$tables$metastatic_mean_auc$mean_auc))==1L,
    nrow(s8_prepared$tables$transfer_by_criterion)==10L,
    setequal(s8_prepared$tables$transfer_by_criterion$outcome,c("avpc","c1","c3","c4","c7")),
    identical(s8_prepared$tables$criterion_patterns$cases,sort(s8_prepared$tables$criterion_patterns$cases,decreasing=TRUE)))
  source("COMPASS/figures/figure_typography.R"); source("COMPASS/figures/reviewer_supplements.R")
  stopifnot(identical(vapply(metastatic_transfer_panels(s7_prepared$tables),function(p) p$labels$tag,character(1)),
    c("a","b","c")))
  p8 <- avpc_criteria_panels(s8_prepared$tables)
  stopifnot(identical(c(p8$counts$labels$tag,p8$bars$labels$tag,p8$transfer$plot$labels$tag),c("a","b","c")),
    identical(levels(p8$bars$data$pattern),s8_prepared$tables$criterion_patterns$pattern))
  # Panel b draws only the 10 most frequent combinations; the table keeps all of them.
  many <- data.frame(pattern=paste0("C",c(1:7,"1+C2","1+C3","1+C4","1+C5","1+C6")),cases=12:1,
    n_criteria=c(rep(1,7),rep(2,5)))
  top <- avpc_criterion_upset_panels(many)
  stopifnot(identical(levels(top$bars$data$pattern),many$pattern[1:10]),
    identical(levels(top$matrix$data$pattern),many$pattern[1:10]))
  # Render works from the snapshot with the notebook inputs offline.
  stopifnot(file.rename(inputs,paste0(inputs,".hidden")))
  entry("run_figure_render")
  for(name in c("S7_metastatic_transfer","S8_avpc_criteria")) {
    pdf <- file.path(root,"figures","supplement",paste0(name,".pdf"))
    bundle <- file.path(root,"figures","manuscript_data","supplement",name)
    registry <- read.csv(file.path(bundle,"manifest.csv"))
    stopifnot(file.info(pdf)$size>1000,file.exists(file.path(bundle,"caption.txt")),
      identical(registry$md5,unname(tools::md5sum(file.path(bundle,registry$file)))),
      !length(list.files(file.path(root,"figures","supplement"),recursive=FALSE,pattern="[.](csv|txt|json|md)$")))
  }
  stopifnot(file.exists(file.path(root,"figures_data","supplement","metastatic_transfer",
    c("metastatic_mean_auc.csv","caption.txt","provenance.json"))),
    file.exists(file.path(root,"figures_data","supplement","avpc_criteria",
    c("criterion_counts.csv","criterion_patterns.csv","transfer_by_criterion.csv","caption.txt"))))
  pdf <- file.path(root,"figures","supplement","S7_metastatic_transfer.pdf")
  before <- file.info(pdf)$mtime
  entry("run_figure_render"); stopifnot(identical(before,file.info(pdf)$mtime))
  stopifnot(file.rename(paste0(inputs,".hidden"),inputs))
  # Changed, incomplete or inconsistent exports are refused.
  write("",file.path(s7_dir,"metastatic_mean_auc.csv"),append=TRUE)
  entry("final_figure_data_prep",success=FALSE)
  tables$s7$metastatic_mean_auc <- s7[!(s7$model_family=="dynamic_deephit" & s7$cohort=="Full"),]; publish()
  entry("final_figure_data_prep",success=FALSE)
  tables$s7$metastatic_mean_auc <- s7; tables$s8$avpc_criterion_counts$cases[1] <- 99; publish()
  entry("final_figure_data_prep",success=FALSE)
  tables$s8$avpc_criterion_counts <- counts; publish()
  entry("final_figure_data_prep")
  message("S7/S8 reviewer supplement workflow passed")
})
