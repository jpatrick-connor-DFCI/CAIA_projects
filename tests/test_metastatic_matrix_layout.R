source("COMPASS/figures/COMPASS_generate_figures_pipeline.R")
source("COMPASS/figures/figure_workflow.R")
source("COMPASS/figures/figure_supplements.R")
local({
  root <- tempfile("matrix-layout-",tmpdir="/private/tmp"); dir.create(root)
  on.exit(unlink(root,recursive=TRUE))
  old_options <- options(compass.figure_data_manifest=list(metastatic_labels=file.path(root,"labels.rds")))
  on.exit(options(old_options),add=TRUE)
  old_extra <- Sys.getenv("COMPASS_METASTATIC_EXTRA_PANELS",unset=NA_character_)
  Sys.setenv(COMPASS_METASTATIC_EXTRA_PANELS="0")
  on.exit(if(is.na(old_extra)) Sys.unsetenv("COMPASS_METASTATIC_EXTRA_PANELS") else
    Sys.setenv(COMPASS_METASTATIC_EXTRA_PANELS=old_extra),add=TRUE)
  labels <- tibble(DFCI_MRN=as.character(1:8),
    ADT_LABEL=rep(c("Local","Metastatic"),4),
    LLM_LABEL=c("Local","Local","Metastatic","Metastatic","Local",NA,"Metastatic","Local"),
    REGEX_MAX_ANY=c("Local","Metastatic","Local","Metastatic",NA,"Local","Metastatic","Local"),
    ANCHOR_DELTA_DAYS=0,ANALYSIS_ANCHOR_DATE="2020-01-01")
  saveRDS(labels,file.path(root,"labels.rds"))
  # Isolate layout from the optional Parquet backend.
  figure_read_parquet <- readRDS
  renderer <- render_metastatic_supplements
  environment(renderer) <- environment()
  output <- Sys.getenv("COMPASS_MATRIX_REVIEW_DIR",file.path(root,"figures"))
  dir.create(output,recursive=TRUE,showWarnings=FALSE)
  captured <- list()
  scenes <- prepare_figure_scenes(file.path(root,"data"),"square-matrices",function()
    renderer(list(),tibble(DFCI_MRN=1:8),
      save_panel=function(p,stem,width,height) {
        captured[[stem]] <<- p
        if(stem=="adt_labels_adt_vs_llm") stopifnot(width==5.5,height<4.5) else stopifnot(width==7,height==6)
        pair <- metastatic_label_pairs()[[sub("^adt_labels_","",stem)]]
        counts <- metastatic_pair_counts(labels,pair[1],pair[2])
        stopifnot(nrow(p$data)==4,sum(p$data$n)==counts$paired,
          identical(p$data$fraction,counts$counts$fraction))
        built <- ggplot_build(p)
        stopifnot(isTRUE(all.equal(p$coordinates$aspect(built$layout$panel_params[[1]]),1)))
        getOption("compass.figure_capture")(p,file.path(output,stem),width,height,stem)
      },notify=function(...) NULL))
  stopifnot(length(scenes$scenes)==length(metastatic_label_pairs()),setequal(names(captured),metastatic_supplement_stems()))
  for(scene in scenes$scenes) {
    if(scene$stem=="adt_labels_adt_vs_llm") stopifnot(scene$width==5.5,scene$height<4.5) else stopifnot(scene$width==7,scene$height==6)
    render_figure_scene(scene,scenes$signature,120,FALSE)
  }
  stopifnot(all(file.exists(file.path(output,paste0(metastatic_supplement_stems(),".pdf")))),
    length(list.files(output,pattern="rds$",recursive=TRUE))==0)
})
cat("Label matrices: compact S2, square cells, unchanged counts/fractions and cached rendering passed.\n")
