# Both entry stages must override inherited alternate-variant configuration.
source("COMPASS/figures/COMPASS_generate_figures_pipeline.R")
source("COMPASS/figures/figure_workflow.R")
local({
  variables <- c("COMPASS_SUBTYPE_LABEL_VARIANT","COMPASS_FIGURE_GROUPS","COMPASS_MEAN_AUC_DISPLAY")
  previous <- Sys.getenv(variables,unset=NA_character_)
  old <- options()
  on.exit({
    options(old)
    for(name in variables) if(is.na(previous[[name]])) Sys.unsetenv(name) else
      do.call(Sys.setenv,setNames(list(previous[[name]]),name))
  })
  for(stage in c("prepare","render")) for(inherited in c("default","both","w_avpc_adj")) {
    Sys.setenv(COMPASS_SUBTYPE_LABEL_VARIANT=inherited,
      COMPASS_FIGURE_GROUPS="llm,transfer_survival,ihc_validation_v2")
    options(compass.subtype_label_variant="w_avpc_adj")
    env <- new.env(parent=globalenv())
    env$script_dir <- normalizePath("COMPASS/figures")
    env$FIGURE_STAGE <- stage
    # Dependencies are loaded above; replace only analysis execution with a recorder.
    env$source <- function(...) invisible(NULL)
    calls <- list()
    env$run_cached_figure_workflow <- function(config,pipeline_path,stage,...,groups) {
      calls[[length(calls)+1L]] <<- list(variant=subtype_label_variant(),stage=stage,
        config=config,groups=groups,bundle=manuscript_bundle_root(config))
      invisible(list())
    }
    sys.source("COMPASS/figures/figure_run.R",envir=env)
    stopifnot(length(calls)==1L,calls[[1]]$variant=="default",calls[[1]]$stage==stage,
      identical(env$SUBTYPE_LABEL_VARIANTS_RUN,"default"),
      Sys.getenv("COMPASS_SUBTYPE_LABEL_VARIANT")=="default",
      subtype_label_column()=="primary_label",subtype_variant_subdir()=="",
      setequal(calls[[1]]$groups,c("llm","transfer_survival","ihc_validation_v2")),
      !grepl("w_avpc_adj",calls[[1]]$bundle,fixed=TRUE),
      !grepl("w_avpc_adj",calls[[1]]$config$manuscript_fig_root,fixed=TRUE))
  }
})
cat("Alternate subtype variant disabled for both stages and all inherited settings.\n")
