# Draw the alternative figure set (PDF) from the tables alt_final_figure_data_prep.R prepared.
# Settings are at the top of COMPASS/figures/alt_figure_run.R.
FIGURE_STAGE <- "render"
script_dir <- local({
  frames <- Filter(function(path) is.character(path) && length(path) == 1L && nzchar(path),
    lapply(sys.frames(), function(frame) frame$ofile))
  path <- if (length(frames)) tail(frames, 1L)[[1L]] else
    sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L])
  if (is.na(path)) file.path(Sys.getenv("CAIA_PROJECT_ROOT", "/data/gusev/USERS/jpconnor/code/CAIA"),
    "COMPASS", "figures") else normalizePath(file.path(dirname(normalizePath(gsub("~+~", " ", path, fixed = TRUE),
    mustWork = TRUE)), "..", "..", "figures"), mustWork = TRUE)
})
source(file.path(script_dir, "alt_figure_run.R"))
