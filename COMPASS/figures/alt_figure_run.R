# Alternative manuscript figures: the same data as the standard set, redrawn in one style for Nature Cancer.
# Sourced by notebooks/figures/alt_final_figure_data_prep.R (prepare) and alt_run_figure_render.R (render),
# which set `script_dir` and `FIGURE_STAGE`. The standard scripts must have run first: this set reads the
# checksummed tables they publish and never writes to their folders.
#
#   COMPASS_ALT_FIGURES       comma-separated subset, e.g. figure3,S8 (default: all)
#   COMPASS_ALT_SOURCE_ROOT   standard figure folder with manuscript_data/ (default <figures>/ADT_figures)
#   COMPASS_ALT_FIG_ROOT      output PDFs and manuscript_data/ (default <figures>/ADT_figures_alt)
#                             preparation cache in <that>_data
#   COMPASS_METASTATIC_TRANSFER_UNION_ROOT   notebook 04's two-definition metastatic export (S7)
#   COMPASS_CLINICAL_BASELINES_DETAIL_ROOT   notebook 04's adjusted hazard ratios and risk grid (S9)
#   COMPASS_NE_SPECIFICITY_ROOT              notebook 05_NE_specificity's odds ratios (Figure 6, tested-only and alteration rows)

for (alt_file in c("figure_typography", "manuscript_data", "alt_figure_style", "alt_figure_data", "alt_main_figures", "alt_supplement_figures"))
  source(file.path(script_dir, paste0(alt_file, ".R")))

alt_env <- function(name, default) { value <- Sys.getenv(name); path.expand(sub("/+$", "", if (nzchar(value)) value else default)) }
ALT_CONFIG <- local({
  figures <- alt_env("COMPASS_FIG_ROOT", "/data/gusev/USERS/jpconnor/figures/CAIA/COMPASS")
  data <- alt_env("COMPASS_DATA_ROOT", "/data/gusev/USERS/jpconnor/data/CAIA/COMPASS")
  transfer <- alt_env("COMPASS_FEDERATED_TRANSFER_NO_DFCI",
    file.path(alt_env("COMPASS_RHINO_ROOT", file.path(data, "rhino_data_v3")), "federated_transfer_adt_no_DFCI"))
  out <- alt_env("COMPASS_ALT_FIG_ROOT", file.path(figures, "ADT_figures_alt"))
  list(source_root = alt_env("COMPASS_ALT_SOURCE_ROOT", alt_env("COMPASS_MANUSCRIPT_FIG_ROOT", file.path(figures, "ADT_figures"))),
    fig_root = out, data_root = paste0(out, "_data"),
    metastatic_union_root = alt_env("COMPASS_METASTATIC_TRANSFER_UNION_ROOT", file.path(transfer, "metastatic_transfer_union")),
    clinical_detail_root = alt_env("COMPASS_CLINICAL_BASELINES_DETAIL_ROOT", file.path(transfer, "clinical_baselines_detail")),
    ne_specificity_root = alt_env("COMPASS_NE_SPECIFICITY_ROOT", file.path(alt_env("COMPASS_FIGURE6_TESTING_ROOT",
      file.path(data, "text_interpretation", "post_landmark", "figure_6_testing")), "ne_specificity")))
})
if (identical(normalizePath(ALT_CONFIG$fig_root, mustWork = FALSE), normalizePath(ALT_CONFIG$source_root, mustWork = FALSE)))
  stop("COMPASS_ALT_FIG_ROOT must differ from the standard figure folder")

ALT_WANTED <- local({
  want <- trimws(strsplit(Sys.getenv("COMPASS_ALT_FIGURES"), ",", fixed = TRUE)[[1]]); want <- want[nzchar(want)]
  unknown <- setdiff(want, names(ALT_FIGURES))
  if (length(unknown)) stop("Unknown COMPASS_ALT_FIGURES: ", paste(unknown, collapse = ", "), ". Choose from ",
    paste(names(ALT_FIGURES), collapse = ", "))
  if (length(want)) want else names(ALT_FIGURES)
})

alt_render_figure <- function(figure, config) {
  tables <- alt_load_figure(figure, config)
  if (is.null(tables)) return(FALSE)
  drawn <- get(if (startsWith(figure, "S")) paste0("alt_figure_", figure) else paste0("alt_", figure), mode = "function")(tables)
  spec <- ALT_FIGURES[[figure]]; folder <- file.path(config$fig_root, spec$section)
  dir.create(folder, recursive = TRUE, showWarnings = FALSE)
  alt_save_page(drawn$page, file.path(folder, paste0(spec$file, ".pdf")))
  writeLines(enc2utf8(drawn$caption), file.path(alt_table_dir(figure, config), "caption.txt"), useBytes = TRUE)
  alt_publish_manuscript(figure, config, tables$manifest)
  # Keep retired PDFs out of the active set when rendering into a previous output folder.
  retired <- switch(figure, S3 = "S2_llm_metastatic_vs_adt_intent.pdf", figure5 = "S11_transfer_follow_up_and_quartiles.pdf")
  if (!is.null(retired)) {
    old <- file.path(config$fig_root, "supplement", retired)
    if (file.exists(old)) {
      archive <- file.path(config$data_root, "retired")
      dir.create(archive, recursive = TRUE, showWarnings = FALSE)
      if (!file.rename(old, file.path(archive, paste0(alt_md5(old), "_", retired))))
        stop("Could not archive ", old)
    }
  }
  TRUE
}

local({
  stage <- match.arg(FIGURE_STAGE, c("prepare", "render"))
  if (stage == "render") {                       # text is measured on the open device, so it must have Arial
    grDevices::cairo_pdf(tempfile(fileext = ".pdf"), family = FIGURE_FONT); device <- grDevices::dev.cur()
    on.exit(if (device %in% grDevices::dev.list()) grDevices::dev.off(device))
  }
  step <- if (stage == "prepare") alt_prepare_figure else alt_render_figure
  problems <- character(); done <- character(); skipped <- character()
  for (figure in ALT_WANTED) {
    ok <- tryCatch(step(figure, ALT_CONFIG), error = function(e) { problems[[figure]] <<- conditionMessage(e); NA })
    if (isTRUE(ok)) done <- c(done, figure) else if (isFALSE(ok)) skipped <- c(skipped, figure)
  }
  message("Alternative figures, ", stage, ": ", if (length(done)) paste(done, collapse = ", ") else "none", " -> ",
    if (stage == "prepare") ALT_CONFIG$data_root else ALT_CONFIG$fig_root)
  if (length(skipped)) message("Not available: ", paste(skipped, collapse = ", "), if (stage == "render")
    ". Run alt_final_figure_data_prep.R first." else paste0(". Standard figures come from ", ALT_CONFIG$source_root,
    "/manuscript_data (run_figure_render.R); S7 from ", ALT_CONFIG$metastatic_union_root, " and S9 also from ",
    ALT_CONFIG$clinical_detail_root, " (notebook 04)."))
  if (length(problems)) stop("Failed: ", paste(names(problems), problems, sep = ": ", collapse = "\n"), call. = FALSE)
  if (!length(done)) stop("No alternative figure was ", if (stage == "prepare") "prepared" else "rendered", call. = FALSE)
})
