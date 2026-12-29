# Publication bundle: aggregate figure inputs and existing statistics only.
# Preparation snapshots these alongside the grobs; render can publish without
# patient data, model fitting, or access to the original analysis directories.
MANUSCRIPT_DATA_SCHEMA <- 1L

manuscript_bundle_root <- function(config) {
  if(isTRUE(config$alternative)) return(file.path(config$fig_root,"manuscript_data"))
  root <- config$manuscript_fig_root
  if(is.null(root)) root <- figure_arm_root(config$fig_root,"ADT")
  variant <- figure_variant_subdir("ADT")
  if(nzchar(variant) && basename(root)==variant)
    file.path(dirname(root),"manuscript_data",variant) else file.path(root,"manuscript_data")
}

manuscript_aggregate_table <- function(d, context) {
  if(!is.data.frame(d)) stop("Expected an aggregate table: ",context)
  forbidden <- grepl("(^|_)(mrn|patient_id|person_id|subject_id|row_id|accession|report_text|note_text)(_|$)",
    names(d),ignore.case=TRUE)
  if(any(forbidden)) stop("Patient-level columns cannot enter manuscript_data (",context,
    "): ",paste(names(d)[forbidden],collapse=", "))
  if(any(vapply(d,is.list,logical(1)))) stop("Nested columns cannot enter manuscript_data: ",context)
  d
}

# Save the actual source values, before axis transformations or rounded labels.
# Histograms are the exception: only their computed bins and descriptive
# summaries leave preparation, never the individual observations.
manuscript_plot_tables <- function(p) {
  if(!inherits(p,"ggplot")) return(list())
  aggregate_stat <- vapply(p$layers,function(l) inherits(l$stat,"StatBin") ||
    inherits(l$stat,"StatDensity"),logical(1))
  result <- list()
  if(any(aggregate_stat)) {
    built <- ggplot2::ggplot_build(p)
    for(i in which(aggregate_stat)) {
      d <- built$data[[i]]
      fields <- intersect(c("PANEL","group","x","xmin","xmax","y","count","density","ncount","ndensity","width","n"),names(d))
      result[[paste0("bins_layer_",i)]] <- d[,fields,drop=FALSE]
    }
    # Descriptive statistics for the distribution actually supplied to the plot.
    if(is.data.frame(p$data) && ncol(p$data)==1L && is.numeric(p$data[[1]])) {
      x <- p$data[[1]]; valid <- x[is.finite(x)]
      qs <- if(length(valid)) quantile(valid,c(0,.25,.5,.75,1),names=FALSE) else rep(NA_real_,5)
      result$distribution_summary <- data.frame(n=length(valid),missing=sum(!is.finite(x)),
        minimum=qs[1],q25=qs[2],median=qs[3],q75=qs[4],maximum=qs[5],
        mean=if(length(valid)) mean(valid) else NA_real_,sd=if(length(valid)>1) sd(valid) else NA_real_)
    }
  } else {
    if(is.data.frame(p$data) && ncol(p$data)) result$values <- manuscript_aggregate_table(p$data,"plot source")
    for(i in seq_along(p$layers)) {
      d <- p$layers[[i]]$data
      if(is.data.frame(d) && ncol(d) && !identical(d,p$data))
        result[[paste0("layer_",i)]] <- manuscript_aggregate_table(d,paste("plot layer",i))
    }
  }
  result
}

manuscript_capture_statistics <- function(key, tables) {
  capture <- getOption("compass.manuscript_statistics")
  if(is.function(capture)) capture(key,tables)
  invisible(tables)
}

manuscript_snapshot_data <- function(directory, panels, statistics=list(), legend=NULL, caption=NULL) {
  dir.create(directory,recursive=TRUE,showWarnings=FALSE)
  files <- character()
  csv <- function(d,name) {
    path <- file.path(directory,paste0(name,".csv"))
    dir.create(dirname(path),recursive=TRUE,showWarnings=FALSE)
    readr::write_csv(manuscript_aggregate_table(d,name),path,na="NA")
    files <<- c(files,path)
  }
  for(i in seq_along(panels)) {
    p <- panels[[i]]
    prefix <- sprintf("plot_data/component_%02d",i)
    for(name in names(values <- manuscript_plot_tables(p))) csv(values[[name]],paste0(prefix,"_",name))
    if(inherits(p,"ggplot")) {
      notes <- vapply(c("title","subtitle","caption","x","y"),function(n) {
        value <- p$labels[[n]]
        paste0(n,": ",if(is.null(value)) "" else paste(as.character(value),collapse=" "))
      },character(1))
      path <- file.path(directory,paste0(prefix,"_labels.txt"))
      dir.create(dirname(path),recursive=TRUE,showWarnings=FALSE)
      writeLines(notes,path); files <- c(files,path)
    }
  }
  for(name in names(statistics)) csv(statistics[[name]],paste0("statistics/",name))
  for(name in c("legend","caption")) {
    value <- get(name)
    if(length(value)) {
      path <- file.path(directory,paste0(name,".txt"))
      writeLines(value,path,useBytes=TRUE); files <- c(files,path)
    }
  }
  stats::setNames(files,substring(files,nchar(directory)+2L))
}

# Per-file publication preserves mtimes on unchanged reruns and repairs deleted
# outputs independently of the PDF receipt. Only manifest-owned stale files are removed.
manuscript_copy_file <- function(source, destination) {
  if(!file.exists(source)) stop("Missing prepared manuscript data: ",source)
  checksum <- unname(tools::md5sum(source))
  if(file.exists(destination) && identical(checksum,unname(tools::md5sum(destination)))) return(invisible(destination))
  dir.create(dirname(destination),recursive=TRUE,showWarnings=FALSE)
  tmp <- tempfile(".manuscript-",tmpdir=dirname(destination))
  on.exit(unlink(tmp),add=TRUE)
  if(!file.copy(source,tmp) || !identical(checksum,unname(tools::md5sum(tmp))) || !file.rename(tmp,destination))
    stop("Cannot publish manuscript data: ",destination)
  invisible(destination)
}

manuscript_publish_package <- function(config, figure, files, provenance=list()) {
  if(!length(files)) stop("No manuscript data prepared for ",figure)
  if(!grepl("^(main|supplement)/.+[.]pdf$",figure) || grepl("(^|/)\\.\\.(/|$)",figure))
    stop("Invalid manuscript figure path: ",figure)
  if(anyDuplicated(names(files)) || any(!nzchar(names(files))) ||
     length(names(files))!=length(files) || any(names(files) %in% c("manifest.csv","columns.csv","provenance.json","README.txt")) ||
     any(grepl("(^/|(^|/)\\.\\.(/|$))",names(files)))) stop("Invalid manuscript data filenames")
  root <- manuscript_bundle_root(config)
  folder <- file.path(root,tools::file_path_sans_ext(figure))
  dir.create(folder,recursive=TRUE,showWarnings=FALSE)
  registry <- file.path(folder,"manifest.csv")
  previous <- if(file.exists(registry)) readr::read_csv(registry,show_col_types=FALSE) else NULL
  rows <- list(); columns <- list()
  # Validate every source before changing published files.
  for(name in names(files)) {
    path <- files[[name]]
    if(!file.exists(path)) stop("Missing manuscript source: ",path)
    n <- NA_integer_
    if(endsWith(name,".csv")) {
      d <- readr::read_csv(path,show_col_types=FALSE,name_repair="minimal")
      manuscript_aggregate_table(d,name); n <- nrow(d)
      columns[[length(columns)+1L]] <- data.frame(file=name,column=names(d),
        type=vapply(d,function(x) class(x)[1L],character(1)),row.names=NULL)
    }
    rows[[length(rows)+1L]] <- data.frame(figure=figure,file=name,
      role=if(startsWith(name,"plot_data/")) "plot_data" else if(endsWith(name,".csv")) "statistics" else "documentation",
      rows=n,md5=unname(tools::md5sum(path)),stringsAsFactors=FALSE)
  }
  for(name in names(files)) manuscript_copy_file(files[[name]],file.path(folder,name))
  scratch <- tempfile("manuscript-metadata-"); dir.create(scratch)
  on.exit(unlink(scratch,recursive=TRUE),add=TRUE)
  readr::write_csv(dplyr::bind_rows(rows),file.path(scratch,"manifest.csv"),na="NA")
  readr::write_csv(dplyr::bind_rows(data.frame(file=character(),column=character(),type=character()),columns),
    file.path(scratch,"columns.csv"),na="NA")
  jsonlite::write_json(c(list(schema_version=MANUSCRIPT_DATA_SCHEMA,figure=figure,
    subtype_label_variant=if(exists("subtype_label_variant",mode="function")) subtype_label_variant() else "default"),provenance),
    file.path(scratch,"provenance.json"),auto_unbox=TRUE,pretty=TRUE,null="null",digits=NA)
  writeLines(c(paste0("Data accompanying ",figure),"",
    "plot_data/: aggregate source values used to draw each component, before axis transformations and label rounding.",
    if(isTRUE(config$alternative)) "Tables are named by content. A table can supply multiple panels or landmarks." else
      "Components follow construction order; multiple components can form one lettered panel (for example, landmark facets).",
    "Histogram files contain computed bin boundaries/counts/densities, not individual observations. Distribution summaries describe plotted observations after display filtering.",
    if(isTRUE(config$alternative)) "statistics/ contains the aggregate inputs used to prepare the alternative tables. See provenance.json for their sources and any precision limitations." else
      "statistics/: existing supporting analysis tables, including estimates, uncertainty, P/q values, denominators, cutoffs and diagnostics where available. These can include undisplayed models or sensitivity results from the same figure family. Step-function KM curve tables are omitted (the drawn curves are in plot_data/); KM summaries, hazard ratios and risk tables are kept.",
    "caption.txt and legend.txt describe the analyses and presentation when available. Source captions retain their original numbering.",
    "columns.csv lists each table's columns/types; manifest.csv records row counts and checksums. Missing estimates remain missing; no new fits, tests, confidence intervals or imputed statistics are produced by this export.",
    "No patient-level inputs, identifiers, raw scores or clinical text are included.",
    if(isTRUE(config$alternative)) "Regenerate via alt_final_figure_data_prep.R followed by alt_run_figure_render.R." else
      "Regenerate via final_figure_data_prep.R followed by run_figure_render.R."),file.path(scratch,"README.txt"))
  for(name in c("columns.csv","provenance.json","README.txt","manifest.csv"))
    manuscript_copy_file(file.path(scratch,name),file.path(folder,name))
  if(!is.null(previous)) for(name in setdiff(previous$file,names(files))) {
    if(!is.na(name) && !grepl("(^/|(^|/)\\.\\.(/|$))",name)) unlink(file.path(folder,name))
  }
  manuscript_bundle_index(config)
  message("Manuscript data: ",folder)
  invisible(folder)
}

manuscript_bundle_index <- function(config) {
  root <- manuscript_bundle_root(config)
  manifests <- unlist(lapply(c("main","supplement"),function(section)
    list.files(file.path(root,section),pattern="^manifest[.]csv$",recursive=TRUE,full.names=TRUE)))
  entries <- lapply(manifests,function(path) {
    d <- readr::read_csv(path,show_col_types=FALSE)
    d$file <- file.path(substring(dirname(path),nchar(root)+2L),d$file)
    d
  })
  scratch <- tempfile("manuscript-index-");dir.create(scratch)
  on.exit(unlink(scratch,recursive=TRUE),add=TRUE)
  readr::write_csv(dplyr::bind_rows(entries),file.path(scratch,"index.csv"),na="NA")
  writeLines(c("Manuscript data accompanying the ADT figures", "",
    "index.csv maps exported data and statistics to their figure PDFs. Each figure has a directory with plot_data/, statistics/, captions, a column inventory and provenance.",
    if(!isTRUE(config$alternative)) "The w_avpc_adj subdirectory, when generated, contains the alternate subtype-label set with its own index.",
    "Only successfully rendered groups are updated; other groups remain at their last exported version. Consult each figure's provenance and the hashes in its manifest.",
    "This is an aggregate publication bundle. Analysis inputs and rendering caches remain outside the figure repository."),file.path(scratch,"README.txt"))
  for(name in c("index.csv","README.txt")) manuscript_copy_file(file.path(scratch,name),file.path(root,name))
}

# Trimmed to keep the bundle small for transfer off the cluster (2026-12-03).
# Step-function KM curve tables (tens of MB in total, copied into every figure of
# the same section) are not republished: the curves actually drawn are already in
# each figure's plot_data/. Their summaries, HRs, gradients and risk tables remain.
MANUSCRIPT_SOURCE_EXCLUDE <- "(_km_curves|_km_quintile_[^/]*_landmark[0-9]+|_cohort_km__)"
manuscript_cell_token <- function(x) {
  hit <- regmatches(x,regexpr("lm[0-9]+_h[0-9]+",x))
  if(length(hit)) hit else NA_character_
}
manuscript_supporting_tables <- function(supporting, stem) {
  if(!length(supporting)) return(supporting)
  keep <- !grepl(MANUSCRIPT_SOURCE_EXCLUDE,basename(supporting))
  # Landmark/horizon grid cells (federated_checklist_transfer) carry only their own
  # cell's tables plus cell-independent ones, not all four cells' copies.
  cell <- manuscript_cell_token(stem)
  if(!is.na(cell)) {
    tokens <- vapply(basename(supporting),manuscript_cell_token,character(1))
    keep <- keep & (is.na(tokens) | tokens==cell)
  }
  supporting[keep]
}

manuscript_publish_scenes <- function(config, prepared, tasks) {
  plan <- manuscript_renders_plan()
  data_root <- figure_arm_data_root(config$fig_root,"ADT")
  source_root <- figure_arm_root(config$fig_root,"ADT")
  tables <- unique(unlist(lapply(prepared,`[[`,"tables")))
  for(task in tasks) {
    scene <- task$scene
    source <- scene$source_destination
    if(is.null(source)) source <- scene$destination
    relative <- paste0(substring(source,nchar(source_root)+2L),".pdf")
    j <- match(relative,plan$source)
    if(is.na(j)) next
    if(is.null(scene$manuscript_data)) stop("No prepared manuscript data for ",scene$stem,"; rerun figure preparation")
    prefix <- sub("/manuscript$","",dirname(relative))
    supporting <- tables[startsWith(tables,paste0(data_root,"/",prefix,"/")) &
      grepl("[.](csv|txt|md|json)$",tables)]
    supporting <- manuscript_supporting_tables(supporting,basename(relative))
    files <- scene$manuscript_data
    if(length(supporting)) files <- c(files,stats::setNames(supporting,
      paste0("statistics/source/",substring(supporting,nchar(data_root)+2L))))
    manuscript_publish_package(config,plan$target[j],files,list(preparation_signature=task$signature,
      figure_md5=unname(tools::md5sum(paste0(scene$destination,".pdf")))))
  }
}

manuscript_publish_standalone <- function(config,figure,panels,tables,documents=character(),provenance=list()) {
  scratch <- tempfile("manuscript-standalone-"); dir.create(scratch)
  on.exit(unlink(scratch,recursive=TRUE),add=TRUE)
  files <- manuscript_snapshot_data(scratch,panels,tables)
  if(length(documents)) files <- c(files,stats::setNames(documents,basename(documents)))
  manuscript_publish_package(config,figure,files,provenance)
}
