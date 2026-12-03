# Aggregate publication bundle, including rendering without source observations.
source("COMPASS/figures/COMPASS_generate_figures_pipeline.R")
source("COMPASS/figures/figure_workflow.R")
options(readr.num_threads=1L)
local({
  root <- tempfile("manuscript-data-"); dir.create(root)
  on.exit(unlink(root,recursive=TRUE))
  old <- options(compass.subtype_label_variant="default")
  on.exit(options(old),add=TRUE)
  config <- list(fig_root=file.path(root,"exports"),cache_root=file.path(root,"cache"))
  figure_root <- figure_arm_root(config$fig_root,"ADT")
  data_root <- figure_arm_data_root(config$fig_root,"ADT")
  values <- data.frame(class=c("A","B"),estimate=c(.731234567890123,.812345678901234),
    p=c(.001234567890123,NA),n=c(31L,44L))
  histogram <- ggplot(data.frame(v=seq(1.001,99.001,length.out=37)),aes(v))+geom_histogram(bins=8)
  plot <- ggplot(values,aes(class,estimate))+geom_col()+labs(y="Estimate")
  plan <- manuscript_renders_plan()
  source <- plan$source[match("supplement/S2_llm_metastatic_vs_adt_intent.pdf",plan$target)]
  checklist <- plan$source[match("supplement/S4_checklist_supplement_platinum.pdf",plan$target)]
  supporting <- file.path(data_root,"04_multivariate","federated","checklist_metrics.csv")
  dir.create(dirname(supporting),recursive=TRUE)
  write_csv(values,supporting)
  build <- function() {
    manuscript_capture_statistics("02_llm_nepc_avpc__lm0",list(classification_summary=values))
    for(stem in figure2v3_stems("lm0"))
      getOption("compass.figure_capture")(plot,file.path(figure_root,"by_figure","figure2v3_llm",stem,"platinum__all__incl"),8,6,stem)
    for(stem in c("figure1a_consort","figure1b_km","figure1c_span","figure1c_dx_to_tx","figure1c_time_to_platinum"))
      getOption("compass.figure_capture")(if(startsWith(stem,"figure1c")) histogram else plot,
        file.path(figure_root,"by_figure","figure1",stem,"platinum__all__incl"),8,6,stem)
    manuscript_capture_statistics("adt_labels_adt_vs_llm",list(agreement=data.frame(n_paired=100,agreement=.83)))
    getOption("compass.figure_capture")(plot,file.path(figure_root,tools::file_path_sans_ext(source)),8,6,"adt_labels_adt_vs_llm")
    getOption("compass.manuscript_components")("checklist_supplement__platinum",list(plot))
    getOption("compass.figure_capture")(grid::textGrob("Synthetic checklist"),
      file.path(figure_root,tools::file_path_sans_ext(checklist)),8,6,"checklist_supplement__platinum")
    getOption("compass.figure_table_capture")(supporting)
  }
  directory <- file.path(root,"scenes")
  prepared <- prepare_figure_scenes(directory,"synthetic-v1",build,manuscript_root=figure_root,selected_exports=plan$source)
  stopifnot(length(prepared$scenes)==4L,length(prepared$manuscript_files$path)>10L)
  rm(plot,histogram,build)
  tasks <- lapply(prepared$scenes,function(scene) {
    scene$source_destination <- scene$destination
    scene$destination <- figure_manuscript_destination(scene$destination,config$fig_root)
    render_figure_scene(scene,prepared$signature,72,FALSE)
    list(scene=scene,signature=prepared$signature)
  })
  publish <- function() manuscript_publish_scenes(config,list(adt__platinum=prepared),tasks)
  publish()
  bundle <- manuscript_bundle_root(config)
  index <- read_csv(file.path(bundle,"index.csv"),show_col_types=FALSE)
  stopifnot(length(unique(index$figure))==4L,all(file.exists(file.path(bundle,index$file))),
    identical(index$md5,unname(tools::md5sum(file.path(bundle,index$file)))))
  llm <- file.path(bundle,"main","02_llm_phenotyping")
  exported <- read_csv(file.path(llm,"statistics","classification_summary.csv"),show_col_types=FALSE)
  stopifnot(isTRUE(all.equal(as.data.frame(exported),values,check.attributes=FALSE)))
  s2 <- file.path(bundle,"supplement","S2_llm_metastatic_vs_adt_intent")
  stopifnot(read.csv(file.path(s2,"statistics","agreement.csv"))$n_paired==100)
  s4 <- file.path(bundle,"supplement","S4_checklist_supplement_platinum")
  stopifnot(file.exists(file.path(s4,"statistics","source","04_multivariate","federated","checklist_metrics.csv")),
    file.exists(file.path(s4,"plot_data","component_01_values.csv")))
  cohort <- file.path(bundle,"supplement","S1_cohort_overview")
  bins <- list.files(cohort,pattern="bins_layer_1.csv$",recursive=TRUE,full.names=TRUE)
  stopifnot(length(bins)==3L,all(vapply(bins,function(path) sum(read.csv(path)$count)==37,logical(1))))
  all_tables <- list.files(bundle,pattern="[.]csv$",recursive=TRUE,full.names=TRUE)
  stopifnot(!any(vapply(all_tables,function(path) "v" %in% names(read.csv(path)),logical(1))))
  # Identical reruns preserve mtimes; deleted bundle data repairs without PDF changes.
  identities <- figure_file_identity(list.files(bundle,recursive=TRUE,full.names=TRUE))
  publish(); stopifnot(identical(identities,figure_file_identity(identities$path)))
  pdfs <- vapply(tasks,function(t) paste0(t$scene$destination,".pdf"),character(1))
  pdf_times <- file.info(pdfs)$mtime
  unlink(bins[1]); publish()
  stopifnot(file.exists(bins[1]),identical(pdf_times,file.info(pdfs)$mtime))
  # Legacy sidecar migration must not move publication data out of the repository.
  figure_relocate_sidecars(figure_root)
  stopifnot(all(file.exists(identities$path)))
  # Partial publication leaves unrelated figure packages indexed and untouched.
  manuscript_publish_scenes(config,list(adt__platinum=prepared),tasks[1])
  stopifnot(length(unique(read.csv(file.path(bundle,"index.csv"))$figure))==4L)
  # Alternate labels use their own dataset and cannot overwrite the primary set.
  options(compass.subtype_label_variant="w_avpc_adj")
  stopifnot(manuscript_bundle_root(config)==file.path(bundle,"w_avpc_adj"))
  custom <- config; custom$manuscript_fig_root <- file.path(root,"custom","w_avpc_adj")
  stopifnot(manuscript_bundle_root(custom)==file.path(root,"custom","manuscript_data","w_avpc_adj"))
  options(compass.subtype_label_variant="default")
  # Supporting tables omit KM step curves and other grid cells' copies.
  src <- file.path("x",c("transfer_km_curves_no_dfci__platinum.csv","federated_km_quintile_psa_landmark0_by_site__platinum.csv",
    "federated_cohort_km__platinum.csv","federated_km_quintile_summary__platinum.csv","transfer_km_cox_hr_no_dfci__platinum.csv",
    "transfer_checklist_items_no_dfci_lm0_h365__platinum.csv","transfer_checklist_items_no_dfci_lm180_h365__platinum.csv",
    "transfer_checklist_items_no_dfci__platinum.csv"))
  stopifnot(identical(basename(manuscript_supporting_tables(src,"federated_06_checklist_no_dfci__lm0_h365.pdf")),
      basename(src[c(4,5,6,8)])),
    identical(basename(manuscript_supporting_tables(src,"federated_04_multivariable.pdf")),basename(src[4:8])))
  # Reject identifiers/nested cells and unsafe or reserved file names before publication.
  fails <- function(expr) inherits(tryCatch(force(expr),error=identity),"error")
  stopifnot(fails(manuscript_aggregate_table(data.frame(DFCI_MRN="001",n=3),"test")),
    fails(manuscript_aggregate_table(data.frame(person_id="001"),"test")),
    fails(manuscript_publish_package(config,"main/test.pdf",setNames(supporting,"../leak.csv"))),
    fails(manuscript_publish_package(config,"main/test.pdf",setNames(supporting,"manifest.csv"))))
  # Only files previously owned by a figure manifest are removed on regeneration.
  figure <- "main/stale_test.pdf"
  manuscript_publish_package(config,figure,setNames(supporting,"statistics/old.csv"))
  folder <- file.path(bundle,"main","stale_test")
  writeLines("user note",file.path(folder,"notes.txt"))
  manuscript_publish_package(config,figure,setNames(supporting,"statistics/new.csv"))
  stopifnot(!file.exists(file.path(folder,"statistics","old.csv")),file.exists(file.path(folder,"notes.txt")))
  # Lost prepared data invalidates the scene cache instead of publishing incomplete tables.
  stopifnot(!is.null(figure_scene_manifest(directory,"synthetic-v1")))
  unlink(prepared$manuscript_files$path[1])
  stopifnot(is.null(figure_scene_manifest(directory,"synthetic-v1")))
})
cat("Manuscript data publication tests passed\n")
