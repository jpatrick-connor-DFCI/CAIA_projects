# Regression for federated legend mismatch and useful worker/scene failures.
# Run: Rscript tests/test_figure_failure_modes.R
source("COMPASS/figures/COMPASS_generate_figures_pipeline.R")
source("COMPASS/figures/figure_workflow.R")

local({
  root <- tempfile("figure-failure-modes-")
  dir.create(root)
  on.exit(unlink(root,recursive=TRUE))
  curves <- tidyr::expand_grid(landmark_days=c(0,90,180),time=c(0,100,200)) %>%
    mutate(scope="pooled",site_name=NA_character_,n_risk=100L+landmark_days-time/10,
      events=as.integer(time>0),survival=1-time/1000,lower=survival-.02,upper=pmin(1,survival+.02))
  # This previously raised exactly: `breaks` and `labels` must have the same length.
  fig <- list(cohort_km=bind_rows(curves,mutate(curves,scope="within_site",site_name="test")))
  for(site in list(NULL,"test")) {
    p <- plot_federated_cohort_km(fig,site)
    stopifnot(setequal(as.character(p$data$stratum),c("Day 0 landmark","Day 180 landmark")),
      !anyNA(p$data$stratum),nrow(p$data)==6L)
    color <- p$scales$get_scales("colour")
    stopifnot(identical(color$breaks,c("Day 0 landmark","Day 180 landmark")),
      identical(unname(color$labels),c("Day 0 landmark (n=100; events=2)",
        "Day 180 landmark (n=280; events=2)")))
    ggplot2::ggsave(file.path(root,if(is.null(site)) "pooled.pdf" else "site.pdf"),
      p,width=7,height=4,device=figure_pdf_device)
  }
  # Explicit ordering and extra counts must not relabel groups by row position.
  raw <- mutate(curves,stratum=paste0("Day ",landmark_days," landmark"))
  counts <- tibble(stratum=c("Day 90 landmark","Day 180 landmark","Day 0 landmark"),
    n=c(190L,280L,100L),events=c(3L,2L,1L))
  plot <- function(counts,groups=c("Day 180 landmark","Day 0 landmark"))
    plot_km_curves(raw,counts,NA_real_,"Test KM","landmark",group_order=groups)
  p <- plot(counts)
  stopifnot(identical(unname(p$scales$get_scales("colour")$labels),
    c("Day 180 landmark (n=280; events=2)","Day 0 landmark (n=100; events=1)")))
  stopifnot(inherits(figure_plot_grob(p),"gtable"),is.null(plot(counts,"absent")))
  # A single available displayed group still has exactly one matching label.
  raw <- raw[raw$stratum!="Day 180 landmark",]
  p <- plot(counts)
  stopifnot(length(p$scales$get_scales("colour")$breaks)==1L,
    identical(unname(p$scales$get_scales("colour")$labels),"Day 0 landmark (n=100; events=1)"))
  stopifnot(inherits(figure_plot_grob(p),"gtable"))
  missing <- tryCatch(plot(counts[counts$stratum!="Day 0 landmark",]),error=identity)
  duplicate <- tryCatch(plot(bind_rows(counts,counts[3,])),error=identity)
  stopifnot(inherits(missing,"error"),grepl("lacks counts for Day 0",conditionMessage(missing)),
    inherits(duplicate,"error"),grepl("duplicate counts",conditionMessage(duplicate)))

  # Keep actual worker errors distinct from abrupt exits; preserve successful results.
  ordinary <- figure_parallel(list(1,2),function(x) if(x==1) stop("original plot error") else list(ok=x),workers=1)
  stopifnot(identical(ordinary[[1]]$error,"original plot error"),ordinary[[2]]$ok==2,
    grepl("original child failure",figure_worker_result(structure("original child failure",class="try-error"))$error),
    grepl("no R error was returned",figure_worker_result(NULL)$error),
    grepl("COMPASS_PREPARE_WORKERS=1",figure_worker_result(NULL)$error))
  bad <- ggplot2::ggplot(data.frame(x=1),ggplot2::aes(x,missing_y))+ggplot2::geom_point()
  devices_before <- grDevices::dev.list()
  failed <- tryCatch(prepare_figure_scenes(file.path(root,"scenes"),"test",function() {
    getOption("compass.figure_capture")(bad,file.path(root,"bad"),7,4,"broken_test_panel")
  }),error=identity)
  stopifnot(inherits(failed,"error"),grepl("Preparing panel broken_test_panel",conditionMessage(failed)),
    grepl("missing_y",conditionMessage(failed)),identical(devices_before,grDevices::dev.list()))
  # A failed preparation must leave no completion marker and allow a clean retry.
  stopifnot(is.null(figure_scene_manifest(file.path(root,"scenes"),"test")))
  prepared <- prepare_figure_scenes(file.path(root,"scenes"),"test",function() {
    getOption("compass.figure_capture")(p,file.path(root,"good"),7,4,"good_test_panel")
  })
  stopifnot(length(prepared$scenes)==1L,file.exists(prepared$scenes[[1]]$path),
    identical(devices_before,grDevices::dev.list()))
  message("Figure failure-mode regressions passed")
})
