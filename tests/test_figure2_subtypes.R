source("COMPASS/figures/figure_typography.R")
# Run from the repository root: Rscript tests/test_figure2_subtypes.R
suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(readr)
  library(stringr)
})
pipeline <- new.env(parent = globalenv())
needed <- c("COLOR_PLATINUM_POS", "COLOR_PLATINUM_NEG", "COLOR_NEUTRAL_INK",
            "theme_fig", "prepare_figure_text", "wilson_ci", "CLASS_ORDER", "CLASS_LABELS", "count_labels",
            "compute_enrichment", "render_landscape_panel", "render_enrichment_panel", "render_confusion_panel",
            "render_metric_bar_panel", "binary_metrics", "multiclass_metrics",
            ".read_cache", "cached_read_csv", "MANUAL_LABEL_COL", "MANUAL_TIER_LEVELS", "MANUAL_LABEL_LEVELS", "load_manual_annotations",
            "SUBTYPE_TIER_LEVELS", "SUBTYPE_TIER_LABELS", "SUBTYPE_TIER_TO_CLASS", "normalize_subtype_tier",
            "tier_confusion", "SUBTYPE_LABEL_VARIANTS", "subtype_label_variant", "subtype_with_adjacent",
            "subtype_label_column", "subtype_tier_to_class", "subtype_class_levels", "subtype_aggressive_classes",
            "LLM_SUBTYPE_LABELS_FILE", "load_llm_strata")
collect <- function(expr) {
  if (missing(expr) || !is.call(expr)) return(invisible(NULL))
  if (identical(expr[[1]], as.name("<-")) && is.symbol(expr[[2]]) &&
      as.character(expr[[2]]) %in% needed) {
    eval(expr, pipeline)
  } else {
    for (child in as.list(expr)[-1]) collect(child)
  }
}
for (expr in parse("COMPASS/figures/COMPASS_generate_figures_pipeline.R"))
  collect(expr)

# 3-class validation: y axis is manual truth, x axis is LLM prediction.
# Asymmetric off-diagonal cells expose a transpose.
truth <- c(rep("conventional", 10), rep("avpc", 5), rep("nepc", 4), NA)
pred  <- c(rep("conventional", 8), "avpc", "nepc",
           rep("avpc", 3), rep("conventional", 2),
           rep("nepc", 3), "avpc", "nepc")
mm <- suppressWarnings(pipeline$multiclass_metrics(truth, pred, pipeline$CLASS_ORDER))
stopifnot(mm$N == 19L, mm$Excluded == 1L, isTRUE(all.equal(mm$Accuracy, 14 / 19)),
          mm$cm$n[mm$cm$truth == "avpc" & mm$cm$pred == "conventional"] == 2L,
          mm$cm$n[mm$cm$truth == "conventional" & mm$cm$pred == "avpc"] == 1L)
pc <- mm$per_class
stopifnot(identical(as.character(pc$class), pipeline$CLASS_ORDER),
          isTRUE(all.equal(pc$Precision[pc$class == "avpc"], 3 / 5)),
          isTRUE(all.equal(pc$Recall[pc$class == "avpc"], 3 / 5)),
          isTRUE(all.equal(pc$Precision[pc$class == "nepc"], 3 / 4)),
          isTRUE(all.equal(pc$Recall[pc$class == "nepc"], 3 / 4)),
          isTRUE(all.equal(pc$Specificity[pc$class == "conventional"], 7 / 9)))
cm_plot <- pipeline$render_confusion_panel(mm$cm)
cm <- cm_plot$data
stopifnot(nrow(cm) == 9L, rlang::as_label(cm_plot$mapping$x) == "pred",
          rlang::as_label(cm_plot$mapping$y) == "truth",
          cm$n[cm$truth == "AVPC" & cm$pred == "Conventional"] == 2L,
          sum(cm$n[cm$truth == "NEPC"]) == 4L,
          identical(levels(cm$pred), c("Conventional", "AVPC", "NEPC")),
          identical(levels(cm$truth), c("NEPC", "AVPC", "Conventional")))
bars <- pipeline$render_metric_bar_panel(mm)
invisible(ggplot_build(bars))
stopifnot(nrow(bars$data) == 12L,
          identical(levels(bars$data$class), c("Conventional", "AVPC", "NEPC")))

labels <- tibble(
  primary_label = factor(c(rep("avpc", 4), rep("nepc", 2),
                           rep("conventional", 6), NA, NA, NA),
                         levels = pipeline$CLASS_ORDER),
  is_platinum = c(rep(TRUE, 4), rep(FALSE, 2), TRUE, rep(FALSE, 5), TRUE, TRUE, TRUE)
)
stopifnot(identical(pipeline$CLASS_ORDER, c("conventional", "avpc", "nepc")))
enrichment <- pipeline$compute_enrichment(labels)
expected <- matrix(c(4L, 2L, 1L, 5L), nrow = 2, byrow = TRUE)
ft <- fisher.test(expected, alternative = "greater")
stopifnot(identical(unname(enrichment$ct), expected),
          enrichment$n_excluded == 3L,
          enrichment$n_aggressive == 6L, enrichment$n_conventional == 6L,
          isTRUE(all.equal(enrichment$OR, unname(ft$estimate))),
          isTRUE(all.equal(enrichment$p_value, ft$p.value)),
          isTRUE(all.equal(unname(enrichment$p_agg), 4 / 6)),
          isTRUE(all.equal(unname(enrichment$p_conv), 1 / 6)),
          isTRUE(all.equal(unname(c(enrichment$lo_agg, enrichment$hi_agg)),
                           unname(pipeline$wilson_ci(4, 6)[2:3]))))

classified <- labels %>% filter(!is.na(primary_label))
positive <- pipeline$count_labels(filter(classified, is_platinum)) %>%
  mutate(platinum_status = "positive")
negative <- pipeline$count_labels(filter(classified, !is_platinum)) %>%
  mutate(platinum_status = "negative")
stopifnot(sum(positive$count) == 5L, sum(negative$count) == 7L,
          abs(sum(positive$frac) - 1) < 1e-12,
          abs(sum(negative$frac) - 1) < 1e-12)
landscape <- pipeline$render_landscape_panel(bind_rows(positive, negative), 7, 7)
contrast <- pipeline$render_enrichment_panel(enrichment)
invisible(ggplot_build(landscape))
invisible(ggplot_build(contrast))
stopifnot(nrow(contrast$data) == 2L,
          identical(as.character(contrast$data$group),
                    c("Aggressive\n(AVPC + NEPC)", "Conventional")))

# Reproduce the cached-scene path: size text on a PDF device, then render the
# resulting grob on a raster device. Stacked legend labels must occupy different
# rows even with large cohort counts. This only changes layout, not the bars.
cached_landscapes <- list()
grDevices::pdf(file = NULL)
for (counts in list(c(213L, 3541L), c(123456L, 987654L))) {
  panel <- pipeline$render_landscape_panel(bind_rows(positive, negative), counts[1], counts[2],
    title = "Subtype landscape by platinum status") +
    labs(caption = str_wrap(paste("Synthetic layout fixture; subtype fractions are test data.",
                                 "Long cohort labels exercise the cached figure export."), 85)) +
    theme(plot.caption = element_text(size = 8, color = pipeline$COLOR_NEUTRAL_INK, hjust = .5))
  stopifnot(identical(ggplot_build(panel)$data[[1]], ggplot_build(landscape)$data[[1]]),
            as.numeric(panel$theme$axis.title.y$margin[2]) >= 14,
            as.numeric(panel$theme$axis.text.y$margin[2]) >= 6)
  for (width in c(9.5, 6.5)) {
    grob <- ggplotGrob(pipeline$prepare_figure_text(panel, width))
    boxes <- grob$grobs[grepl("^guide-box", grob$layout$name)]
    box <- Filter(function(x) inherits(x, "gtable"), boxes)[[1]]
    guide <- box$grobs[[which(box$layout$name == "guides")]]
    label_cells <- guide$layout[grepl("^label", guide$layout$name), ]
    key_cells <- guide$layout[grepl("^key", guide$layout$name), ]
    stopifnot(nrow(label_cells) == 2L, length(unique(label_cells$t)) == 2L,
              length(unique(label_cells$l)) == 1L,
              all(key_cells$r < min(label_cells$l)))
    key <- sprintf("panel_b_cached_%s_%s", counts[1], width)
    cached_landscapes[[key]] <- list(grob = grob, width = width)
  }
}
invisible(grDevices::dev.off())

# Missing comparison groups should produce an explanatory panel, not crash the cell.
for (subset in list(filter(labels, primary_label == "conventional"), labels[0, ])) {
  result <- pipeline$compute_enrichment(subset)
  stopifnot(is.na(result$OR), is.na(result$p_value))
  invisible(ggplot_build(pipeline$render_enrichment_panel(result)))
}
invisible(ggplot_build(pipeline$render_landscape_panel(positive[0, ], 0, 0)))

# Manual truth uses final_manual_label tiers: manual_tier keeps the tier and
# manual_label collapses it (NEPC tiers -> nepc, prad -> conventional). Blanks
# are unlabelled; unknown labels (including the old "conventional") or repeated
# MRNs abort. An untiered "nepc" is accepted.
manual_csv <- tempfile(fileext = ".csv")
readr::write_csv(tibble(DFCI_MRN = c("1", "2.0", "3", "4", "5", "6", "7"),
                        final_manual_label = c(" NEPC_T1", "avpc", NA, "nepc_t2", "nepc_t3", "prad", "nepc")),
                 manual_csv)
manual <- suppressMessages(pipeline$load_manual_annotations(manual_csv))
stopifnot(identical(manual$DFCI_MRN, as.numeric(1:7)),
          identical(manual$manual_tier, c("nepc_t1", "avpc", NA, "nepc_t2", "nepc_t3", "prad", "nepc")),
          identical(manual$manual_label, c("nepc", "avpc", NA, "nepc", "nepc", "conventional", "nepc")))
for (bad in list(tibble(DFCI_MRN = 1, final_manual_label = "squamous"),
                 tibble(DFCI_MRN = 1, final_manual_label = "conventional"),
                 tibble(DFCI_MRN = c(1, 1), final_manual_label = "nepc_t1"))) {
  bad_csv <- tempfile(fileext = ".csv"); readr::write_csv(bad, bad_csv)
  stopifnot(inherits(tryCatch(pipeline$load_manual_annotations(bad_csv), error = identity), "error"))
}

# LLM primary_label is tiered upstream; old 3-class spellings still normalize.
stopifnot(identical(pipeline$normalize_subtype_tier(c(" NEPC_T2", "conventional", "", NA, "prad")),
                    c("nepc_t2", "prad", NA, NA, "prad")),
          identical(unname(pipeline$SUBTYPE_TIER_TO_CLASS[c("prad", "avpc_adjacent", "nepc_t3")]),
                    c("conventional", "conventional", "nepc")))

# Tier confusion: every NEPC tier is its own row/column, untiered manual nepc
# appears only when present, and counts match the 3-class collapse.
merged <- manual %>% filter(!is.na(manual_tier)) %>%
  mutate(primary_tier = c("nepc_t1", "prad", "nepc_t1", "avpc", "prad", "nepc_t3"),
         primary_label = unname(pipeline$SUBTYPE_TIER_TO_CLASS[primary_tier]))
tiers <- pipeline$tier_confusion(merged)
stopifnot(tiers$N == 6L,
          identical(names(tiers$truth_labels), c("prad", "avpc", "nepc_t1", "nepc_t2", "nepc_t3", "nepc")),
          identical(names(tiers$pred_labels), c("prad", "avpc", "nepc_t1", "nepc_t2", "nepc_t3")),
          nrow(tiers$cm) == 30L, sum(tiers$cm$n) == 6L,
          tiers$cm$n[tiers$cm$truth == "nepc_t2" & tiers$cm$pred == "nepc_t1"] == 1L,
          tiers$cm$n[tiers$cm$truth == "nepc_t3" & tiers$cm$pred == "avpc"] == 1L)
tier_plot <- pipeline$render_confusion_panel(tiers$cm, tiers$truth_labels, tiers$pred_labels,
                                             groups = pipeline$SUBTYPE_TIER_TO_CLASS)
built <- ggplot_build(tier_plot)
stopifnot(identical(levels(tier_plot$data$truth), rev(unname(tiers$truth_labels))),
          identical(levels(tier_plot$data$pred), unname(tiers$pred_labels)))
# Separators after Conventional and AVPC on both axes (y axis is reversed).
vlines <- built$data[[2]]$xintercept; hlines <- built$data[[3]]$yintercept
stopifnot(identical(vlines, c(1.5, 2.5)), identical(hlines, c(5.5, 4.5)))

# Optional local preview of the actual restored plotting functions.
review_dir <- Sys.getenv("COMPASS_FIGURE2_REVIEW_DIR", "")
if (nzchar(review_dir)) {
  dir.create(review_dir, recursive = TRUE, showWarnings = FALSE)
  ggsave(file.path(review_dir, "panel_b.pdf"), landscape, width = 6.5, height = 8,
         device = grDevices::cairo_pdf)
  ggsave(file.path(review_dir, "panel_c.pdf"), contrast, width = 4.5, height = 5.5,
         device = grDevices::cairo_pdf)
  for (key in names(cached_landscapes)) {
    scene <- cached_landscapes[[key]]
    ggsave(file.path(review_dir, paste0(key, ".pdf")), scene$grob,
           width = scene$width, height = 8, device = grDevices::cairo_pdf)
  }
}
# w_avpc_adj variant: AVPC-adjacent is its own predicted class everywhere.
old_variant <- options(compass.subtype_label_variant = "w_avpc_adj")
stopifnot(identical(pipeline$subtype_class_levels(), c("conventional", "avpc_adjacent", "avpc", "nepc")),
          identical(pipeline$subtype_aggressive_classes(), c("avpc_adjacent", "avpc", "nepc")),
          identical(pipeline$subtype_label_column(), "primary_label_with_avpc_adjacent"),
          identical(unname(pipeline$subtype_tier_to_class()[c("prad", "avpc_adjacent", "nepc_t3")]),
                    c("conventional", "avpc_adjacent", "nepc")))
adj_tiers <- pipeline$tier_confusion(merged %>% mutate(primary_tier = replace(primary_tier, 2, "avpc_adjacent")))
stopifnot(identical(names(adj_tiers$pred_labels), c("prad", "avpc_adjacent", "avpc", "nepc_t1", "nepc_t2", "nepc_t3")),
          !"avpc_adjacent" %in% names(adj_tiers$truth_labels), sum(adj_tiers$cm$n) == 6L)
adj_mm <- suppressWarnings(pipeline$multiclass_metrics(c("conventional", "avpc", "nepc", "conventional"),
  c("avpc_adjacent", "avpc", "nepc", "conventional"), pipeline$subtype_class_levels()))
stopifnot(identical(as.character(adj_mm$per_class$class), pipeline$subtype_class_levels()))
if (requireNamespace("arrow", quietly = TRUE)) {
  llm_dir <- tempfile("llm-"); dir.create(llm_dir)
  arrow::write_parquet(data.frame(DFCI_MRN = c("1", "2", "3"), primary_label = c("prad", "prad", "nepc_t1"),
    primary_label_with_avpc_adjacent = c("prad", "avpc_adjacent", "nepc_t1"),
    nepc_status = c("not_nepc", "not_nepc", "nepc"), is_avpc = c(FALSE, FALSE, FALSE)),
    file.path(llm_dir, pipeline$LLM_SUBTYPE_LABELS_FILE))
  pipeline$cached_read_parquet <- function(path) arrow::read_parquet(path)
  strata_adj <- pipeline$load_llm_strata(llm_dir)
  options(compass.subtype_label_variant = "default")
  strata_def <- pipeline$load_llm_strata(llm_dir)
  stopifnot(identical(as.character(strata_adj$primary_label), c("conventional", "avpc_adjacent", "nepc")),
            identical(levels(strata_adj$primary_label), c("conventional", "avpc_adjacent", "avpc", "nepc")),
            identical(as.character(strata_def$primary_label), c("conventional", "conventional", "nepc")))
}
options(compass.subtype_label_variant = "bogus")
stopifnot(inherits(tryCatch(pipeline$subtype_label_variant(), error = identity), "error"))
options(old_variant)

cat("Figure 2 subtype/enrichment checks passed.\n")
