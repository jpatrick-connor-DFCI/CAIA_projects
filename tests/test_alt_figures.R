# Alternative figure set: palette roles, intervals, and the tidy steps that reshape published tables.
# Run from the repository root: Rscript tests/test_alt_figures.R
for (alt_file in c("figure_typography", "manuscript_data", "alt_figure_style", "alt_figure_data", "alt_main_figures", "alt_supplement_figures"))
  source(file.path("COMPASS/figures", paste0(alt_file, ".R")))
fails <- function(expr, pattern) { message <- tryCatch({ force(expr); NA_character_ }, error = conditionMessage)
  !is.na(message) && grepl(pattern, message) }

# Type: three sizes; a colour has one meaning.
stopifnot(identical(ALT_PT, c(text = 7, small = 6, tag = 8)), ALT_WIDTH == 183, ALT_COLUMN == 89,
  identical(alt_pair("Platinum"), unname(ALT_BLUE)), identical(alt_pair("AVPC"), unname(ALT_INDIGO)),
  identical(alt_pair("NEPC tiers 1\u20133"), unname(ALT_INDIGO)),
  !anyDuplicated(ALT_LAB), !anyDuplicated(c(ALT_SUBTYPE, ALT_BLUE)), setequal(names(ALT_LAB), names(ALT_LAB_SHAPE)),
  alt_theme()$plot.title$face == "plain", alt_theme()$axis.title$face == "plain")

# Names: one for the score and each comparator; abbreviations survive inside a sentence.
stopifnot(ALT_SCORE == "XGBoost score", alt_inline(ALT_TSG) == "altered TSGs", alt_inline(ALT_GLEASON) == "gleason score")

# Wilson interval: 18 of 20 is 0.699 to 0.972; the ends stay inside 0 to 1.
w <- alt_wilson(c(18, 0, 20), 20)
stopifnot(abs(w$lower[1] - 0.6990) < 5e-4, abs(w$upper[1] - 0.9721) < 5e-4, w$lower[2] == 0, w$upper[3] == 1,
  w$estimate[1] == .9)

# Figure 2b: metrics are rebuilt from class counts and must reproduce the published values.
counts <- data.frame(class = c("conventional", "avpc", "nepc"), TP = c(74, 34, 18), FP = c(7, 3, 1), TN = c(53, 94, 116),
  FN = c(3, 6, 2))
value <- with(counts, c((TP + TN) / 137, TP / (TP + FP), TP / (TP + FN), TN / (TN + FP)))
figure2 <- list(counts = counts, confusion = data.frame(x = 1),
  metrics = data.frame(class = rep(c("PRAD", "AVPC", "NEPC"), 4), metric = rep(c("Accuracy", "Precision", "Recall", "Specificity"),
    each = 3), value = value),
  composition = data.frame(platinum_status = "Platinum", primary_label = "PRAD", count = 1, frac = 1),
  platinum = data.frame(group = "PRAD (n = 1)", k = 1, n = 2, prop = .5, lo = .1, hi = .9), enrichment = data.frame(x = 1))
tidy <- ALT_TIDY$figure2(figure2)$metrics
nepc_recall <- tidy[tidy$class == "NEPC" & tidy$metric == "Recall", ]
stopifnot(nrow(tidy) == 12, nepc_recall$events == 18, nepc_recall$n == 20, abs(nepc_recall$lower - 0.6990) < 5e-4,
  all(tidy$lower <= tidy$estimate & tidy$estimate <= tidy$upper))
figure2$metrics$value[1] <- figure2$metrics$value[1] + .01
stopifnot(fails(ALT_TIDY$figure2(figure2), "do not reproduce"))

# Model inputs: one analyte with its summary; "delta missing" is the missing-value indicator of the change.
inputs <- function(value) stats::setNames(data.frame(label = c("WBC (delta missing)", "PSA (n_observations)", "PSA (last)"),
  lab_name = c("WBC", "PSA", "PSA"), feature_stat = c("delta missing", "n_observations", "last"),
  category = c("CBC", "Androgen axis", "Androgen axis"), v = c(.9, 1.2, 1.4)), c("label", "lab_name", "feature_stat", "category", value))
features <- alt_tidy_features(list(en0 = inputs("hazard_ratio"), en180 = inputs("hazard_ratio"), xgb0 = inputs("gain"),
  xgb180 = inputs("gain")))$elastic_net
stopifnot(identical(features$statistic[1:3], c("Change", "No. of tests", "Last")), identical(features$missing[1:3], c(TRUE, FALSE, FALSE)),
  identical(features$analyte[1:3], c("WBC", "PSA", "PSA")))
bars <- alt_importance_bars(data.frame(label = c("A", "B", "C"), value = c(.9, 1.3, 1.05), fill = ALT_INK), "Hazard ratio", ref = 1, log = TRUE)
drawn <- ggplot2::ggplot_build(bars)$data[[1]]
stopifnot(identical(bars$data$label, c("B", "A", "C")), all(10^drawn$xmin <= 1 + 1e-9), all(10^drawn$xmax >= 1 - 1e-9))   # ranked; bars start at 1
stopifnot(fails(alt_importance_bars(data.frame(label = c("A", "B"), value = 1:2, fill = ALT_INK), "x", rows = 1), "do not fit"))

# Kaplan-Meier curves in percent; the axis ends at a round value that leaves room for the key under the early curve.
km <- data.frame(stratum = rep(ALT_FIFTHS, each = 3), time = rep(c(0, 730, 2920), 2), survival = c(1, .98, .95, 1, .9, .7),
  lower = c(1, .96, .9, 1, .85, .6), upper = c(1, 1, .99, 1, .95, .8))
curve <- alt_km(km, alt_quintile_groups(c(100, 100), c(5, 30), unname(ALT_BLUE)), p_value = 1e-4)
steps <- ggplot2::ggplot_build(curve)$data[[2]]; axis <- curve$coordinates$limits$y
stopifnot(max(steps$y) == 100, abs(min(steps$y) - 70) < 1e-9, axis[2] == 100, axis[1] <= 60,
  (85 - axis[1]) / (100 - axis[1]) >= .38)                                                    # early trough: 85%

# Figure 5a uses the full horizon grid. Its range must bracket each published mean.
endpoints <- c("platinum", "nepc_t1_t2_t3", "avpc")
grid <- expand.grid(endpoint = endpoints, landmark_days = c(0, 180), k = 1:2, stringsAsFactors = FALSE)
horizon <- data.frame(grid[1:2], bundle = "xgboost_federated_model_adt", config = "both", horizon_days = 365 * grid$k,
  auc = .7 + .1 * (grid$k - 1), n_cases = 10 * grid$k)
auc <- data.frame(endpoint = rep(endpoints, 2), landmark_days = rep(c(0, 180), each = 3),
  model_family = "xgboost_cox", value = .75, lo = .65, hi = .85, n_patients = 100, n_events = 20)
tidy <- alt_tidy_horizons(horizon, auc, endpoints, "Figure 5")
stopifnot(nrow(tidy) == 12, identical(tidy$auc, horizon$auc))
auc$value[1] <- .95
stopifnot(fails(alt_tidy_horizons(horizon, auc, endpoints, "Figure 5"), "different runs"))

# S3 takes data from both published figures. Neither the standalone S2 nor S11 is rendered.
stopifnot(!any(c("S2", "S11") %in% names(ALT_FIGURES)),
  identical(names(ALT_FIGURES$S3$extra$tables), c("agreement", "summary")), !"title" %in% names(formals(alt_panel)))
# Forest rows sorted by the hidden label retain both marks but no row text.
local({
  d <- data.frame(label = factor(c("late", "early"), c("early", "late")), est = c(.8, .7),
    lo = c(.75, .65), hi = c(.85, .75), colour = c(ALT_NAVY, ALT_MUTED))
  layers <- ggplot2::ggplot_build(alt_forest(d, 90, 30, ALT_AUC_AXIS, list(list(column = "est", head = "AUC", width = 12)), label_w = 0, block_titles = FALSE))$data
  stopifnot(!any(unlist(lapply(layers, `[[`, "label")) %in% d$label),
    identical(tail(layers, 3)[[1]]$colour, d$colour), diff(tail(layers, 3)[[1]]$y) > 0)
})

# Every figure has a source entry, a tidy step and a drawing function.
for (figure in names(ALT_FIGURES)) stopifnot(is.na(ALT_FIGURES[[figure]]$source) || is.function(ALT_TIDY[[figure]]),
  exists(if (startsWith(figure, "S")) paste0("alt_figure_", figure) else paste0("alt_", figure), mode = "function"))
# Clustered AUC bars: one cluster per outcome, bars start at 0.5 and an interval below 0.5 is cut there.
local({
  d <- data.frame(group = factor(rep(c("A", "B"), each = 2)), label = factor(rep(c("m1", "m2"), 2)), est = c(.6, .7, .55, .8),
    lo = c(.45, .6, .5, .7), hi = c(.7, .8, .6, .9), colour = "#000000")
  b <- ggplot2::ggplot_build(alt_auc_clusters(d))
  stopifnot(all(b$data[[1]]$ymin == .5), b$data[[1]]$xmin[3] - b$data[[1]]$xmax[2] > 1, min(b$data[[3]]$ymin) == .5)
  # The checklist comparison shows intervals below chance.
  checklist <- ggplot2::ggplot_build(alt_auc_clusters(d, floor = .4))
  stopifnot(min(checklist$data[[3]]$ymin) == .45, all(checklist$data[[1]]$ymin == .5))
  # Probability bars draw with and without group heads.
  q <- data.frame(x = 1:4, label = paste0("Q", 1:4), est = c(5, 4, 16, 34), lo = c(2, 1, 9, 22), hi = c(11, 10, 26, 47), colour = "#000000")
  stopifnot(inherits(ggplot2::ggplot_build(alt_probability_bars(q)), "ggplot_built"),
    inherits(ggplot2::ggplot_build(alt_probability_bars(q, data.frame(label = "Score", x = 2.5))), "ggplot_built"))
})

# The publication bundle travels with the PDF, even with the standard source offline.
local({
  root <- tempfile("alternative-")
  on.exit(unlink(root, recursive = TRUE))
  config <- list(fig_root = file.path(root, "custom"), data_root = file.path(root, "custom_data"),
    source_root = file.path(root, "standard"))
  spec <- ALT_FIGURES$S6
  standard <- file.path(config$source_root, "manuscript_data", spec$section, spec$source)
  src <- file.path(standard, spec$tables[["auc"]])
  dir.create(dirname(src), recursive = TRUE)
  write.csv(auc, src, row.names = FALSE)
  write.csv(data.frame(file = unname(spec$tables), md5 = alt_md5(src)), file.path(standard, "manifest.csv"), row.names = FALSE)
  stopifnot(alt_prepare_figure("S6", config), file.rename(standard, paste0(standard, "-offline")))
  t <- alt_load_figure("S6", config)
  cache <- alt_table_dir("S6", config)
  writeLines("Synthetic caption", file.path(cache, "caption.txt"))
  pdf <- file.path(config$fig_root, spec$section, paste0(spec$file, ".pdf"))
  dir.create(dirname(pdf), recursive = TRUE)
  alt_save_page(alt_page(20, list(alt_panel(grid::textGrob("Test"), 0, 0, 20, 20))), pdf)
  bundle <- alt_publish_manuscript("S6", config, t$manifest)
  index <- alt_read(file.path(config$fig_root, "manuscript_data", "index.csv"))
  meta <- jsonlite::fromJSON(file.path(bundle, "provenance.json"))
  stopifnot(identical(sort(index$role), c("documentation", "plot_data", "statistics")),
    identical(index$md5, alt_md5(file.path(config$fig_root, "manuscript_data", index$file))),
    identical(meta$figure_md5, alt_md5(pdf)), !("path" %in% names(meta$sources)),
    identical(alt_md5(file.path(bundle, "plot_data", "auc.csv")), alt_md5(file.path(cache, "auc.csv"))),
    identical(alt_md5(file.path(bundle, "statistics", "auc.csv")), t$manifest$sources$md5),
    identical(readLines(file.path(bundle, "caption.txt")), "Synthetic caption"))
  writeLines("changed", file.path(cache, "statistics", "auc.csv"))
  stopifnot(fails(alt_load_figure("S6", config), "changed manuscript inputs"))
})

cat("test_alt_figures: OK\n")
