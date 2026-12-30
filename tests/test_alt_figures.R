# Alternative figure set: palette roles, intervals, and the tidy steps that reshape published tables.
# Run from the repository root: Rscript tests/test_alt_figures.R
for (alt_file in c("figure_typography", "manuscript_data", "alt_figure_style", "alt_figure_data", "alt_main_figures", "alt_supplement_figures"))
  source(file.path("COMPASS/figures", paste0(alt_file, ".R")))
fails <- function(expr, pattern) { message <- tryCatch({ force(expr); NA_character_ }, error = conditionMessage)
  !is.na(message) && grepl(pattern, message) }

# Type: fixed sizes; a colour has one meaning.
stopifnot(identical(ALT_PT, c(text = 8.5, key = 8, small = 7.5, name = 8.5, tag = 10.5)), ALT_PT[["name"]] == ALT_PT[["key"]] + .5, ALT_WIDTH == 7.5 * 25.4, ALT_PAGE_MAX == 9 * 25.4, ALT_COLUMN == 93.25,
  identical(alt_pair("Platinum"), unname(ALT_BLUE)), identical(alt_pair("AVPC"), unname(ALT_INDIGO)),
  identical(alt_pair("NEPC tiers 1\u20133"), unname(ALT_INDIGO)),
  !anyDuplicated(ALT_LAB), !anyDuplicated(c(ALT_SUBTYPE, ALT_BLUE)), setequal(names(ALT_LAB), names(ALT_LAB_SHAPE)),
  alt_theme()$plot.title$face == "bold", alt_theme()$strip.text$face == "bold", alt_theme()$axis.title.x$face == "bold", alt_theme()$axis.title.y$face == "bold")

# Names: one for the score and each comparator; abbreviations survive inside a sentence.
stopifnot(ALT_SCORE == "COMPASS score", alt_inline(ALT_TSG) == "altered TSGs", alt_inline(ALT_GLEASON) == "gleason score")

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
local({
  d <- data.frame(label = c("A", "B", "C"), value = c(.9, 1.3, 1.05), colour = unname(ALT_LAB[1:3]))
  hr <- alt_importance_lollipops(d, "Hazard ratio", ref = 1, log = TRUE)
  gain <- alt_importance_lollipops(d, "Gain")
  stopifnot(identical(hr$data$label, c("B", "A", "C")), identical(gain$data$label, c("B", "C", "A")))
  for (plot in list(hr, gain)) {
    layers <- ggplot2::ggplot_build(plot)$data
    stems <- layers[[1]]; dots <- layers[[3]]   # the baseline at the origin lies between them
    # The origins are log10(1) for hazard ratios and zero for gains.
    stopifnot(all(stems$xend == 0), identical(stems$x, dots$x), identical(stems$y, dots$y),
      identical(stems$colour, dots$colour), identical(dots$colour, plot$data$colour))
  }
  stopifnot(fails(alt_importance_lollipops(d, "x", rows = 1), "do not fit"))
})

# Kaplan-Meier curves in percent; the axis ends at a round value that leaves room for the key under the early curve.
km <- data.frame(stratum = rep(ALT_FIFTHS, each = 3), time = rep(c(0, 730, 2920), 2), survival = c(1, .98, .95, 1, .9, .7),
  lower = c(1, .96, .9, 1, .85, .6), upper = c(1, 1, .99, 1, .95, .8))
curve <- alt_km(km, alt_quintile_groups(c(100, 100), c(5, 30), unname(ALT_BLUE)), p_value = 1e-4)
steps <- ggplot2::ggplot_build(curve)$data[[2]]; axis <- curve$coordinates$limits$y
stopifnot(max(steps$y) == 100, abs(min(steps$y) - 70) < 1e-9, axis[2] == 100, axis[1] <= 60,
  (85 - axis[1]) / (100 - axis[1]) >= .38)                                                    # early trough: 85%

# Figure 5a plots only the means. The horizon grid still checks each mean.
endpoints <- c("platinum", "nepc_t1_t2_t3", "avpc")
grid <- expand.grid(endpoint = endpoints, landmark_days = c(0, 180), k = 1:2, stringsAsFactors = FALSE)
horizon <- data.frame(grid[1:2], bundle = "xgboost_federated_model_adt", config = "both", horizon_days = 365 * grid$k,
  auc = .7 + .1 * (grid$k - 1), n_cases = 10 * grid$k)
auc <- data.frame(endpoint = rep(endpoints, 2), landmark_days = rep(c(0, 180), each = 3),
  model_family = "xgboost_cox", value = .75, lo = .65, hi = .85, n_patients = 100, n_events = 20)
tidy <- alt_tidy_horizons(horizon, auc, endpoints, "Figure 5")
stopifnot(nrow(tidy) == 12, identical(tidy$auc, horizon$auc))
local({
  a <- alt_tidy_auc(auc)
  a$estimate <- seq(.71, .76, length.out = nrow(a))
  bars <- ggplot2::ggplot_build(alt_transfer_auc(a))$data[[1]]
  stopifnot(identical(bars$ymax, a$estimate), all(bars$ymin == .5),
    all(bars$x == c(1, 4, 7, 2, 5, 8)), identical(bars$fill, unname(ALT_DAY_COLOURS[as.character(a$landmark_days)])))
})
auc$value[1] <- .95
stopifnot(fails(alt_tidy_horizons(horizon, auc, endpoints, "Figure 5"), "different runs"))

# The supplement runs S1 to S9 without a gap; files are extended_data_fig_<n>, sources keep the standard number.
stopifnot(identical(grep("^S", names(ALT_FIGURES), value = TRUE), paste0("S", 1:9)),
  identical(unname(vapply(ALT_FIGURES[paste0("S", 1:9)], `[[`, "", "file")), paste0("extended_data_fig_", 1:9)),
  identical(unname(vapply(ALT_FIGURES[paste0("figure", 2:6)], `[[`, "", "file")), paste0("fig_", 2:6)),
  startsWith(ALT_FIGURES$S9$source, "S10_"), all(names(ALT_RETIRED) %in% names(ALT_FIGURES)),
  !any(unlist(ALT_RETIRED) %in% vapply(ALT_FIGURES, `[[`, "", "file")),
  identical(names(ALT_FIGURES$S2$extra$tables), c("agreement", "summary")), !"title" %in% names(formals(alt_panel)))
# Forest rows sorted by the hidden label retain both marks but no row text.
local({
  d <- data.frame(label = factor(c("late", "early"), c("early", "late")), est = c(.8, .7),
    lo = c(.75, .65), hi = c(.85, .75), colour = c(ALT_NAVY, ALT_MUTED))
  layers <- ggplot2::ggplot_build(alt_forest(d, 90, 30, ALT_AUC_AXIS, list(list(column = "est", head = "AUC", width = 12)), label_w = 0, block_titles = FALSE))$data
  stopifnot(!any(unlist(lapply(layers, `[[`, "label")) %in% d$label),
    identical(tail(layers, 3)[[1]]$colour, d$colour), diff(tail(layers, 3)[[1]]$y) > 0, all(tail(layers, 3)[[1]]$shape == 21))
  # A circle passes the test, a diamond does not, and an estimate without a P value has no shape.
  forest <- function(keep) alt_forest(data.frame(d, significant = keep), 90, 30, ALT_AUC_AXIS, list(list(column = "est", head = "AUC", width = 12)), label_w = 0, block_titles = FALSE)
  stopifnot(identical(tail(ggplot2::ggplot_build(forest(c(TRUE, FALSE)))$data, 3)[[1]]$shape, c(21, 23)), fails(forest(c(TRUE, NA)), "no P value"))
  # Group names and row names stand left of the axis, the group name level with the middle of its rows.
  g <- data.frame(d, group = factor("All")); named <- ggplot2::ggplot_build(alt_forest(g, 90, 40, ALT_AUC_AXIS,
    list(list(column = "est", head = "AUC", width = 12)), group_w = 15, label_w = 20, block_titles = FALSE))$data
  stopifnot(all(c("All", "early", "late") %in% unlist(lapply(named, `[[`, "label"))), min(tail(named, 3)[[1]]$x) > 35,
    abs(Filter(function(l) identical(as.character(l$label), "All"), named)[[1]]$y - mean(tail(named, 3)[[1]]$y)) < 1e-9)
  # Odds ratios use the same shapes.
  or <- data.frame(population = "sequenced", outcome = "TP53_ANY", landmark_days = c(0, 180), odds_ratio = c(1.5, 1.1), or_low = c(1.2, .9),
    or_high = c(1.8, 1.4), p_lrt = c(.049, .05), events = 20, n = 100, high_n = 8, high_N = 20, high_pct = 40, low_n = 2, low_N = 20, low_pct = 10)
  shapes <- unlist(lapply(ggplot2::ggplot_build(alt_or_forest(or, ALT_GENE_ROWS["sequenced TP53_ANY"], 40, alt_or_axis(or$odds_ratio)))$data, `[[`, "shape"))
  stopifnot(identical(as.numeric(intersect(shapes, c(21, 23))), c(21, 23)))
})
# Figure 6b is captioned as adjusted, so an export without the adjustment stops.
local({
  old <- list(specificity = data.frame(clock = c("adt", "sequencing"), population = c("all_scored", "sequenced")))
  unadjusted <- old; unadjusted$specificity$adjusted_for <- "none"
  stopifnot(fails(ALT_TIDY$figure6(old), "not adjusted for other altered genes"),
    fails(ALT_TIDY$figure6(unadjusted), "not adjusted for other altered genes"))
})
# A key that is too wide for its panel takes a second line, then stops.
local({
  grDevices::cairo_pdf(tempfile(fileext = ".pdf"), family = FIGURE_FONT); on.exit(grDevices::dev.off())
  marks <- data.frame(label = paste("Model number", 1:4), colour = ALT_NAVY, shape = 22)
  stopifnot(attr(alt_key_grob(marks, 200), "height") == ALT_STEP, attr(alt_key_grob(marks, 70), "height") == 2 * ALT_STEP,
    fails(alt_key_grob(marks, 30), "does not fit"))
})

# Every figure has a source entry, a tidy step and a drawing function.
for (figure in names(ALT_FIGURES)) stopifnot(is.na(ALT_FIGURES[[figure]]$source) || is.function(ALT_TIDY[[figure]]),
  exists(if (startsWith(figure, "S")) paste0("alt_figure_", figure) else paste0("alt_", figure), mode = "function"))
# Clustered AUC bars: one cluster per outcome, bars start at 0.5 and an interval below 0.5 is cut there.
local({
  d <- data.frame(group = factor(rep(c("A", "B"), each = 2)), label = factor(rep(c("m1", "m2"), 2)), est = c(.6, .7, .55, .8),
    lo = c(.45, .6, .5, .7), hi = c(.7, .8, .6, .9), colour = "#000000")
  b <- ggplot2::ggplot_build(alt_auc_clusters(d))
  stopifnot(alt_auc_clusters(d)$coordinates$clip == "off")   # value labels near 1.0 are not cut
  stopifnot(all(b$data[[1]]$ymin == .5), b$data[[1]]$xmin[3] - b$data[[1]]$xmax[2] > 1, min(b$data[[3]]$ymin) == .5)
  # The checklist comparison shows intervals below chance.
  checklist <- ggplot2::ggplot_build(alt_auc_clusters(d, floor = .4))
  stopifnot(min(checklist$data[[3]]$ymin) == .45, all(checklist$data[[1]]$ymin == .5))
  # The point at zero remains visible, with vertical intervals for every group.
  q <- data.frame(x = 1:4, label = paste0("Q", 1:4), est = c(0, 4, 16, 34), lo = c(0, 1, 9, 22), hi = c(0, 10, 26, 47),
    events = c(0, 2, 8, 17), n = 1050, colour = "#000000")
  risk <- ggplot2::ggplot_build(alt_probability_points(q, data.frame(label = c("A", "B"), x = c(1.5, 3.5)), "Risk (%)"))
  stopifnot(identical(risk$data[[1]]$ymin, q$lo), identical(risk$data[[1]]$ymax, q$hi),
    identical(risk$data[[2]]$y, q$est), risk$layout$panel_params[[1]]$y.range[1] < 0,
    identical(risk$layout$panel_params[[1]]$x$get_labels(), paste0("Q", 1:4, "\n", c(0, 2, 8, 17), "\n1,050")))
})

# Figure 4a: one shared plot with a cluster per landmark; bars keep the model order and colours.
local({
  a <- expand.grid(model = c("XGBoost", "Age-only Cox", "Dynamic DeepHit", "Elastic-net Cox"), landmark = unname(ALT_LANDMARKS),
    stringsAsFactors = FALSE)
  a <- data.frame(a, estimate = .7, lower = .6, upper = .8)
  bars <- ggplot2::ggplot_build(alt_test_auc(a))$data[[1]]; bars <- bars[order(bars$xmin), ]
  stopifnot(nrow(bars) == 8, identical(bars$fill, rep(unname(ALT_MODEL_COLOURS[intersect(ALT_MODEL_ORDER, a$model)]), 2)))
  # Headings sit over groups of clusters, tick text can differ from the group, and a missing estimate is written n/e.
  d <- data.frame(group = factor(1:4), label = factor("m"), est = c(.6, NA, .7, .8), lo = .55, hi = .9, colour = ALT_NAVY,
    head = factor(c("A", "A", "B", "B")), tick = c("Day 0", "Day 180", "Day 0", "Day 180"))
  layers <- ggplot2::ggplot_build(alt_auc_clusters(d))$data
  text <- unlist(lapply(layers, `[[`, "label"))
  stopifnot(nrow(layers[[1]]) == 3, sum(text == "n/e") == 1, all(c("A", "B") %in% text))
})

# S6: the COMPASS score alone, AUC and hazard ratio. S8: bars per clinical baseline and adjusted hazard ratios.
local({
  grDevices::cairo_pdf(tempfile(fileext = ".pdf"), family = FIGURE_FONT); on.exit(grDevices::dev.off())   # text is measured on the device
  cells <- expand.grid(landmark_days = c(0, 180), endpoint = c("platinum", "nepc_t1_t2_t3", "avpc"), stringsAsFactors = FALSE)
  cohorts <- c("Full", "Metastatic any", "Metastatic at landmark")
  auc <- do.call(rbind, lapply(seq_along(cohorts), function(k) data.frame(model_family = "xgboost_cox", cells, cohort = cohorts[k],
    n = 900 / k, events = 60 / k, mean_auc = .8 - .04 * k, lower = .7 - .04 * k, upper = .9 - .04 * k)))
  auc[nrow(auc), c("mean_auc", "lower", "upper")] <- NA                      # under the event floor: counts only
  hazard <- rbind(data.frame(auc[c("landmark_days", "endpoint", "cohort", "n", "events")], adjusted_for = "none"),
    data.frame(cells, cohort = "Full", n = 900, events = 60, adjusted_for = "metastatic at landmark"))
  hazard <- data.frame(hazard, hazard_ratio = 2, lower = 1.5, upper = c(40, rep(2.7, nrow(hazard) - 1)), p_value = 1e-6, p_interaction = .3)
  source <- list(auc = rbind(auc, transform(auc, model_family = "elastic_net_cox")), hazard = hazard)
  t <- ALT_TIDY$S6(source)
  stopifnot(nrow(t$auc) == 18, !"model" %in% names(t$auc), nrow(t$hazard) == 18, !"adjusted" %in% names(t$hazard))
  moved <- source; moved$hazard$n[1] <- moved$hazard$n[1] - 1
  stopifnot(fails(ALT_TIDY$S6(moved), "different runs"))
  s6 <- alt_figure_S6(c(t, list(manifest = list(n_bootstrap = 1000, min_events = 10))))
  stopifnot(inherits(s6$page, "alt_page"), s6$page$height <= ALT_PAGE_MAX, !grepl("\\((c|d)\\)", s6$caption),
    !grepl("elastic-net Cox \\(a\\)", s6$caption))

  std <- function(shift) data.frame(merge(cells, data.frame(model = c("compass", "baseline", "combined"), mean_auc = c(.75, .62, .78) + shift)),
    n = 500, events = 40, lower = .45, upper = .9, note = NA)
  chz <- data.frame(analysis_set = rep(c("gleason", "somatic"), each = 6), cells, n = 500, events = 40, hazard_ratio = 1.8, lower = 1.3,
    upper = 2.5, p_lrt = 1e-4)
  source <- list(gleason = std(0), tsg = std(.02), hazard = chz)
  t <- ALT_TIDY$S8(source)
  stopifnot(fails(ALT_TIDY$S8(source[c("gleason", "tsg")]), "clinical_baselines_detail"),
    fails(ALT_TIDY$S8(replace(source, "hazard", list(transform(chz, n = 499)))), "different runs"), nrow(t$hazard) == 12)
  s8 <- alt_figure_S8(t)
  stopifnot(inherits(s8$page, "alt_page"), s8$page$height <= ALT_PAGE_MAX)
  for (name in unique(t$auc$baseline)) {
    bars <- ggplot2::ggplot_build(alt_baseline_bars(t$auc[t$auc$baseline == name, ]))$data[[1]]
    stopifnot(nrow(bars) == 18, setequal(bars$fill, ALT_BASELINE_COLOURS), all(bars$ymin == .5))
  }
})
stopifnot(identical(names(ALT_EXPORTS), c("S6", "S8", "figure6")), length(ALT_EXPORTS$S6$tables) == 2,
  identical(unname(ALT_EXPORTS$S8$tables), "clinical_adjusted_hazard.csv"))

# The publication bundle travels with the PDF, even with the standard source offline.
local({
  root <- tempfile("alternative-")
  on.exit(unlink(root, recursive = TRUE))
  config <- list(fig_root = file.path(root, "custom"), data_root = file.path(root, "custom_data"),
    source_root = file.path(root, "standard"))
  spec <- ALT_FIGURES$S5
  standard <- file.path(config$source_root, "manuscript_data", spec$section, spec$source)
  src <- file.path(standard, spec$tables[["auc"]])
  dir.create(dirname(src), recursive = TRUE)
  write.csv(auc, src, row.names = FALSE)
  write.csv(data.frame(file = unname(spec$tables), md5 = alt_md5(src)), file.path(standard, "manifest.csv"), row.names = FALSE)
  stopifnot(alt_prepare_figure("S5", config), file.rename(standard, paste0(standard, "-offline")))
  t <- alt_load_figure("S5", config)
  cache <- alt_table_dir("S5", config)
  writeLines("Synthetic caption", file.path(cache, "caption.txt"))
  pdf <- file.path(config$fig_root, spec$section, paste0(spec$file, ".pdf"))
  dir.create(dirname(pdf), recursive = TRUE)
  alt_save_page(alt_page(20, list(alt_panel(grid::textGrob("Test"), 0, 0, 20, 20))), pdf)
  bundle <- alt_publish_manuscript("S5", config, t$manifest)
  index <- alt_read(file.path(config$fig_root, "manuscript_data", "index.csv"))
  meta <- jsonlite::fromJSON(file.path(bundle, "provenance.json"))
  stopifnot(identical(sort(index$role), c("documentation", "plot_data", "statistics")),
    identical(index$md5, alt_md5(file.path(config$fig_root, "manuscript_data", index$file))),
    identical(meta$figure_md5, alt_md5(pdf)), !("path" %in% names(meta$sources)),
    identical(alt_md5(file.path(bundle, "plot_data", "auc.csv")), alt_md5(file.path(cache, "auc.csv"))),
    identical(alt_md5(file.path(bundle, "statistics", "auc.csv")), t$manifest$sources$md5),
    identical(readLines(file.path(bundle, "caption.txt")), "Synthetic caption"))
  writeLines("changed", file.path(cache, "statistics", "auc.csv"))
  stopifnot(fails(alt_load_figure("S5", config), "changed manuscript inputs"))
})


# Files under an earlier number are archived with their data, also when the same data was archived before.
for (case in list(c("S9", "supplement"), c("figure5", "main"))) local({
  root <- tempfile("retired-"); on.exit(unlink(root, recursive = TRUE))
  config <- list(fig_root = file.path(root, "set"), data_root = file.path(root, "set_data"))
  name <- ALT_RETIRED[[case[1]]][1]; pdf <- file.path(config$fig_root, case[2], paste0(name, ".pdf"))
  data <- file.path(config$fig_root, "manuscript_data", case[2], name)
  for (k in 1:2) {
    dir.create(dirname(pdf), recursive = TRUE, showWarnings = FALSE); dir.create(data, recursive = TRUE)
    writeLines("x", pdf); writeLines("y", file.path(data, "manifest.csv"))
    alt_retire(case[1], config); stopifnot(!file.exists(pdf), !dir.exists(data))
  }
  kept <- list.files(file.path(config$data_root, "retired"))
  stopifnot(length(kept) == 3, sum(grepl("[.]pdf$", kept)) == 1)
})

# The COMPASS score keeps one colour wherever it is compared, and no figure sets its own page width or type size.
stopifnot(ALT_BASELINE_COLOURS[["score"]] == ALT_MODEL_COLOURS[["XGBoost"]])
source_text <- unlist(lapply(c("alt_main_figures.R", "alt_supplement_figures.R"), function(f) readLines(file.path("COMPASS/figures", f))))
stopifnot(!any(grepl("\\)\\), width = |element_text\\(size = [0-9]|fontsize = [0-9]", source_text)))

cat("test_alt_figures: OK\n")
