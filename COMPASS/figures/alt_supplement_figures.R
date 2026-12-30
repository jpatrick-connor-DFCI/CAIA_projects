# Alternative supplementary figures S1-S9 (from S2 on, one lower than the standard numbers); same contract as alt_main_figures.R.

alt_two_landmarks <- function(days) alt_order(alt_landmark(days), unname(ALT_LANDMARKS))
ALT_AUC_COLUMNS <- list(list(column = "counts", head = "Events/N"), list(column = "ci", head = "AUC(t) (95% CI)"))

# ---- S1 ---------------------------------------------------------------------
alt_figure_S1 <- function(t) {
  s <- t$selection; H <- 76.5; W <- ALT_COLUMN; row_h <- H / nrow(s); y <- H - (seq_len(nrow(s)) - .5) * row_h; bar <- 61
  s$label <- sub("No bladder, lung, head and neck, or testicular cancer after first ADT",
    "No other platinum-treated cancer", s$label, fixed = TRUE)
  s$label <- sub("\u22655 PSA tests", "At least 5 PSA tests", s$label, fixed = TRUE)
  text <- function(x, y, label, hjust = 0, colour = ALT_INK, role = "text") ggplot2::annotate("text", x = x, y = y, label = label,
    hjust = hjust, size = alt_size(role), family = FIGURE_FONT, colour = colour)
  a <- ggplot2::ggplot() + ggplot2::coord_cartesian(xlim = c(0, W), ylim = c(0, H), expand = FALSE, clip = "off") + ggplot2::theme_void() +
    ggplot2::annotate("rect", xmin = 0, xmax = bar * s$n / max(s$n), ymin = y - 3.9, ymax = y - 1.7, fill = ALT_NAVY) +
    text(0, y + 1.2, s$label) + text(W - 16, y + 1.2, alt_count(s$n), 1) +
    text(W - 1, y[-1] + 1.2, paste0("\u2212", alt_count(s$removed[-1])), 1, ALT_MUTED, "small") +
    text(W - 16, H + 2.2, "Patients", 1, ALT_MUTED, "small") + text(W - 1, H + 2.2, "Excluded", 1, ALT_MUTED, "small")
  km <- data.frame(stratum = "All", time = t$km$time, survival = t$km$surv, lower = t$km$lower, upper = t$km$upper)
  b <- alt_km(km, data.frame(stratum = "All", label = "All", colour = ALT_NAVY), ylab = "Platinum-free (%)", xlab = "Years from ADT start", from = 80)
  histogram <- function(panel, title, room = .05) {
    d <- t$histogram[t$histogram$panel == panel, ]; q <- t$summary[t$summary$panel == panel, ]; year <- 365.25
    ggplot2::ggplot(d) + ggplot2::geom_rect(ggplot2::aes(xmin = pmax(xmin, 0) / year, xmax = xmax / year, ymin = 0, ymax = count),
        fill = ALT_PALE, colour = "white", linewidth = .1) +
      ggplot2::geom_vline(xintercept = q$median / year, colour = ALT_NAVY, linewidth = ALT_CURVE) +
      ggplot2::annotation_custom(grid::textGrob(sprintf("n = %s\nMedian %s years\n(IQR %s\u2013%s)", alt_count(q$n), alt_fixed(q$median / year, 1),
        alt_fixed(q$q25 / year, 1), alt_fixed(q$q75 / year, 1)), .98, .97, hjust = 1, vjust = 1, gp = alt_gp("small"))) +
      ggplot2::scale_x_continuous(expand = ggplot2::expansion(mult = c(0, .02))) +
      ggplot2::scale_y_continuous(breaks = function(x) unique(round(pretty(x, 4))), labels = alt_count, expand = ggplot2::expansion(mult = c(0, room))) + ggplot2::labs(x = title, y = "Patients") + alt_theme()
  }
  h <- alt_align(list(histogram("span", "Years of laboratory records"), histogram("to_adt", "Years from diagnosis to ADT"),
    histogram("to_platinum", "Years from ADT to platinum", room = .4)), "heights")
  page <- alt_page(156.5, c(list(alt_panel(a, 0, 0, W, 85.5, "a"),
    alt_panel(b, W + ALT_GAP, 0, W, 85.5, "b")),
    lapply(1:3, function(i) alt_panel(h[[i]], (i - 1) * (ALT_THIRD + ALT_GAP), 89.5, ALT_THIRD, 67, letters[i + 2]))))
  list(page = page, caption = paste0("Extended Data Fig. 1. Cohort assembly, follow-up and platinum treatment.\n\n(a) Cumulative ",
    "selection of the PROFILE prostate cancer cohort, with patients remaining and excluded at each step. Other platinum-treated ",
    "cancers are bladder, lung, head and neck, and testicular cancer after first ADT. (b) Kaplan-Meier curve of freedom from platinum ",
    "treatment from ADT start in ", alt_count(max(t$km$n.risk)), " patients at risk, censored at death or last contact and at 10 years, with a pointwise 95% ",
    "confidence interval. (c) Span of ",
    "each patient's laboratory record. (d) Time from prostate cancer diagnosis to ADT start, shown to the 99th percentile. (e) Time ",
    "from ADT start to platinum in patients given platinum. Vertical lines in c to e mark medians. ADT, androgen-deprivation therapy; ",
    "IQR, interquartile range; PARPi, poly(ADP-ribose) polymerase inhibitor; PSA, prostate-specific antigen."))
}

# ---- S2 (includes the agreement table from standard S2) ----------------------
alt_figure_S2 <- function(t) {
  if (is.null(t$agreement) || is.null(t$summary)) stop("S2 needs standard S2 as well. Rerun alt_final_figure_data_prep.R.")
  W <- ALT_WIDTH; matrix_w <- 67; right <- matrix_w + ALT_GAP
  d <- t$agreement; levels <- c("Local", "Metastatic")
  a <- alt_heatmap(d, "second", "first", "LLM", "ADT intent", levels, levels,
    paste0(alt_count(d$n), "\n", alt_fixed(100 * d$fraction, 1), "%")) + ggplot2::theme(aspect.ratio = 1)
  r <- t$rate[t$rate$endpoint == "Platinum", ]; cohorts <- unique(r$cohort)
  # Cohort size and events as slim bars on one scale; the counts are printed because events are small on it.
  bars <- rbind(data.frame(cohort = r$cohort, n = r$n, what = "Eligible patients"),
    data.frame(cohort = r$cohort, n = r$events, what = "Patients given platinum"))
  bars$cohort <- factor(bars$cohort, rev(cohorts)); labels <- r; labels$cohort <- factor(labels$cohort, rev(cohorts))
  labels$text <- paste0(alt_events(labels$events, labels$n), ifelse(labels$events < 25, "*", ""))
  colours <- c("Eligible patients" = ALT_PALE, "Patients given platinum" = ALT_NAVY)
  b <- ggplot2::ggplot(bars, ggplot2::aes(n, cohort)) + ggplot2::geom_col(ggplot2::aes(fill = what), position = "identity", width = .38) +
    ggplot2::geom_text(data = labels, ggplot2::aes(label = text), hjust = 0, nudge_x = 40, size = alt_size("small"), family = FIGURE_FONT, colour = ALT_INK) +
    ggplot2::scale_fill_manual(values = colours) +
    ggplot2::scale_x_continuous(breaks = c(0, 1000, 2000), labels = alt_count, limits = c(0, 1.45 * max(r$n)), expand = ggplot2::expansion(0)) +
    ggplot2::labs(x = "Patients", y = NULL) + alt_theme() +
    alt_named_rows(hjust = 0, margin = ggplot2::margin(r = 3, unit = "mm"))
  h <- t$hazard; statistic <- c("Mean", "Minimum", "Maximum", "Last"); keep <- h$q_value < .05
  c_h <- 26 + 4.6 * length(cohorts) * (length(statistic) + .3)
  wrapped <- vapply(cohorts, function(x) paste(strwrap(x, 17), collapse = "\n"), "")   # names sit left of their four rows
  c_panel <- alt_forest(data.frame(block = factor(h$analyte, c("Higher PSA", "Lower testosterone")), group = factor(h$cohort, cohorts, wrapped),
      label = factor(h$statistic, statistic), est = h$estimate, lo = h$lower, hi = h$upper, colour = ifelse(keep, ALT_NAVY, ALT_NEUTRAL), significant = keep,
      ci = alt_ci(h$estimate, h$lower, h$upper), q = alt_p(h$q_value)), W, c_h,
    alt_axis(range(.85, 1.8, h$lower, h$upper, finite = TRUE), c(1, 1.2, 1.5, 1.8),
      "Hazard ratio per SD", ref = 1, log = TRUE),
    list(list(column = "ci", head = "HR (95% CI)"), list(column = "q", head = "italic(q)", parse = TRUE, parse_head = TRUE)),
    group_w = 28, label_w = 17.5, block_gap = 4, group_gap = .3)
  key <- data.frame(label = names(colours), colour = unname(colours), shape = 22)
  sig <- data.frame(label = c("italic(q)*' < 0.05'", "'Not significant'"), colour = c(ALT_NAVY, ALT_NEUTRAL), shape = unname(ALT_TEST_SHAPES), parse = TRUE)
  page <- alt_page(80 + c_h, list(alt_panel(a, 0, 0, matrix_w, 62, "a"),
    alt_panel(b, right, 0, W - right, 62, "b"),
    alt_key_panel(key, right, 62, W - right),
    alt_panel(c_panel, 0, 68, W, c_h + ALT_HEAD, "c"),
    alt_key_panel(sig, 0, 68 + c_h + ALT_HEAD + .5, W)))
  list(page = page, caption = paste0("Extended Data Fig. 2. Metastatic status, cohort size and laboratory associations at Dana-Farber.\n\n",
    "(a) ADT treatment intent and the large language model (LLM) agreed on metastatic status for ",
    alt_fixed(100 * t$summary$agreement, 1), "% of ", alt_count(t$summary$n_paired), " patients using the whole record. ",
    "Cells give counts and row percentages. (b) Eligible patients and those given platinum, by ADT day 180 cohort definition. ",
    "Cohorts overlap. Labels give patients given platinum/eligible patients", if (any(r$events < 25)) " and an asterisk marks fewer than 25 events", ". (c) Cox hazard ratios for platinum treatment per standard deviation of PSA (higher) and testosterone (lower, so ratios above 1 mean ",
    "greater hazard with lower testosterone) up to the landmark, with 95% confidence intervals; grey diamonds mark Benjamini-Hochberg q \u2265 ",
    "0.05. ADT, androgen-deprivation therapy; HR, hazard ratio; PSA, prostate-specific antigen; SD, standard deviation."))
}

# ---- S3 ---------------------------------------------------------------------
# One checklist per landmark: the rule, then the items with empty boxes to tick.
alt_checklist_card <- function(d, W, H) {
  d <- d[order(d$position), ]; at <- H - 13.6 - (seq_len(nrow(d)) - 1) * 6.4
  put <- function(x, y, label, role = "text", face = "plain", colour = ALT_INK) ggplot2::annotate("text", x = x, y = y, label = label,
    hjust = 0, size = alt_size(role), family = FIGURE_FONT, fontface = face, colour = colour)
  ggplot2::ggplot() + ggplot2::coord_cartesian(xlim = c(0, W), ylim = c(0, H), expand = FALSE, clip = "off") + ggplot2::theme_void() +
    ggplot2::annotate("rect", xmin = .2, xmax = W - .2, ymin = .2, ymax = H - .2, fill = NA, colour = ALT_RULE, linewidth = .25) +
    put(3, H - 4.6, paste0(d$landmark[1], ", ", d$horizon[1], " horizon"), face = "bold") +
    ggplot2::annotate("text", x = W - 3, y = H - 4.6, label = paste0("Flag if at least ", d$needed[1], " of ", d$of[1]), hjust = 1,
      size = alt_size("text"), family = FIGURE_FONT, colour = ALT_INK) +
    ggplot2::annotate("segment", x = 3, xend = W - 3, y = H - 8.6, yend = H - 8.6, colour = ALT_RULE, linewidth = .25) +
    ggplot2::annotate("rect", xmin = 3, xmax = 6, ymin = at - 1.5, ymax = at + 1.5, fill = "white", colour = ALT_NAVY, linewidth = .3) +
    put(9, at, d$item)
}
alt_figure_S3 <- function(t) {
  a <- t$auc; a$checklist <- factor(a$checklist, c("Checklist", "Age-only checklist"))
  colours <- c("Checklist" = ALT_NAVY, "Age-only checklist" = ALT_NEUTRAL)
  bars <- alt_align(lapply(unname(ALT_LANDMARKS), function(day) {
    d <- a[a$landmark == day, ]
    group <- paste0(d$horizon, "\n", alt_events(d$events, d$n))
    alt_auc_clusters(data.frame(group = factor(group, unique(group[order(d$horizon)])), label = d$checklist,
      est = d$estimate, lo = d$lower, hi = d$upper, colour = unname(colours[d$checklist])),
      title = day, ylab = "AUC", floor = .4)
  }), "heights")
  key <- data.frame(label = c("Laboratory items", "Age only"), colour = unname(colours), shape = 22)
  items <- t$items[t$items$checklist == "Checklist", ]; W <- ALT_COLUMN; x2 <- W + ALT_GAP
  height <- function(h) 11 + 6.4 * max(table(items$landmark[items$horizon == h]))
  card <- function(day, horizon) alt_checklist_card(items[items$landmark == day & items$horizon == horizon, ], W, height(horizon))
  y1 <- ALT_BARS + 9; y2 <- y1 + ALT_HEAD + height("1-year") + 4
  page <- alt_page(y2 + ALT_HEAD + height("5-year") + .5, list(
    alt_panel(bars[[1]], 0, 0, W, ALT_BARS, "a"),
    alt_panel(bars[[2]], x2, ALT_HEAD, W, ALT_BARS - ALT_HEAD),
    alt_key_panel(key, 0, ALT_BARS + .5, W), alt_key_panel(key, x2, ALT_BARS + .5, W),
    alt_panel(card("ADT day 0", "1-year"), 0, y1, W, ALT_HEAD + height("1-year"), "b"),
    alt_panel(card("ADT day 180", "1-year"), x2, y1 + ALT_HEAD, W, height("1-year")),
    alt_panel(card("ADT day 0", "5-year"), 0, y2, W, ALT_HEAD + height("5-year"), "c"),
    alt_panel(card("ADT day 180", "5-year"), x2, y2 + ALT_HEAD, W, height("5-year"))))
  list(page = page, caption = paste0("Extended Data Fig. 3. Federated checklists for platinum treatment.\n\n(a) Area under the ",
    "receiver-operating-characteristic curve (AUC) in held-out test patients for checklists of laboratory items and for a one-item ",
    "age checklist (grey) at ADT days 0 and 180, with 95% confidence intervals. Bars start at 0.5. Counts give events/patients. (b,c) The laboratory ",
    "checklists for platinum within 1 year (b) and 5 years (c): a patient is flagged when at least the stated number of items is ",
    "ticked. ADT, androgen-deprivation therapy; ALP, alkaline phosphatase; PSA, prostate-specific antigen."))
}

# ---- S4, S5 -----------------------------------------------------------------
alt_figure_S4 <- function(t) list(page = alt_model_figure(t), caption = paste0(
  "Extended Data Fig. 4. Federated elastic-net Cox and XGBoost models with adjustment terms at inference.\n\nThe primary models ",
  "(Figures 4 to 6) drop the adjustment terms, the number of tests of each laboratory value and the missing-value indicators, at ",
  "inference. This figure keeps them in the same four-site models. Dynamic DeepHit was not refit and repeats Figure 4. (a) Mean ",
  "AUC(t) in held-out test patients at ADT days 0 and 180, with an age-only baseline (grey); bars start at 0.5 and lines are 95% ",
  "confidence intervals. (b) The ", ALT_TOP, " largest elastic-net Cox coefficients at each landmark, as hazard ratios on a logarithmic ",
  "axis. (c) The ", ALT_TOP, " largest XGBoost split gains. ", ALT_FEATURE_NOTE, " Inputs marked missing are missing-value ",
  "indicators, and no. of tests is the number of tests.\n\n",
  ALT_MODEL_NOTE))
alt_figure_S5 <- function(t) {
  a <- t$auc; shown_models <- intersect(ALT_MODEL_ORDER, a$model)
  stopifnot(a$model %in% ALT_MODEL_ORDER, a$endpoint %in% ALT_ENDPOINT_ORDER, length(shown_models) <= 3)
  models <- stats::setNames(c(ALT_STEEL, ALT_PALE)[cumsum(shown_models != "XGBoost")], shown_models)
  models[names(models) == "XGBoost"] <- ALT_NAVY
  bars <- alt_align(lapply(c(0, 180), function(day) { d <- a[a$landmark_days == day, ]
    # Events and patients depend on the endpoint and the landmark, not on the model, so they sit once under each cluster.
    counts <- tapply(alt_events(d$events, d$n), d$endpoint, function(x) { stopifnot(length(unique(x)) == 1); x[1] })
    shown <- intersect(ALT_ENDPOINT_ORDER, d$endpoint)
    alt_auc_clusters(data.frame(group = factor(paste0(d$endpoint, "\n", counts[d$endpoint]), paste0(shown, "\n", counts[shown])),
      label = factor(d$model, shown_models), est = d$estimate, lo = d$lower, hi = d$upper, colour = unname(models[d$model])),
      title = unname(ALT_LANDMARKS[as.character(day)])) }), "widths")
  key <- data.frame(label = names(models), colour = unname(models), shape = 22)
  # The landmark names are level with the letters, not on a line below them.
  bars_h <- ALT_BARS - ALT_HEAD; y2 <- bars_h + 7
  page <- alt_page(y2 + bars_h + 6, list(
    alt_panel(grid::nullGrob(), 0, 0, ALT_WIDTH, ALT_HEAD, "a"), alt_panel(bars[[1]], 0, 0, ALT_WIDTH, bars_h),
    alt_key_panel(key, 0, bars_h + .5, ALT_WIDTH),
    alt_panel(grid::nullGrob(), 0, y2, ALT_WIDTH, ALT_HEAD, "b"), alt_panel(bars[[2]], 0, y2, ALT_WIDTH, bars_h),
    alt_key_panel(key, 0, y2 + bars_h + .5, ALT_WIDTH)))
  list(page = page, caption = paste0(
    "Extended Data Fig. 5. Transfer of the three platinum-trained federated models to Dana-Farber.\n\nMean AUC(t) with 95% ",
    "confidence intervals at ADT day 0 (a) and day 180 (b), with events/patients under each endpoint. The models were trained on platinum ",
    "treatment at Fred Hutch, Johns Hopkins and Memorial Sloan Kettering and applied unchanged. Bars start at 0.5, and intervals ",
    "that reach below 0.5 are cut there. XGBoost bars repeat the means of Figure 5a. ", ALT_NO_ADJUSTMENT,
    " Dynamic DeepHit was not refit without these terms and is used as delivered. ADT, androgen-deprivation therapy; AUC(t), ",
    "time-dependent area under the receiver-operating-characteristic curve; AVPC, aggressive-variant prostate cancer; NEPC, ",
    "neuroendocrine prostate cancer."))
}
# Hazard ratios per SD of the score: one log axis wide enough for every estimate; intervals beyond it end in an arrow.
alt_hr_axis <- function(est) {
  est <- est[is.finite(est)]; limits <- c(min(.8, .9 * est), max(4.4, 1.12 * est))
  breaks <- 2^(-3:5); breaks <- breaks[breaks >= limits[1] & breaks <= limits[2]]
  alt_axis(limits, breaks, paste("Hazard ratio per SD of", ALT_SCORE), ref = 1, log = TRUE, labels = format(breaks, drop0trailing = TRUE, trim = TRUE))
}
alt_figure_S6 <- function(t) {
  cohorts <- c("All patients", "Metastatic, any time", "Metastatic by landmark")
  colours <- stats::setNames(c(ALT_NEUTRAL, ALT_STEEL, ALT_NAVY), cohorts)
  forest <- function(d, H, axis, columns, ...) alt_forest(data.frame(
      block = alt_two_landmarks(d$landmark_days), group = alt_order(d$endpoint, ALT_ENDPOINT_ORDER), label = factor(d$cohort, cohorts),
      est = d$estimate, lo = d$lower, hi = d$upper, colour = alt_recode(d$cohort, colours, "metastatic cohort"), ...),
    ALT_WIDTH, H, axis, columns, group_w = 28, label_w = 0, block_gap = 4)
  a <- t$auc; h <- t$hazard; forest_h <- 67.75
  panels <- list(
    forest(a, forest_h, ALT_AUC_AXIS, ALT_AUC_COLUMNS, counts = alt_events(a$events, a$n), ci = alt_ci(a$estimate, a$lower, a$upper)),
    forest(h, forest_h, alt_hr_axis(h$estimate), list(list(column = "ci", head = "HR (95% CI)"),
        list(column = "p", head = "italic(P)", parse = TRUE, parse_head = TRUE)),
      significant = h$p_value < .05, ci = alt_ci(h$estimate, h$lower, h$upper), p = alt_p(h$p_value)))
  high <- forest_h + ALT_HEAD; y <- c(0, high + 9); height <- y[2] + high + 6
  panels <- lapply(seq_along(panels), function(i) alt_panel(panels[[i]], 0, y[i], ALT_WIDTH, high, letters[i]))
  cohort_key <- data.frame(label = cohorts, colour = unname(colours), shape = 21)
  panels <- c(panels, list(alt_key_panel(cohort_key, 0, y[1] + high + .5, ALT_WIDTH),
    alt_key_panel(alt_test_key(cohort_key, fill = "white"), 0, y[2] + high + .5, ALT_WIDTH)))
  if (isTRUE(t$manifest$synthetic)) panels <- c(panels, list(alt_synthetic_mark(height)))
  list(page = alt_page(height, panels), caption = paste0(
    "Extended Data Fig. 6. Transfer of the platinum-trained XGBoost score to Dana-Farber in metastatic disease.\n\n",
    "The XGBoost score at ADT days 0 and 180 in all scored patients (grey) and two metastatic cohorts. Metastatic, any time: ",
    "metastatic by the large language model (LLM) or by ADT treatment intent, using the whole record. Metastatic by landmark: a ",
    "dated metastasis from the LLM, or the first treatment given only for metastatic disease in the ADT-intent classification ",
    "(taxane, mitoxantrone, radium-223, sipuleucel-T or estramustine), on or before the landmark. The any-time cohort uses ",
    "information from after the landmark and is a retrospective stratum; only the by-landmark cohort could be identified at ",
    "prediction. Cohorts are subsets of the Figure 5a risk sets and the model is not refit. (a) Mean AUC(t) with 95% confidence ",
    "intervals from ", alt_count(t$manifest$n_bootstrap), " patient bootstrap draws stratified by event status; the dashed line marks 0.5. ",
    "(b) Cox hazard ratio per standard deviation (SD) of the score with 95% Wald intervals and nominal two-sided Wald P values, in ",
    "all patients and within each metastatic cohort. ", ALT_TEST_NOTE, " The ",
    "score is standardized in all scored patients of each endpoint and landmark. Cells with fewer than ", t$manifest$min_events, " events are not estimated (n/e). An arrow marks an interval that leaves the axis. ", ALT_NO_ADJUSTMENT,
    " ADT, androgen-deprivation therapy; AUC(t), time-dependent area under the receiver-operating-characteristic curve; AVPC, ",
    "aggressive-variant prostate cancer; HR, hazard ratio; NEPC, neuroendocrine prostate cancer."))
}

# ---- S7 ---------------------------------------------------------------------
alt_figure_S7 <- function(t) {
  h <- t$hazard; outcomes <- unique(h$outcome); wide <- 116.5; narrow <- ALT_WIDTH - wide - ALT_GAP; high <- 62
  if (!identical(alt_events(h$events, h$n), alt_events(t$auc$events, t$auc$n)[match(paste(h$outcome, h$landmark_days),
      paste(t$auc$outcome, t$auc$landmark_days))])) stop("S7: the two panels count different patients")
  short <- function(x) sub(", ", ",\n", x, fixed = TRUE)
  a <- alt_forest(data.frame(group = factor(short(h$outcome), short(outcomes)), label = factor(h$landmark_days, c(0, 180)), est = h$estimate,
      lo = h$lower, hi = h$upper, filled = h$landmark_days == 180, significant = h$p_value < .05,
      colour = unname(ALT_DAY_COLOURS[as.character(h$landmark_days)]), counts = alt_events(h$events, h$n), ci = alt_ci(h$estimate, h$lower, h$upper), p = alt_p(h$p_value)),
    wide, high, alt_axis(c(.9, 8), c(1, 2, 4, 8), "Hazard ratio per SD", ref = 1, log = TRUE),
    list(list(column = "counts", head = "Events/N"), list(column = "ci", head = "HR (95% CI)"),
      list(column = "p", head = "italic(P)", parse = TRUE, parse_head = TRUE)),
    group_w = 28, label_w = 0, block_titles = FALSE)
  d <- t$auc; tick <- function(x) sub("never tier", "never\ntier", short(x), fixed = TRUE)
  b <- alt_auc_clusters(data.frame(group = factor(tick(d$outcome), tick(outcomes)), label = factor(d$landmark_days, c(0, 180)),
    est = d$estimate, lo = d$lower, hi = d$upper, colour = unname(ALT_DAY_COLOURS[as.character(d$landmark_days)])))
  key <- data.frame(label = c("Day 0", "Day 180"), colour = unname(ALT_DAY_COLOURS), shape = 22)
  page <- alt_page(high + ALT_HEAD + 6, list(alt_panel(a, 0, 0, wide, high + ALT_HEAD, "a"),
    alt_key_panel(alt_test_key(ALT_LANDMARK_KEY), 0, high + ALT_HEAD + .5, wide),
    alt_panel(b, wide + ALT_GAP, 0, narrow, high + ALT_HEAD, "b"), alt_key_panel(key, wide + ALT_GAP, high + ALT_HEAD + .5, narrow)))
  list(page = page, caption = paste0("Extended Data Fig. 7. Specificity of the transferred XGBoost score across NEPC tiers.\n\n",
    "Three contrasts against patients without any recorded NEPC: tiers 1\u20133; tiers 2\u20133 without patients who ever had tier 1; and tier 3 ",
    "without patients who ever had tier 1 or 2. (a) Cox hazard ratio per standard deviation of the score with 95% Wald intervals and ",
    "nominal two-sided Wald P values. ", ALT_LANDMARK_NOTE, " (b) Mean AUC(t) with patient-bootstrap 95% confidence intervals. Bars start at 0.5, and intervals that ",
    "reach below 0.5 are cut there. Events/N in a applies to both panels.\n\nExclusions use the whole record, so these are ",
    "retrospective contrasts and not deployable risk groups. They share controls and overlap in cases. Patients with missing labels or ",
    "NEPC without a tier are excluded, as are patients with a prior or undated target event. Follow-up is censored at death or last ",
    "contact and 3,650 days after the landmark. The integration window of mean AUC(t) can differ between contrasts. ", ALT_NO_ADJUSTMENT,
    " ADT, androgen-deprivation therapy; AUC(t), time-dependent area under the receiver-operating-characteristic curve; HR, hazard ",
    "ratio; NEPC, neuroendocrine prostate cancer; SD, standard deviation."))
}

# ---- S8 ---------------------------------------------------------------------
# Mean AUC(t) of the score, one clinical baseline and both together: a pair of clusters (day 0, day 180) per endpoint.
ALT_BASELINE_COLOURS <- c(score = ALT_NAVY, baseline = ALT_NEUTRAL, combined = ALT_STEEL)
alt_baseline_bars <- function(d) {
  shown <- c("Platinum", "NEPC tiers 1\u20133", "AVPC")
  d$role <- ifelse(d$model == ALT_SCORE, "score", ifelse(grepl(ALT_SCORE, d$model, fixed = TRUE), "combined", "baseline"))
  d$cell <- factor(paste(d$endpoint, d$landmark_days), paste(rep(shown, each = 2), c(0, 180)))
  d <- d[order(d$cell, match(d$role, names(ALT_BASELINE_COLOURS))), ]
  tick <- paste0("Day ", d$landmark_days, "\n", alt_events(d$events, d$n))
  if (anyNA(d$cell) || anyDuplicated(d[c("cell", "role")]) || any(tapply(tick, d$cell, function(x) length(unique(x))) != 1L))
    stop("S8: expected three models of the same patients in each endpoint and landmark")
  # Two cells can have the same counts, so clusters are told apart by cell and labelled by `tick`.
  alt_auc_clusters(data.frame(group = d$cell, tick = tick, head = factor(d$endpoint, shown),
    label = factor(d$role, names(ALT_BASELINE_COLOURS)), est = d$estimate, lo = d$lower, hi = d$upper,
    colour = unname(ALT_BASELINE_COLOURS[d$role])))
}
alt_figure_S8 <- function(t) {
  shown <- c("Platinum", "NEPC tiers 1\u20133", "AVPC"); tsg <- alt_inline(ALT_TSG); baselines <- c(ALT_GLEASON, tsg)
  bars <- alt_align(lapply(baselines, function(b) alt_baseline_bars(t$auc[t$auc$baseline == b, ])))
  key <- function(name) data.frame(label = c(paste(ALT_SCORE, "alone"), paste("Age +", name), paste("Age +", name, "+", ALT_SCORE)),
    colour = unname(ALT_BASELINE_COLOURS), shape = 22)
  h <- t$hazard; c_h <- 57; head <- function(b) paste("Adjusted for age +", b)
  hazard <- alt_forest(data.frame(block = factor(head(h$baseline), head(baselines)), group = factor(h$endpoint, shown),
      label = factor(h$landmark_days, c(0, 180)), est = h$estimate, lo = h$lower, hi = h$upper, filled = h$landmark_days == 180,
      significant = h$p_value < .05, colour = unname(ALT_DAY_COLOURS[as.character(h$landmark_days)]), ci = alt_ci(h$estimate, h$lower, h$upper), p = alt_p(h$p_value)),
    ALT_WIDTH, c_h, alt_hr_axis(h$estimate), list(list(column = "ci", head = "HR (95% CI)"),
      list(column = "p", head = "italic(P)", parse = TRUE, parse_head = TRUE)),
    group_w = 28, label_w = 0, block_gap = 4)
  # The endpoint and baseline names are level with the letters, not on a line below them.
  bar_h <- ALT_BARS + 8 - ALT_HEAD; y <- c(0, 1, 2) * (bar_h + 7)
  letter <- function(tag, y) alt_panel(grid::nullGrob(), 0, y, ALT_WIDTH, ALT_HEAD, tag)
  page <- alt_page(y[3] + c_h + 6, list(letter("a", y[1]), letter("b", y[2]), letter("c", y[3]),
    alt_panel(bars[[1]], 0, y[1], ALT_WIDTH, bar_h), alt_key_panel(key("Gleason score"), 0, y[1] + bar_h + .5, ALT_WIDTH),
    alt_panel(bars[[2]], 0, y[2], ALT_WIDTH, bar_h), alt_key_panel(key(tsg), 0, y[2] + bar_h + .5, ALT_WIDTH),
    alt_panel(hazard, 0, y[3], ALT_WIDTH, c_h),
    alt_key_panel(alt_test_key(ALT_LANDMARK_KEY), 0, y[3] + c_h + .5, ALT_WIDTH)))
  list(page = page, caption = paste0("Extended Data Fig. 8. What the ", ALT_SCORE, " adds to clinical baselines at Dana-Farber.\n\n",
    "The XGBoost score was trained on platinum at the other three institutions and applied unchanged. Each baseline is compared with ",
    "the score in the same patients within each endpoint and landmark. (a) Mean AUC(t) of the score alone, of age and Gleason score, ",
    "and of all three, at ADT days 0 and 180, in patients with a prior Gleason score. (b) The same for age and the number of altered ",
    "TP53, RB1 and PTEN genes (altered tumor suppressor genes, TSGs), at days 0 and 180 after the sequencing report closest to ADT ",
    "start. Baseline and combined Cox models were fitted for each endpoint at Dana-Farber with 5-fold cross-validation. Lines are 95% ",
    "intervals from patient bootstrap draws and events/patients are under each cluster. Bars start at 0.5, and intervals that reach ",
    "below 0.5 are cut there. (c) Cox hazard ratio per standard deviation (SD) of the score in a model with the baseline's variables, ",
    "fitted to all patients of the cell, with 95% Wald intervals; P values are from likelihood-ratio tests for adding the score. ",
    ALT_LANDMARK_NOTE, " Counts in a and b apply to c. An arrow marks an interval that leaves the axis. Unavailable estimates are ",
    "marked n/e. Estimates based on few events may be imprecise. ", ALT_NO_ADJUSTMENT, " ADT, androgen-deprivation therapy; AUC(t), ",
    "time-dependent area under the receiver-operating-characteristic curve; AVPC, aggressive-variant prostate cancer; HR, hazard ",
    "ratio; NEPC, neuroendocrine prostate cancer."))
}

# ---- S9 --------------------------------------------------------------------
alt_figure_S9 <- function(t) {
  W <- ALT_WIDTH
  shown <- c("Platinum", "NEPC tiers 1\u20133", "AVPC")
  # Endpoint in bold as the strip, with `note` under it in plain text.
  strip <- function(note) list(ggplot2::facet_wrap(~panel, nrow = 1), ggplot2::coord_cartesian(clip = "off"), alt_named_rows(),
    ggplot2::theme(panel.spacing.x = alt_mm(5), strip.text = ggplot2::element_text(margin = ggplot2::margin(2, 0, 16, 0)), strip.clip = "off"),
    ggplot2::geom_text(data = data.frame(panel = factor(shown, shown), note = note), ggplot2::aes(x = -Inf, y = Inf, label = note),
      hjust = 0, vjust = -.7, size = alt_size("small"), family = FIGURE_FONT, colour = ALT_INK, inherit.aes = FALSE))
  s <- t$shap; top <- utils::head(unique(s$label[order(s$rank)]), 5); s <- s[s$label %in% top, ]   # the export has 12
  s$row <- factor(s$label, rev(top))
  head <- unique(s[c("endpoint", "flagged", "cases")]); head <- head[match(shown, head$endpoint), ]
  s$panel <- factor(s$endpoint, shown)
  a <- ggplot2::ggplot(s, ggplot2::aes(estimate, row)) +
    ggplot2::geom_segment(ggplot2::aes(x = 0, xend = estimate, yend = row), colour = ALT_NAVY, linewidth = ALT_CI) +
    ggplot2::geom_vline(xintercept = 0, colour = ALT_INK, linewidth = ALT_LINE) +
    ggplot2::geom_point(colour = ALT_NAVY, size = ALT_DOT, shape = 16) +
    ggplot2::scale_x_continuous(breaks = seq(0, 2, .2), expand = ggplot2::expansion(mult = c(0, .05))) +
    ggplot2::labs(x = "Mean |SHAP| (log hazard)", y = NULL) + alt_theme() +
    strip(paste0(head$flagged, " flagged of ", head$cases, " cases"))
  # Two of the export's 8 tests are not drawn, and its remainder row does not include them (see the caption).
  g <- t$gap[!t$gap$label %in% c("Neutrophils", "Platelets"), ]; group <- c("Caught cases" = ALT_NAVY, "Missed cases" = ALT_ORANGE, "Flagged without event" = ALT_NEUTRAL)
  rows <- c(unique(g$label[g$row_type == "lab"]), unique(g$label[g$row_type == "remainder"]), unique(g$label[g$row_type == "total"]))
  g$y <- length(rows) + 1 - match(g$label, rows) - (g$row_type == "total") * .25 + c(.24, 0, -.24)[match(g$group, names(group))]
  all <- unique(g[c("endpoint", "all_cases")]); all <- all[match(shown, all$endpoint), ]
  g$panel <- factor(g$endpoint, shown)
  g$group <- factor(g$group, names(group)); at <- length(rows) + 1 - seq_along(rows) - (rows %in% g$label[g$row_type == "total"]) * .25
  b <- ggplot2::ggplot(g, ggplot2::aes(estimate, y, colour = group)) +
    ggplot2::annotate("rect", xmin = -Inf, xmax = Inf, ymin = at[seq(1, length(at), 2)] - .5, ymax = at[seq(1, length(at), 2)] + .5, fill = ALT_BAND) +
    ggplot2::geom_vline(xintercept = 0, colour = ALT_MUTED, linewidth = ALT_THIN, linetype = "22") +
    ggplot2::geom_hline(yintercept = min(at) + .62, colour = ALT_MUTED, linewidth = ALT_THIN) +
    ggplot2::geom_segment(ggplot2::aes(x = lower, xend = upper, yend = y), linewidth = ALT_CI) + ggplot2::geom_point(size = ALT_POINT, shape = 16) +
    ggplot2::scale_colour_manual(values = group) +
    ggplot2::scale_x_continuous(labels = alt_minus) +
    ggplot2::scale_y_continuous(breaks = at, labels = rows, expand = ggplot2::expansion(add = c(.35, .1))) +
    ggplot2::labs(x = "Difference in mean contribution from event-free patients (log hazard)", y = NULL) + alt_theme() +
    strip(paste("All", gsub("-", "\u2212", all$all_cases, fixed = TRUE)))
  p <- alt_align(list(a, b)); key <- data.frame(label = names(group), colour = unname(group), shape = 21)
  page <- alt_page(167.6, list(alt_panel(p[[1]], 0, 0, W, 56, "a"),
    alt_panel(p[[2]], 0, 59, W, 102.6, "b"),
    alt_key_panel(key, 0, 162.1, W)))
  list(page = page, caption = paste0("Extended Data Fig. 9. Inputs that drive the transferred XGBoost score at Dana-Farber.\n\n",
    "TreeSHAP contributions (log hazard) of the platinum-trained XGBoost model at ADT day 180, in the Figure 5b-d risk sets. Flagged ",
    "patients have a score in the top 20% for the endpoint. (a) Mean absolute contribution of each input among flagged patients with the ",
    "event, for the 5 inputs with the largest value in any endpoint. (b) Difference in mean contribution from all event-free patients, ",
    "by laboratory test (all inputs of a test summed), for caught cases (flagged), missed cases (not flagged) and flagged patients ",
    "without an event. The tests are from the 8 with the largest difference in any group, always with alkaline phosphatase and PSA; ",
    "neutrophils and platelets, also among the 8, are not shown. Other inputs sums the inputs outside the 8, and the last row is the ",
    "difference in mean score, which includes every input. Headers give the difference for all cases. Bars are 95% ",
    "percentile intervals from 1,000 bootstrap draws. The score defines caught and missed cases, so their differences are descriptive. ",
    "Groups with fewer than 5 patients are not shown. ", ALT_NO_ADJUSTMENT, " ADT, androgen-deprivation therapy; AVPC, ",
    "aggressive-variant prostate cancer; NEPC, neuroendocrine prostate cancer; PSA, prostate-specific antigen; SHAP, Shapley additive ",
    "explanations."))
}
