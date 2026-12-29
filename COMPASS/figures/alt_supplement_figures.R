# Alternative supplementary figures S1-S10; same contract as alt_main_figures.R.

alt_two_landmarks <- function(days) alt_order(alt_landmark(days), unname(ALT_LANDMARKS))
ALT_AUC_COLUMNS <- list(list(column = "counts", head = "Events/N", width = 13), list(column = "ci", head = "AUC(t) (95% CI)", width = 22))

# ---- S1 ---------------------------------------------------------------------
alt_figure_S1 <- function(t) {
  s <- t$selection; H <- 56; W <- 89; row_h <- H / nrow(s); y <- H - (seq_len(nrow(s)) - .5) * row_h; bar <- 58
  s$label <- sub("No bladder, lung, head and neck, or testicular cancer after first ADT",
    "No other platinum-treated cancer after ADT", s$label, fixed = TRUE)
  s$label <- sub("\u22655 PSA tests", "At least 5 PSA tests", s$label, fixed = TRUE)
  text <- function(x, y, label, hjust = 0, colour = ALT_INK, role = "text") ggplot2::annotate("text", x = x, y = y, label = label,
    hjust = hjust, size = alt_size(role), family = FIGURE_FONT, colour = colour)
  a <- ggplot2::ggplot() + ggplot2::coord_cartesian(xlim = c(0, W), ylim = c(0, H), expand = FALSE, clip = "off") + ggplot2::theme_void() +
    ggplot2::annotate("rect", xmin = 0, xmax = bar * s$n / max(s$n), ymin = y - 2.6, ymax = y - .9, fill = ALT_NAVY) +
    text(0, y + 1.2, s$label) + text(W - 14, y + 1.2, alt_count(s$n), 1) +
    text(W - 1, y[-1] + 1.2, paste0("\u2212", alt_count(s$removed[-1])), 1, ALT_MUTED, "small") +
    text(W - 14, H + 1.6, "Patients", 1, ALT_MUTED, "small") + text(W - 1, H + 1.6, "Excluded", 1, ALT_MUTED, "small")
  km <- data.frame(stratum = "All", time = t$km$time, survival = t$km$surv, lower = t$km$lower, upper = t$km$upper)
  b <- alt_km(km, data.frame(stratum = "All", label = "All", colour = ALT_NAVY), ylab = "Platinum-free (%)", xlab = "Years from ADT start")
  histogram <- function(panel, title) {
    d <- t$histogram[t$histogram$panel == panel, ]; q <- t$summary[t$summary$panel == panel, ]; year <- 365.25
    ggplot2::ggplot(d) + ggplot2::geom_rect(ggplot2::aes(xmin = pmax(xmin, 0) / year, xmax = xmax / year, ymin = 0, ymax = count),
        fill = ALT_PALE, colour = "white", linewidth = .1) +
      ggplot2::geom_vline(xintercept = q$median / year, colour = ALT_NAVY, linewidth = .4) +
      ggplot2::annotation_custom(grid::textGrob(sprintf("n = %s\nMedian %s years\n(IQR %s\u2013%s)", alt_count(q$n), alt_fixed(q$median / year, 1),
        alt_fixed(q$q25 / year, 1), alt_fixed(q$q75 / year, 1)), .98, .97, hjust = 1, vjust = 1, gp = alt_gp("small"))) +
      ggplot2::scale_x_continuous(expand = ggplot2::expansion(mult = c(0, .02))) +
      ggplot2::scale_y_continuous(breaks = function(x) unique(round(pretty(x, 4))), labels = alt_count, expand = ggplot2::expansion(mult = c(0, .05))) + ggplot2::labs(x = title, y = "Patients") + alt_theme()
  }
  h <- alt_align(list(histogram("span", "Years of laboratory records"), histogram("to_adt", "Years from diagnosis to ADT"),
    histogram("to_platinum", "Years from ADT to platinum")), "heights")
  x <- c(0, 62, 124)
  page <- alt_page(118, c(list(alt_panel(a, 0, 0, W, 64, "a"),
    alt_panel(b, 97, 0, 86, 64, "b")),
    lapply(1:3, function(i) alt_panel(h[[i]], x[i], 70, 59, 48, letters[i + 2]))))
  list(page = page, caption = paste0("Supplementary Figure 1. Cohort assembly, follow-up and platinum treatment.\n\n(a) Cumulative ",
    "selection of the PROFILE prostate cancer cohort, with patients remaining and excluded at each step. Other platinum-treated ",
    "cancers are bladder, lung, head and neck, and testicular cancer after first ADT. (b) Kaplan-Meier curve of freedom from platinum ",
    "treatment from ADT start in ", alt_count(max(t$km$n.risk)), " patients at risk, censored at death or last contact and at 10 years, with a pointwise 95% ",
    "confidence interval. (c) Span of ",
    "each patient's laboratory record. (d) Time from prostate cancer diagnosis to ADT start, shown to the 99th percentile. (e) Time ",
    "from ADT start to platinum in patients given platinum. Vertical lines in c to e mark medians. ADT, androgen-deprivation therapy; ",
    "IQR, interquartile range; PARPi, poly(ADP-ribose) polymerase inhibitor; PSA, prostate-specific antigen."))
}

# ---- S3 (includes the agreement table from standard S2) ----------------------
alt_figure_S3 <- function(t) {
  if (is.null(t$agreement) || is.null(t$summary)) stop("S3 needs standard S2 as well. Rerun alt_final_figure_data_prep.R.")
  W <- 224; right <- 62
  d <- t$agreement; levels <- c("Local", "Metastatic")
  a <- alt_heatmap(d, "second", "first", "LLM", "ADT intent", levels, levels,
    paste0(alt_count(d$n), "\n", alt_fixed(100 * d$fraction, 1), "%"))
  r <- t$rate; cohorts <- unique(r$cohort); block <- function(x) factor(x, c("Platinum", "NEPC"))
  # Cohort size and events as slim bars on one scale; the counts are printed because events are small on it.
  bars <- do.call(rbind, lapply(split(r, r$endpoint), function(d) rbind(
    data.frame(endpoint = d$endpoint, cohort = d$cohort, n = d$n, what = "Eligible patients"),
    data.frame(endpoint = d$endpoint, cohort = d$cohort, n = d$events, what = "Patients with an event"))))
  bars$cohort <- factor(bars$cohort, rev(cohorts)); bars$endpoint <- block(bars$endpoint)
  labels <- r; labels$cohort <- factor(labels$cohort, rev(cohorts)); labels$endpoint <- block(labels$endpoint)
  labels$text <- paste0(alt_events(labels$events, labels$n), ifelse(labels$events < 25, "*", ""))
  colours <- c("Eligible patients" = ALT_PALE, "Patients with an event" = ALT_NAVY)
  b <- ggplot2::ggplot(bars, ggplot2::aes(n, cohort)) + ggplot2::geom_col(ggplot2::aes(fill = what), position = "identity", width = .38) +
    ggplot2::geom_text(data = labels, ggplot2::aes(label = text), hjust = 0, nudge_x = 40, size = alt_size("small"), family = FIGURE_FONT, colour = ALT_INK) +
    ggplot2::facet_wrap(~endpoint) + ggplot2::scale_fill_manual(values = colours) +
    ggplot2::scale_x_continuous(breaks = seq(0, 2000, 500), labels = alt_count, limits = c(0, 2950), expand = ggplot2::expansion(0)) +
    ggplot2::labs(x = "Patients", y = NULL) + alt_theme() +
    ggplot2::theme(axis.line.y = ggplot2::element_blank(), axis.ticks.y = ggplot2::element_blank(), axis.text.y = ggplot2::element_text(size = ALT_PT[["text"]], hjust = 0, margin = ggplot2::margin(r = 3, unit = "mm")),
      strip.background = ggplot2::element_blank(), strip.text = ggplot2::element_text(hjust = 0, size = ALT_PT[["text"]], colour = ALT_INK, family = FIGURE_FONT),
      panel.spacing.x = alt_mm(6))
  h <- t$hazard; statistic <- c("Mean", "Minimum", "Maximum", "Last"); keep <- h$q_value < .05
  c_panel <- alt_forest(data.frame(block = factor(h$analyte, c("Higher PSA", "Lower testosterone")), group = factor(h$cohort, cohorts),
      label = factor(h$statistic, statistic), est = h$estimate, lo = h$lower, hi = h$upper, colour = ifelse(keep, ALT_NAVY, ALT_NEUTRAL),
      ci = alt_ci(h$estimate, h$lower, h$upper), q = alt_p(h$q_value)), W, 104,
    alt_axis(range(.85, 1.8, h$lower, h$upper, finite = TRUE), c(.9, 1, 1.2, 1.5, 1.8),
      "Hazard ratio per SD", ref = 1, log = TRUE),
    list(list(column = "ci", head = "HR (95% CI)", width = 18), list(column = "q", head = "italic(q)", width = 13, parse = TRUE, parse_head = TRUE)),
    group_w = 55, label_w = 15, block_gap = 7, group_gap = .3)
  key <- data.frame(label = names(colours), colour = unname(colours), shape = 22)
  sig <- data.frame(label = c("q < 0.05", "Not significant"), colour = c(ALT_NAVY, ALT_NEUTRAL), shape = 21)
  page <- alt_page(169, list(alt_panel(a, 0, 0, 55, 51, "a"),
    alt_panel(b, right, 0, W - right, 51, "b"),
    alt_panel(alt_key_grob(key, W - right), right, 51, W - right, 4),
    alt_panel(c_panel, 0, 55, W, 104 + ALT_HEAD, "c"),
    alt_panel(alt_key_grob(sig, W), 0, 164, W, 4)), width = W)
  list(page = page, caption = paste0("Supplementary Figure 3. Metastatic status, cohort size and laboratory associations at Dana-Farber.\n\n",
    "(a) ADT treatment intent and the large language model (LLM) agreed on metastatic status for ",
    alt_fixed(100 * t$summary$agreement, 1), "% of ", alt_count(t$summary$n_paired), " patients using the whole record. ",
    "Cells give counts and row percentages. (b) Eligible patients and events by ADT day 180 cohort definition for platinum ",
    "treatment and neuroendocrine prostate cancer (NEPC). Cohorts overlap. Labels give events/patients", if (any(r$events < 25)) " and an asterisk marks fewer than 25 events", ". (c) Cox hazard ratios for platinum treatment per standard deviation of PSA (higher) and testosterone (lower, so ratios above 1 mean ",
    "greater hazard with lower testosterone) up to the landmark, with 95% confidence intervals; grey marks Benjamini-Hochberg q \u2265 ",
    "0.05. ADT, androgen-deprivation therapy; HR, hazard ratio; PSA, prostate-specific antigen; SD, standard deviation."))
}

# ---- S4 ---------------------------------------------------------------------
# One checklist per landmark: the rule, then the items with empty boxes to tick.
alt_checklist_card <- function(d, W, H) {
  d <- d[order(d$position), ]; at <- H - 10.6 - (seq_len(nrow(d)) - 1) * 5
  put <- function(x, y, label, role = "text", face = "plain", colour = ALT_INK) ggplot2::annotate("text", x = x, y = y, label = label,
    hjust = 0, size = alt_size(role), family = FIGURE_FONT, fontface = face, colour = colour)
  ggplot2::ggplot() + ggplot2::coord_cartesian(xlim = c(0, W), ylim = c(0, H), expand = FALSE, clip = "off") + ggplot2::theme_void() +
    ggplot2::annotate("rect", xmin = .2, xmax = W - .2, ymin = .2, ymax = H - .2, fill = NA, colour = ALT_RULE, linewidth = .25) +
    put(3, H - 3.6, paste0(d$landmark[1], ", ", d$horizon[1], " horizon")) +
    ggplot2::annotate("text", x = W - 3, y = H - 3.6, label = paste0("Flag if at least ", d$needed[1], " of ", d$of[1]), hjust = 1,
      size = alt_size("text"), family = FIGURE_FONT, colour = ALT_INK) +
    ggplot2::annotate("segment", x = 3, xend = W - 3, y = H - 6.6, yend = H - 6.6, colour = ALT_RULE, linewidth = .25) +
    ggplot2::annotate("rect", xmin = 3, xmax = 5.4, ymin = at - 1.2, ymax = at + 1.2, fill = "white", colour = ALT_NAVY, linewidth = .3) +
    put(8, at, d$item)
}
alt_figure_S4 <- function(t) {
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
  items <- t$items[t$items$checklist == "Checklist", ]; W <- 89; days <- unname(ALT_LANDMARKS)
  height <- function(h) 9.5 + 5 * max(table(items$landmark[items$horizon == h]))
  card <- function(day, horizon) alt_checklist_card(items[items$landmark == day & items$horizon == horizon, ], W, height(horizon))
  y1 <- 49; y2 <- y1 + ALT_HEAD + height("1-year") + 4
  page <- alt_page(y2 + ALT_HEAD + height("5-year") + .5, list(
    alt_panel(bars[[1]], 0, 0, W, 42, "a"),
    alt_panel(bars[[2]], 94, ALT_HEAD, W, 42 - ALT_HEAD),
    alt_panel(alt_key_grob(key, ALT_WIDTH), 0, 43, ALT_WIDTH, 4),
    alt_panel(card("ADT day 0", "1-year"), 0, y1, W, ALT_HEAD + height("1-year"), "b"),
    alt_panel(card("ADT day 180", "1-year"), 94, y1 + ALT_HEAD, W, height("1-year")),
    alt_panel(card("ADT day 0", "5-year"), 0, y2, W, ALT_HEAD + height("5-year"), "c"),
    alt_panel(card("ADT day 180", "5-year"), 94, y2 + ALT_HEAD, W, height("5-year"))))
  list(page = page, caption = paste0("Supplementary Figure 4. Federated checklists for platinum treatment.\n\n(a) Area under the ",
    "receiver-operating-characteristic curve (AUC) in held-out test patients for checklists of laboratory items and for a one-item ",
    "age checklist (grey) at ADT days 0 and 180, with 95% confidence intervals. Bars start at 0.5. Counts give events/patients. (b,c) The laboratory ",
    "checklists for platinum within 1 year (b) and 5 years (c): a patient is flagged when at least the stated number of items is ",
    "ticked. ADT, androgen-deprivation therapy; ALP, alkaline phosphatase; PSA, prostate-specific antigen."))
}

# ---- S5, S6 -----------------------------------------------------------------
alt_figure_S5 <- function(t) list(page = alt_model_figure(t), caption = paste0(
  "Supplementary Figure 5. Federated elastic-net Cox and XGBoost models with adjustment terms at inference.\n\nThe primary models ",
  "(Figures 4 to 6) drop the adjustment terms, the number of tests of each laboratory value and the missing-value indicators, at ",
  "inference. This figure keeps them in the same four-site models. Dynamic DeepHit was not refit and repeats Figure 4. (a) Mean ",
  "AUC(t) in held-out test patients at ADT days 0 and 180, with age-only baselines (grey); bars start at 0.5 and lines are 95% ",
  "confidence intervals. (b) The ", ALT_TOP, " largest elastic-net Cox coefficients at each landmark, as hazard ratios on a logarithmic ",
  "axis. (c) The ", ALT_TOP, " largest XGBoost split gains. ", ALT_FEATURE_NOTE, " Inputs marked missing are missing-value ",
  "indicators, and no. of tests is the number of tests.\n\n",
  ALT_MODEL_NOTE))
alt_figure_S6 <- function(t) {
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
  key <- data.frame(label = names(models), colour = unname(models), shape = 15)
  page <- alt_page(80, list(alt_panel(bars[[1]], 0, 0, ALT_WIDTH, 37), alt_panel(bars[[2]], 0, 38, ALT_WIDTH, 37),
    alt_panel(alt_key_grob(key, ALT_WIDTH), 0, 76, ALT_WIDTH, 4)))
  list(page = page, caption = paste0(
    "Supplementary Figure 6. Transfer of the three platinum-trained federated models to Dana-Farber.\n\nMean AUC(t) with 95% ",
    "confidence intervals at ADT days 0 and 180, with events/patients under each endpoint. The models were trained on platinum ",
    "treatment at Fred Hutch, Johns Hopkins and Memorial Sloan Kettering and applied unchanged. Bars start at 0.5, and intervals ",
    "that reach below 0.5 are cut there. XGBoost bars repeat the means of Figure 5a. ", ALT_NO_ADJUSTMENT,
    " Dynamic DeepHit was not refit without these terms and is used as delivered. ADT, androgen-deprivation therapy; AUC(t), ",
    "time-dependent area under the receiver-operating-characteristic curve; AVPC, aggressive-variant prostate cancer; NEPC, ",
    "neuroendocrine prostate cancer."))
}
alt_figure_S7 <- function(t) {
  a <- t$auc; cohorts <- c("All patients", "Metastatic, any time", "Metastatic by landmark")
  colours <- stats::setNames(c(ALT_NEUTRAL, ALT_BLUE[["high"]], ALT_ORANGE), cohorts)
  key <- data.frame(label = cohorts, colour = unname(colours), shape = 21)
  models <- c("Elastic-net Cox", "XGBoost", "Dynamic DeepHit"); H <- 50; shown <- models[models %in% a$model]
  panels <- lapply(seq_along(shown), function(i) { d <- a[a$model == shown[i], ]
    alt_panel(alt_forest(data.frame(block = alt_two_landmarks(d$landmark_days), group = alt_order(d$endpoint, ALT_ENDPOINT_ORDER),
        label = factor(d$cohort, cohorts), est = d$estimate, lo = d$lower, hi = d$upper, colour = alt_recode(d$cohort, colours, "metastatic cohort"),
        counts = alt_events(d$events, d$n), ci = alt_ci(d$estimate, d$lower, d$upper)),
      ALT_WIDTH, H, modifyList(ALT_AUC_AXIS, list(title = paste(shown[i], "mean AUC(t)"))),
      ALT_AUC_COLUMNS, group_w = 23, label_w = 0, block_gap = 6),
      0, (i - 1) * (H + ALT_HEAD + 3), ALT_WIDTH, H + ALT_HEAD, letters[i]) })
  height <- length(shown) * (H + ALT_HEAD + 3) - 3
  panels <- c(panels, list(alt_panel(alt_key_grob(key, ALT_WIDTH), 0, height + 1, ALT_WIDTH, 4)))
  height <- height + 5
  if (isTRUE(t$manifest$synthetic)) panels <- c(panels, list(alt_synthetic_mark(height)))
  list(page = alt_page(height, panels), caption = paste0(
    "Supplementary Figure 7. Transfer of the platinum-trained federated models to Dana-Farber in metastatic disease.\n\nMean AUC(t) ",
    "with 95% confidence intervals of the elastic-net Cox (a), XGBoost (b) and dynamic DeepHit (c) models at ADT days 0 and 180, in ",
    "all scored patients (grey) and two metastatic cohorts. Metastatic, any time: metastatic by the large language model (LLM) or by ",
    "ADT treatment intent, using the whole record. Metastatic by landmark: a dated metastasis from the LLM, or the first ",
    "treatment given only for metastatic disease in the ADT-intent classification (taxane, mitoxantrone, radium-223, sipuleucel-T or ",
    "estramustine), on or before the landmark. The any-time cohort uses information from after the landmark and is a retrospective ",
    "stratum; only the by-landmark cohort could be identified at prediction. Cohorts are subsets of the Figure 5a risk sets and no ",
    "model is refit. Intervals are from ", alt_count(t$manifest$n_bootstrap), " patient bootstrap draws stratified by event status; cells with fewer than ",
    t$manifest$min_events, " events are not estimated (n/e). The dashed line marks 0.5; an arrow marks an interval that leaves the axis. ", ALT_NO_ADJUSTMENT,
    " ADT, androgen-deprivation therapy; AUC(t), time-dependent area under the receiver-operating-characteristic curve; AVPC, ",
    "aggressive-variant prostate cancer; NEPC, neuroendocrine prostate cancer."))
}

# ---- S8 ---------------------------------------------------------------------
alt_figure_S8 <- function(t) {
  one <- function(d, measure) data.frame(block = measure, group = factor(d$outcome, unique(t$hazard$outcome)),
    label = factor(paste("Day", d$landmark_days), c("Day 0", "Day 180")), est = d$estimate, lo = d$lower, hi = d$upper,
    filled = d$landmark_days == 180, counts = alt_events(d$events, d$n), ci = alt_ci(d$estimate, d$lower, d$upper),
    p = if (is.null(d$p_value)) "''" else alt_p(d$p_value))
  d <- rbind(one(t$hazard, "Hazard ratio"), one(t$auc, "Discrimination")); d$block <- factor(d$block, c("Hazard ratio", "Discrimination"))
  p <- alt_forest(d, ALT_WIDTH, 39,
    list("Hazard ratio" = alt_axis(c(.9, 8), c(1, 2, 4, 8), paste("Hazard ratio per SD of", ALT_SCORE), ref = 1, log = TRUE),
      Discrimination = alt_axis(c(.25, 1), c(.4, .6, .8, 1), "Mean AUC(t)", ref = .5, labels = c("0.4", "0.6", "0.8", "1.0"))),
    list("Hazard ratio" = list(list(column = "ci", head = "HR (95% CI)", width = 19), list(column = "p", head = "italic(P)", width = 14, parse = TRUE, parse_head = TRUE)),
      Discrimination = list(list(column = "counts", head = "Events/N", width = 13), list(column = "ci", head = "AUC(t) (95% CI)", width = 22))),
    group_w = 39, label_w = 12, block_gap = 6, block_titles = FALSE)
  tag <- grid::nullGrob()
  left <- 51 + (ALT_WIDTH - 1 - 51 - 6) / 2 + 6
  page <- alt_page(43.5, list(alt_panel(p, 0, ALT_HEAD, ALT_WIDTH, 39), alt_panel(tag, 51, 0, 60, 5, "a"),
    alt_panel(tag, left, 0, 60, 5, "b")))
  list(page = page, caption = paste0("Supplementary Figure 8. Specificity of the transferred XGBoost score across NEPC tiers.\n\n",
    "Three contrasts against patients without any recorded NEPC: tiers 1\u20133; tiers 2\u20133 without patients who ever had tier 1; and tier 3 ",
    "without patients who ever had tier 1 or 2. (a) Cox hazard ratio per standard deviation of the score with 95% Wald intervals and ",
    "nominal two-sided Wald P values. (b) Mean AUC(t) with patient-bootstrap 95% confidence intervals; the dashed line marks 0.5. ", ALT_LANDMARK_NOTE, " Events/N applies to both panels.\n\nExclusions use the whole record, so these are ",
    "retrospective contrasts and not deployable risk groups. They share controls and overlap in cases. Patients with missing labels or ",
    "NEPC without a tier are excluded, as are patients with a prior or undated target event. Follow-up is censored at death or last ",
    "contact and 3,650 days after the landmark. The integration window of mean AUC(t) can differ between contrasts. ", ALT_NO_ADJUSTMENT,
    " ADT, androgen-deprivation therapy; AUC(t), time-dependent area under the receiver-operating-characteristic curve; HR, hazard ",
    "ratio; NEPC, neuroendocrine prostate cancer; SD, standard deviation."))
}

# ---- S9 ---------------------------------------------------------------------
alt_figure_S9 <- function(t) {
  shown <- c("Platinum", "NEPC tiers 1\u20133", "AVPC"); tsg <- alt_inline(ALT_TSG)
  # Keep counts even when an estimate is unavailable. Expand the axis for sparse endpoints.
  axis <- ALT_AUC_AXIS
  if (any(t$auc$estimate < .4, na.rm = TRUE)) axis <- alt_axis(c(0, 1), c(0, .5, 1), "Mean AUC(t)", ref = .5)
  one <- function(baseline, short, clock) { d <- t$auc[t$auc$baseline == baseline, ]
    model <- c(paste("Age +", baseline), ALT_SCORE, paste("Age +", short, "+", ALT_SCORE))
    H <- 15 + 3.47 * (3 * length(shown) + .55 * (length(shown) - 1))
    list(H = H, plot = alt_forest(data.frame(block = factor(paste(clock, "day", d$landmark_days), paste(clock, "day", c(0, 180))), group = factor(d$endpoint, shown),
        label = factor(d$model, model), est = d$estimate, lo = d$lower, hi = d$upper,
        colour = c(ALT_NEUTRAL, ALT_STEEL, ALT_NAVY)[match(d$model, model)], counts = alt_events(d$events, d$n),
        ci = alt_ci(d$estimate, d$lower, d$upper)),
      ALT_WIDTH, H, axis, ALT_AUC_COLUMNS, group_w = 21, label_w = 38, block_gap = 5)) }
  g <- t$gain
  ticks <- pretty(range(-.2, .4, g$estimate, finite = TRUE), n = 3)
  gain <- alt_forest(data.frame(block = factor(paste("Added to age +", g$baseline), paste("Added to age +", c(ALT_GLEASON, tsg))),
      group = factor(g$endpoint, shown), label = factor(paste("Day", g$landmark_days), c("Day 0", "Day 180")), est = g$estimate, lo = g$lower,
      hi = g$upper, filled = g$landmark_days == 180, counts = alt_events(g$events, g$n), ci = alt_ci(g$estimate, g$lower, g$upper, signed = TRUE, sep = " to ")),
    ALT_WIDTH, 40, alt_axis(range(ticks), ticks, "Change in mean AUC(t)", ref = 0, labels = alt_minus(ticks)),
    list(list(column = "counts", head = "Events/N", width = 13), list(column = "ci", head = "Change (95% CI)", width = 25)),
    group_w = 21, label_w = 38, block_gap = 5)
  a <- one(ALT_GLEASON, "Gleason", "ADT"); b <- one(tsg, "TSGs", "Sequencing")
  y2 <- a$H + ALT_HEAD + 3.5; y3 <- y2 + b$H + ALT_HEAD + 3.5
  page <- alt_page(y3 + 44.5, list(alt_panel(a$plot, 0, 0, ALT_WIDTH, a$H + ALT_HEAD, "a"),
    alt_panel(b$plot, 0, y2, ALT_WIDTH, b$H + ALT_HEAD, "b"),
    alt_panel(gain, 0, y3, ALT_WIDTH, 44.5, "c")))
  list(page = page, caption = paste0("Supplementary Figure 9. Discrimination gained from the ", ALT_SCORE, " at Dana-Farber.\n\nMean AUC(t) of a ",
    "clinical baseline (grey), the ", ALT_SCORE, " alone (blue) and both (dark), in the same patients within each endpoint and landmark. (a) ",
    "Age and Gleason score, at ADT days 0 and 180, in patients with a prior Gleason score. (b) Age and the number of altered TP53, RB1 ",
    "and PTEN genes (altered tumor suppressor genes, TSGs), at days 0 and 180 after the sequencing report closest to ADT start. (c) Paired change in mean AUC(t) ",
    "when the ", ALT_SCORE, " is added to each baseline; above 0 favors the combined model. ", "Open circles indicate day 0 and filled circles day 180. In c, days count from ADT ",
    "start for the Gleason baseline and from the sequencing report for the TSG baseline. The XGBoost score was trained on platinum at ",
    "the other three institutions and applied unchanged; baseline and combined Cox models were fitted for each endpoint at Dana-Farber ",
    "with 5-fold cross-validation. Bars are 95% intervals from 1,000 patient bootstrap draws stratified by event status and shared ",
    "across models. An arrow marks an interval that leaves the axis. Unavailable estimates are marked n/e. ",
    "Estimates based on few events may be imprecise. ", ALT_NO_ADJUSTMENT, " ADT, androgen-deprivation ",
    "therapy; AUC(t), time-dependent area under the receiver-operating-characteristic curve; AVPC, aggressive-variant prostate cancer; ",
    "NEPC, neuroendocrine prostate cancer."))
}

# ---- S10 --------------------------------------------------------------------
alt_figure_S10 <- function(t) {
  shown <- c("Platinum", "NEPC tiers 1\u20133", "AVPC")
  strip <- ggplot2::theme(strip.background = ggplot2::element_blank(), strip.text = ggplot2::element_text(hjust = 0, size = ALT_PT[["text"]],
    colour = ALT_INK, family = FIGURE_FONT, lineheight = 1), panel.spacing.x = alt_mm(5), axis.line.y = ggplot2::element_blank(),
    axis.ticks.y = ggplot2::element_blank(), axis.text.y = ggplot2::element_text(size = ALT_PT[["small"]]))
  s <- t$shap; s$row <- factor(s$label, rev(unique(s$label[order(s$rank)])))
  head <- unique(s[c("endpoint", "flagged", "cases")]); head <- head[match(shown, head$endpoint), ]
  s$panel <- factor(s$endpoint, shown, paste0(shown, "\n", head$flagged, " flagged of ", head$cases, " cases"))
  a <- ggplot2::ggplot(s, ggplot2::aes(estimate, row)) + ggplot2::geom_segment(ggplot2::aes(x = 0, xend = estimate, yend = row), colour = ALT_NAVY, linewidth = .5) +
    ggplot2::geom_point(colour = ALT_NAVY, size = 1.4) + ggplot2::facet_wrap(~panel, nrow = 1) +
    ggplot2::scale_x_continuous(expand = ggplot2::expansion(mult = c(0, .05))) +
    ggplot2::labs(x = "Mean |SHAP| (log hazard)", y = NULL) + alt_theme() + strip + ggplot2::theme(axis.line.y = ggplot2::element_line(colour = ALT_RULE, linewidth = .25))
  g <- t$gap; group <- c("Caught cases" = ALT_BLUE[["high"]], "Missed cases" = ALT_ORANGE, "Flagged without event" = ALT_NEUTRAL)
  rows <- c(unique(g$label[g$row_type == "lab"]), unique(g$label[g$row_type == "remainder"]), unique(g$label[g$row_type == "total"]))
  g$y <- length(rows) + 1 - match(g$label, rows) - (g$row_type == "total") * .25 + c(.24, 0, -.24)[match(g$group, names(group))]
  all <- unique(g[c("endpoint", "all_cases")]); all <- all[match(shown, all$endpoint), ]
  g$panel <- factor(g$endpoint, shown, paste0(shown, "\nAll cases ", gsub("-", "\u2212", all$all_cases, fixed = TRUE)))
  g$group <- factor(g$group, names(group)); at <- length(rows) + 1 - seq_along(rows) - (rows %in% g$label[g$row_type == "total"]) * .25
  b <- ggplot2::ggplot(g, ggplot2::aes(estimate, y, colour = group)) +
    ggplot2::annotate("rect", xmin = -Inf, xmax = Inf, ymin = at[seq(1, length(at), 2)] - .5, ymax = at[seq(1, length(at), 2)] + .5, fill = ALT_BAND) +
    ggplot2::geom_vline(xintercept = 0, colour = ALT_MUTED, linewidth = .2, linetype = "22") +
    ggplot2::geom_hline(yintercept = min(at) + .62, colour = ALT_MUTED, linewidth = .2) +
    ggplot2::geom_segment(ggplot2::aes(x = lower, xend = upper, yend = y), linewidth = .4) + ggplot2::geom_point(size = 1.2) +
    ggplot2::facet_wrap(~panel, nrow = 1) + ggplot2::scale_colour_manual(values = group) +
    ggplot2::scale_x_continuous(labels = alt_minus) +
    ggplot2::scale_y_continuous(breaks = at, labels = rows, expand = ggplot2::expansion(add = .1)) +
    ggplot2::labs(x = "Difference in mean contribution from event-free patients (log hazard)", y = NULL) + alt_theme() + strip
  p <- alt_align(list(a, b)); key <- data.frame(label = names(group), colour = unname(group), shape = 21)
  page <- alt_page(163, list(alt_panel(p[[1]], 0, 0, ALT_WIDTH, 68, "a"),
    alt_panel(p[[2]], 0, 71, ALT_WIDTH, 87, "b"),
    alt_panel(alt_key_grob(key, ALT_WIDTH), 0, 158.5, ALT_WIDTH, 4)))
  list(page = page, caption = paste0("Supplementary Figure 10. Inputs that drive the transferred XGBoost score at Dana-Farber.\n\n",
    "TreeSHAP contributions (log hazard) of the platinum-trained XGBoost model at ADT day 180, in the Figure 5b-d risk sets. Flagged ",
    "patients have a score in the top 20% for the endpoint. (a) Mean absolute contribution of each input among flagged patients with the ",
    "event, for the 12 inputs with the largest value in any endpoint. (b) Difference in mean contribution from all event-free patients, ",
    "by laboratory test (all inputs of a test summed), for caught cases (flagged), missed cases (not flagged) and flagged patients ",
    "without an event. The 8 tests with the largest difference in any group are shown, always with alkaline phosphatase and PSA; the ",
    "other inputs are summed, and the last row is the difference in mean score. Headers give the difference for all cases. Bars are 95% ",
    "percentile intervals from 1,000 bootstrap draws. The score defines caught and missed cases, so their differences are descriptive. ",
    "Groups with fewer than 5 patients are not shown. ", ALT_NO_ADJUSTMENT, " ADT, androgen-deprivation therapy; AVPC, ",
    "aggressive-variant prostate cancer; NEPC, neuroendocrine prostate cancer; PSA, prostate-specific antigen; SHAP, Shapley additive ",
    "explanations."))
}
