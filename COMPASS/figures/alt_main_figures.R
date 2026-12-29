# Alternative main figures 2-6. Each function takes the prepared tables of one figure (alt_figure_data.R) and
# returns list(page =, caption =). Panel letters follow the standard figures.

ALT_NO_ADJUSTMENT <- paste("The elastic-net Cox and XGBoost models use no adjustment terms at inference: laboratory",
  "observation counts and missing-value indicators were fitted during federated training and dropped before export, so",
  "predictions use laboratory features and age alone (Supplementary Figure 5 keeps these terms).")
ALT_LANDMARK_NOTE <- "Open points, ADT day 0; filled points, ADT day 180."
alt_day_filled <- function(landmark) landmark %in% c("ADT day 180", "180")
alt_order <- function(x, levels) factor(x, intersect(levels, unique(x)))
ALT_FIFTHS <- c("Bottom 20%", "Top 20%")
# Two labelled curves with events/patients in the key; `colours` gives the lower, then the higher group.
alt_quintile_groups <- function(n, events, colours) data.frame(stratum = ALT_FIFTHS, colour = colours,
  label = paste0(ALT_FIFTHS, " (", alt_events(events, n), ")"))
ALT_COUNT_NOTE <- "Counts are written as patients with the event/patients throughout the figures."

# ---- Figure 2 ---------------------------------------------------------------
alt_heatmap <- function(d, x, y, xlab, ylab, x_levels, y_levels, label, small = NULL) {
  d$x <- factor(d[[x]], x_levels); d$y <- factor(d[[y]], rev(y_levels)); d$text <- label
  ink <- ifelse(d$fraction > .55, "white", ALT_INK)
  ggplot2::ggplot(d, ggplot2::aes(x, y)) + ggplot2::geom_tile(ggplot2::aes(fill = fraction), colour = ALT_RULE, linewidth = .25) +
    ggplot2::geom_text(ggplot2::aes(label = text), colour = ink, size = alt_size("text"), family = FIGURE_FONT, lineheight = 1) +
    ggplot2::scale_fill_gradientn(colours = ALT_SEQUENTIAL, limits = c(0, 1)) +
    ggplot2::scale_x_discrete(expand = c(0, 0)) + ggplot2::scale_y_discrete(expand = c(0, 0)) +
    ggplot2::labs(x = xlab, y = ylab) + alt_theme() +
    ggplot2::theme(axis.line = ggplot2::element_blank(), axis.ticks = ggplot2::element_blank())
}
alt_figure2 <- function(t) {
  classes <- c("PRAD", "AVPC", "NEPC T1", "NEPC T2", "NEPC T3"); names <- c("PRAD", "AVPC", "NEPC\ntier 1", "NEPC\ntier 2", "NEPC\ntier 3")
  m <- t$confusion; m$fraction <- m$row_fraction
  m$truth <- names[match(m$truth, classes)]; m$pred <- names[match(m$pred, classes)]
  a <- alt_heatmap(m, "pred", "truth", "LLM label", "Chart review", names, names, as.character(m$n))
  # Agreement as a small shaded table: twelve values near 1, each with its interval and counts.
  s <- t$metrics
  b <- alt_metric_tiles(data.frame(row = factor(s$class, names(ALT_SUBTYPE)),
    column = factor(s$metric, c("Accuracy", "Precision", "Recall", "Specificity")), est = s$estimate, lo = s$lower, hi = s$upper,
    counts = alt_events(s$events, s$n)))
  k <- t$composition; k$subtype <- factor(k$subtype, rev(names(ALT_SUBTYPE)))
  totals <- tapply(k$n, k$platinum, sum)
  rows <- c(positive = paste0("Platinum\n(n = ", alt_count(totals[["positive"]]), ")"),
    negative = paste0("No platinum\n(n = ", alt_count(totals[["negative"]]), ")"))
  k$row <- factor(rows[k$platinum], rev(rows)); k <- k[order(k$row, rev(k$subtype)), ]
  k$end <- stats::ave(k$fraction, k$row, FUN = cumsum); k$mid <- k$end - k$fraction / 2
  # Shares too narrow for their label are written above the bar.
  k$inside <- k$fraction > .1; k$text <- paste0(alt_fixed(100 * k$fraction, 1), "%")
  c_panel <- ggplot2::ggplot(k, ggplot2::aes(fraction, row)) +
    ggplot2::geom_col(ggplot2::aes(fill = subtype), width = .42, colour = "white", linewidth = .3) +
    ggplot2::geom_text(data = k[k$inside, ], ggplot2::aes(x = mid, label = text), 
      colour = ifelse(k$subtype[k$inside] == "PRAD", ALT_INK, "white"), size = alt_size("small"), family = FIGURE_FONT) +
    ggplot2::geom_text(data = k[!k$inside, ], ggplot2::aes(x = ifelse(subtype == "NEPC", .968, .955), label = text,
      hjust = ifelse(subtype == "NEPC", 0, 1)), nudge_y = .32, size = alt_size("small"), family = FIGURE_FONT, colour = ALT_INK) +
    ggplot2::scale_fill_manual(values = ALT_SUBTYPE) +
    ggplot2::scale_x_continuous(breaks = seq(0, 1, .25), labels = function(x) paste0(100 * x, "%"), expand = ggplot2::expansion(mult = c(0, .02))) +
    ggplot2::coord_cartesian(clip = "off") + ggplot2::labs(x = "Patients", y = NULL) + alt_theme() +
    ggplot2::theme(axis.line.y = ggplot2::element_blank(), axis.ticks.y = ggplot2::element_blank(),
      axis.text.y = ggplot2::element_text(size = ALT_PT[["text"]]))
  p <- t$platinum; p <- p[match(c("AVPC or NEPC", "PRAD"), p$group), ]
  f <- data.frame(label = factor(p$group, p$group), est = 100 * p$estimate, lo = 100 * p$lower, hi = 100 * p$upper,
    counts = alt_events(p$events, p$n),
    ci = paste0(alt_fixed(100 * p$estimate, 1), "% (", alt_fixed(100 * p$lower, 1), "\u2013", alt_fixed(100 * p$upper, 1), ")"))
  d <- alt_forest(f, 88, 25, alt_axis(c(0, 50), seq(0, 50, 10), "Patients given platinum (%)"),
    list(list(column = "counts", head = "Platinum/N", width = 15), list(column = "ci", head = "% (95% CI)", width = 23)),
    label_w = 19, block_titles = FALSE)
  odds <- grid::textGrob(parse(text = paste0("'Odds ratio ", alt_fixed(t$enrichment$OR, 1), ", '*", alt_p(t$enrichment$p_value, TRUE))),
    alt_mm(19), .5, hjust = 0, gp = alt_gp("text"))
  key <- data.frame(label = names(ALT_SUBTYPE), colour = unname(ALT_SUBTYPE), shape = 22)
  page <- alt_page(107, list(
    alt_panel(a, 0, 0, 78, 63, "a", "LLM labels against chart review"),
    alt_panel(b, 86, 0, 97, 58, "b", "Agreement by subtype"),
    alt_panel(c_panel, 0, 68, 84, 34, "c", "Subtype by platinum treatment"),
    alt_panel(alt_key_grob(key, 84), 0, 102, 84, 4),
    alt_panel(d, 95, 68, 88, 29.5, "d", "Platinum treatment by subtype"),
    alt_panel(odds, 95, 98.5, 88, 5)))
  list(page = page, caption = paste0("Figure 2. Large language model (LLM) classification of prostate cancer subtypes in the ",
    "DFCI analysis cohort.\n\n(a) LLM labels against manual chart review among ", sum(m$n), " reviewed patients; cells give ",
    "patients and shading the share of each chart-review row. (b) One-vs-rest accuracy, precision, recall and specificity: each ",
    "cell gives the value, its 95% Wilson interval and the patients counted (n/N); shading runs from 0.75 to 1. ",
    "(c) LLM subtype among patients with (n = ", alt_count(totals[["positive"]]), ") and without (n = ", alt_count(totals[["negative"]]),
    ") any dated platinum treatment. (d) Share of patients given platinum among those with AVPC or NEPC and those with PRAD; ",
    "bars are 95% Wilson intervals. The odds ratio and two-sided P value are from Fisher's exact test. ", ALT_COUNT_NOTE, "\n\n",
    "AVPC, aggressive-variant prostate cancer; NEPC, neuroendocrine prostate cancer; PRAD, prostate adenocarcinoma. NEPC tiers ",
    "1 to 3 run from the most to the least specific pathology evidence."))
}

# ---- Figure 3 ---------------------------------------------------------------
alt_volcano <- function(d, landmark, ylab = TRUE) {
  d <- d[d$landmark == landmark, ]; d <- d[order(d$q_value), ]
  # Labelled: the eight smallest q values, and PSA, testosterone and alkaline phosphatase wherever they fall.
  d$text <- ifelse(seq_len(nrow(d)) <= 8 | d$lab %in% c("PSA", "Testosterone") | grepl("alkaline phosphatase", d$label), d$label, "")
  # Labels of points in the dense corner start above it.
  corner <- nzchar(d$text) & d$y < 9 & d$hazard_ratio < 1.25; psa <- corner & d$lab == "PSA"
  lift <- ifelse(psa, 3, ifelse(corner, 5.5, 0)); shift <- ifelse(psa, .045, 0)
  d$category <- factor(d$category, names(ALT_LAB)); q_line <- -log10(.05)
  ggplot2::ggplot(d, ggplot2::aes(hazard_ratio, y)) +
    ggplot2::geom_hline(yintercept = q_line, colour = ALT_MUTED, linewidth = .2, linetype = "22") +
    ggplot2::annotate("text", x = 1.78, y = q_line + .9, label = "italic(q)*' = 0.05'", parse = TRUE, hjust = 1,
      size = alt_size("small"), family = FIGURE_FONT, colour = ALT_MUTED) +
    ggrepel::geom_text_repel(ggplot2::aes(label = text), size = alt_size("small"), family = FIGURE_FONT, colour = ALT_INK,
      segment.size = .15, segment.colour = ALT_MUTED, min.segment.length = .1, box.padding = .22, point.padding = .12,
      max.overlaps = Inf, seed = 1, force = 2, nudge_x = shift, nudge_y = lift, max.time = 3, max.iter = 50000) +
    ggplot2::geom_point(ggplot2::aes(fill = category, shape = category), colour = "white", size = 1.7, stroke = .2) +
    ggplot2::scale_fill_manual(values = ALT_LAB) + ggplot2::scale_shape_manual(values = ALT_LAB_SHAPE) +
    ggplot2::scale_x_log10(limits = c(1, 1.8), breaks = c(1, 1.2, 1.4, 1.6, 1.8), expand = ggplot2::expansion(mult = c(.01, .03))) +
    ggplot2::scale_y_continuous(limits = c(0, 33), breaks = c(0, 10, 20, 30), labels = c("0", "10", "20", "\u226530"),
      expand = ggplot2::expansion(mult = c(0, 0))) +
    ggplot2::coord_cartesian(clip = "off") +
    ggplot2::labs(x = "Hazard ratio per SD, in the risk direction", y = if (ylab) expression(-log[10]*" "*italic(q)) else NULL) + alt_theme()
}
alt_trajectory <- function(d, ylab) {
  d$status <- ifelse(d$stratum == 1, "Platinum", "No platinum"); d$months <- d$t_mid / 30.4375
  colours <- c("No platinum" = ALT_NEUTRAL, Platinum = ALT_BLUE[["high"]])
  ggplot2::ggplot(d, ggplot2::aes(months, mean, colour = status, fill = status)) +
    ggplot2::geom_vline(xintercept = 0, colour = ALT_MUTED, linewidth = .2, linetype = "22") +
    ggplot2::geom_ribbon(ggplot2::aes(ymin = ci_lo, ymax = ci_hi), alpha = .16, colour = NA) +
    ggplot2::geom_line(linewidth = .5) + ggplot2::geom_point(size = .9, shape = 16) +
    ggplot2::scale_colour_manual(values = colours) + ggplot2::scale_fill_manual(values = colours) +
    ggplot2::scale_x_continuous(breaks = seq(-24, 60, 12), labels = alt_minus) +
    ggplot2::labs(x = "Months from ADT start", y = ylab) + alt_theme()
}
alt_figure3 <- function(t) {
  trajectory <- function(lab, unit) alt_trajectory(t$trajectory[t$trajectory$lab == lab, ],
    parse(text = sprintf("'Mean '*log[10]*'(1 + %s)'", unit)))
  # PSA and testosterone are androgen-axis values, so their groups take that colour: lighter bottom, darker top 20%.
  km <- function(lab) { s <- t$km_stats[t$km_stats$lab == lab, ]
    alt_km(t$km[t$km$lab == lab, ], alt_quintile_groups(c(s$n_bottom, s$n_top), c(s$events_bottom, s$events_top), unname(ALT_INDIGO)),
      ylab = "Platinum-free (%)", p_value = s$logrank_p) }
  left <- alt_align(list(alt_volcano(t$volcano, "ADT day 0"), trajectory("PSA", "PSA"), trajectory("Testosterone", "testosterone")))
  right <- alt_align(list(alt_volcano(t$volcano, "ADT day 180"), km("PSA"), km("Testosterone")))
  status <- data.frame(label = c("No platinum", "Platinum"), colour = c(ALT_NEUTRAL, ALT_BLUE[["high"]]), shape = NA)
  W <- 89; x2 <- 94
  page <- alt_page(168, list(
    alt_panel(left[[1]], 0, 0, W, 66, "a", "Laboratory associations at ADT day 0"),
    alt_panel(right[[1]], x2, 0, W, 66, "b", "Laboratory associations at ADT day 180"),
    alt_panel(alt_key_grob(alt_lab_key(t$volcano$category), ALT_WIDTH), 0, 66.5, ALT_WIDTH, 4),
    alt_panel(left[[2]], 0, 74, W, 44, "c", "PSA before and after ADT start"),
    alt_panel(right[[2]], x2, 74, W, 44, "d", "Freedom from platinum by mean PSA"),
    alt_panel(left[[3]], 0, 120, W, 44, "e", "Testosterone before and after ADT start"),
    alt_panel(right[[3]], x2, 120, W, 44, "f", "Freedom from platinum by mean testosterone"),
    alt_panel(alt_key_grob(status, W), 0, 164, W, 4)))
  n <- table(t$volcano$landmark)
  list(page = page, caption = paste0("Figure 3. Pooled laboratory associations with platinum treatment across four sites.\n\n",
    "(a,b) Federated univariable Cox associations of pre-landmark mean laboratory values at ADT day 0 (a; ", n[["ADT day 0"]],
    " features) and day 180 (b; ", n[["ADT day 180"]], " features). Hazard ratios are per standard deviation on a logarithmic scale, in ",
    "the direction associated with higher risk; labels say whether the higher or the lower value carries it (hazard ratios for ",
    "lower values are reciprocals). The vertical axis is capped at 30. The dashed line marks q = 0.05 (Benjamini-Hochberg, within ",
    "landmark). The eight smallest q values, PSA, testosterone and alkaline phosphatase are labelled. (c,e) Mean ",
    "log10(1 + x) PSA (c) and testosterone (e) by later platinum treatment, with 95% confidence intervals; bins with at least 10 ",
    "patients per group are shown and the dashed line marks ADT start. (d,f) Kaplan-Meier curves of freedom from platinum ",
    "treatment from ADT day 180 for the bottom (lighter) and top (darker) 20% of mean PSA (d) and testosterone (f), with ",
    "pointwise 95% confidence intervals and log-rank P values; keys give events/patients and the vertical axes do not start at zero. The middle 60% is not shown.\n\nCohorts included ",
    "22,140 patients (665 platinum events) at day 0 and 21,215 (565) at day 180, from Dana-Farber, Fred Hutch, Johns Hopkins and ",
    "Memorial Sloan Kettering. Site counts are rounded to the nearest 5. ADT, androgen-deprivation therapy; CBC, complete blood ",
    "count; CMP, comprehensive metabolic panel; LFT, liver function test; PSA, prostate-specific antigen; SD, standard deviation."))
}

# ---- Figure 4 (and S5) ------------------------------------------------------
# Ranked bars of the `ALT_TOP` largest terms: coefficients by direction, split gains by laboratory category.
ALT_TOP <- 12
ALT_DIRECTION <- c("Higher hazard" = ALT_NAVY, "Lower hazard" = ALT_NEUTRAL)
alt_feature_panels <- function(t) {
  days <- unname(ALT_LANDMARKS)
  top <- function(d, far) do.call(rbind, lapply(days, function(day) { x <- d[d$landmark == day, ]
    x[order(-far(x$value)), ][seq_len(min(ALT_TOP, nrow(x))), ] }))
  en <- top(t$elastic_net, function(v) abs(log(v))); gain <- top(t$xgboost, identity)
  en$fill <- unname(ALT_DIRECTION[1 + (en$value < 1)]); gain$fill <- unname(ALT_LAB[gain$category])
  rows <- function(d) max(table(d$landmark))
  stretch <- range(en$value); limits <- exp(1.08 * c(min(log(stretch[1]), -.01), max(log(stretch[2]), .01)))
  breaks <- c(.7, .8, .9, 1, 1.1, 1.2, 1.3, 1.4); breaks <- breaks[breaks >= limits[1] & breaks <= limits[2]]
  hazard <- lapply(days, function(day) alt_importance_bars(en[en$landmark == day, ], "Hazard ratio per SD", day, ref = 1,
    log = TRUE, limits = limits, breaks = breaks, labels = format(breaks, trim = TRUE), rows = rows(en)))
  gains <- lapply(days, function(day) alt_importance_bars(gain[gain$landmark == day, ], "Split gain", day,
    limits = c(0, max(gain$value)), rows = rows(gain)))
  left <- alt_align(list(hazard[[1]], gains[[1]])); right <- alt_align(list(hazard[[2]], gains[[2]]))
  list(en = list(left[[1]], right[[1]]), gain = list(left[[2]], right[[2]]), rows = c(en = rows(en), gain = rows(gain)),
    categories = gain$category)
}
# Bars from chance for each landmark: age-only baselines in grey, laboratory models in blue, XGBoost (the model
# carried to Figures 5 and 6) dark.
alt_test_auc <- function(t) {
  a <- t$auc; names <- sub("^(Age-only|Elastic-net|Dynamic) ", "\\1\n", ALT_MODEL_ORDER)
  a$label <- factor(names[match(a$model, ALT_MODEL_ORDER)], names[ALT_MODEL_ORDER %in% a$model])
  a$colour <- ifelse(grepl("^Age", a$model), ALT_NEUTRAL, ifelse(a$model == "XGBoost", ALT_NAVY, ALT_STEEL))
  alt_align(lapply(unname(ALT_LANDMARKS), function(day) alt_auc_bars(data.frame(label = a$label, est = a$estimate, lo = a$lower,
    hi = a$upper, colour = a$colour)[a$landmark == day, ], day)), "heights")
}
alt_model_figure <- function(t, auc_h = 36, pitch = 3.1) {
  f <- alt_feature_panels(t); W <- 89; x2 <- 94; y <- auc_h + 3; auc <- alt_test_auc(t)
  h <- ALT_HEAD + 14 + pitch * f$rows; y2 <- y + h[["en"]] + 5; y3 <- y2 + h[["gain"]] + .8
  category <- alt_lab_key(f$categories); category$shape <- 22
  direction <- data.frame(label = names(ALT_DIRECTION), colour = unname(ALT_DIRECTION), shape = 22)
  alt_page(y3 + 4.5, list(
    alt_panel(auc[[1]], 0, 0, W, auc_h, "a", "Held-out discrimination for platinum treatment"),
    alt_panel(auc[[2]], x2, ALT_HEAD, W, auc_h - ALT_HEAD),
    alt_panel(f$en[[1]], 0, y, W, h[["en"]], "b", "Elastic-net Cox coefficients"),
    alt_panel(f$en[[2]], x2, y + ALT_HEAD, W, h[["en"]] - ALT_HEAD),
    alt_panel(alt_key_grob(direction, ALT_WIDTH), 0, y + h[["en"]] + .5, ALT_WIDTH, 4),
    alt_panel(f$gain[[1]], 0, y2, W, h[["gain"]], "c", "XGBoost feature importance"),
    alt_panel(f$gain[[2]], x2, y2 + ALT_HEAD, W, h[["gain"]] - ALT_HEAD),
    alt_panel(alt_key_grob(category, ALT_WIDTH), 0, y3, ALT_WIDTH, 4)))
}
ALT_FEATURE_NOTE <- paste("Each bar is one model input: a laboratory test and, in brackets, the summary of its values before the",
  "landmark. In b, dark bars raise and grey bars lower the hazard. In c, colour gives the laboratory category. Age is not ranked.")
ALT_MODEL_NOTE <- paste("Models were trained on pooled Dana-Farber, Fred Hutch, Johns Hopkins and Memorial Sloan Kettering data;",
  "test sets held 4,429 patients (133 events) at day 0 and 4,245 (113) at day 180. Gains measure split improvement and have no",
  "direction. ADT, androgen-deprivation therapy; AUC(t), time-dependent area under the receiver-operating-characteristic curve;",
  "CBC, complete blood count; CMP, comprehensive metabolic panel; LFT, liver function test; SD, standard deviation.")
alt_figure4 <- function(t) list(page = alt_model_figure(t), caption = paste0(
  "Figure 4. Federated multivariable laboratory models of platinum treatment.\n\n(a) Mean AUC(t) in held-out test patients at ADT ",
  "days 0 and 180, for models trained on all four sites and age-only baselines (grey); XGBoost, the model carried forward, is dark. ",
  "Bars start at 0.5 (no discrimination), lines are 95% confidence intervals and the value is written above. (b) The ", ALT_TOP,
  " largest elastic-net Cox coefficients at each landmark, as hazard ratios per SD on a logarithmic axis: above 1, higher platinum ",
  "hazard given the other features. (c) The ", ALT_TOP, " largest XGBoost split gains. ", ALT_FEATURE_NOTE, "\n\n", ALT_NO_ADJUSTMENT,
  " Dynamic DeepHit was not refit without these terms and is used as delivered. ", ALT_MODEL_NOTE))

# ---- Figure 5 ---------------------------------------------------------------
ALT_ENDPOINT_ORDER <- unname(ALT_ENDPOINTS[c("platinum", "nepc_t1", "nepc_t1_t2", "nepc_t1_t2_t3", "avpc")])
alt_figure5 <- function(t) {
  # AUC(t) at whole years after the landmark, with the mean over the whole grid at the right.
  a <- t$auc; yearly <- alt_auc_at_years(t$horizon); endpoints <- intersect(ALT_ENDPOINT_ORDER, a$endpoint)
  matrix <- alt_align(lapply(c(0, 180), function(day) { y <- yearly[yearly$landmark_days == day, ]; m <- a[a$landmark_days == day, ]
    alt_auc_matrix(data.frame(row = factor(y$endpoint, endpoints), column = factor(y$year), auc = y$auc),
      data.frame(row = m$endpoint, text = alt_ci(m$estimate, m$lower, m$upper)), ALT_LANDMARKS[[as.character(day)]]) }), "heights")
  shown <- c("Platinum", "NEPC tiers 1\u20133", "AVPC")
  # Curves take the colour of their endpoint, as in Figure 1e: blue for platinum, indigo for NEPC and AVPC.
  km <- alt_align(lapply(1:3, function(i) { s <- t$km_stats[t$km_stats$endpoint == shown[i], ]
    s <- s[match(ALT_FIFTHS, s$stratum), ]
    alt_km(t$km[t$km$endpoint == shown[i], ], alt_quintile_groups(s$n, s$events, alt_pair(shown[i])),
      ylab = paste0(sub(" .*", "", shown[i]), "-free (%)"), p_value = s$logrank_p[1]) }))
  h <- t$hazard
  predictor <- c(score = paste0(ALT_SCORE, ", per SD"), gleason = paste0(ALT_GLEASON, ", per point"), tsg_count = paste0(ALT_TSG, ", per gene"))
  left <- 40.5; gap <- 3.5                                    # e and f-h share their columns
  e <- alt_forest(data.frame(block = factor(h$endpoint, shown), group = factor(predictor[h$predictor], predictor),
      label = factor(paste0("Day ", h$landmark_days), c("Day 0", "Day 180")), est = h$estimate, lo = h$lower, hi = h$upper,
      filled = h$landmark_days == 180, ci = alt_ci(h$estimate, h$lower, h$upper), p = alt_p(h$p_value)),
    ALT_WIDTH, 35.5, alt_axis(c(.75, 6), c(1, 2, 4), "Hazard ratio", ref = 1, log = TRUE),
    list(list(column = "ci", head = "HR (95% CI)", width = 16.8), list(column = "p", head = "italic(P)", width = 13.4, parse = TRUE, parse_head = TRUE)),
    group_w = 30, label_w = left - 30, block_gap = gap, group_gap = .4)
  # Every stratifier splits all patients in two, so the three contrasts are like for like.
  p <- t$probability; strata <- c(score_half = ALT_SCORE, gleason_group = ALT_GLEASON, trio_group = ALT_TSG)
  short <- c("Lower half" = "Lower", "Upper half" = "Upper"); p$name <- ifelse(p$group %in% names(short), short[p$group], p$group)
  p$x <- 3 * (match(p$stratifier, names(strata)) - 1) + 1 + (p$tier == "high")
  heads <- data.frame(label = unname(strata), x = 3 * (0:2) + 1.5)
  bars <- alt_align(lapply(shown, function(endpoint) { d <- p[p$endpoint == endpoint, ]; d <- d[order(d$x), ]
    alt_probability_bars(data.frame(x = d$x, label = paste0(d$name, "\n", alt_events(d$events, d$n)), est = 100 * d$probability,
      lo = 100 * d$probability_lo, hi = 100 * d$probability_hi, colour = alt_pair(endpoint)[1 + (d$tier == "high")]), heads) }), "heights")
  x <- c(0, 62, 124)
  page <- alt_page(170, c(list(alt_panel(matrix[[1]], 0, 0, 89, 42, "a", paste("Discrimination of the transferred", ALT_SCORE)),
      alt_panel(matrix[[2]], 94, ALT_HEAD, 89, 42 - ALT_HEAD)),
    lapply(1:3, function(i) alt_panel(km[[i]], x[i], 44, 59, 42, letters[i + 1], shown[i])),
    list(alt_panel(e, 0, 88, ALT_WIDTH, 40, "e", paste0(ALT_SCORE, ", ", ALT_GLEASON, " and ", alt_inline(ALT_TSG)))),
    lapply(1:3, function(i) alt_panel(bars[[i]], x[i], 129, 59, 41, letters[i + 5], shown[i]))))
  list(page = page, caption = paste0("Figure 5. Transfer of the platinum-trained federated XGBoost model to Dana-Farber.\n\n",
    "The model was trained at Fred Hutch, Johns Hopkins and Memorial Sloan Kettering and applied unchanged. (a) AUC(t) at one to ",
    "four years after ADT day 0 and day 180 (circles, shaded from 0.5 to 0.9 and read between the two nearest horizons of the ",
    "evaluation grid; a dash is a year outside the grid), and the mean AUC(t) over the grid with its 95% confidence interval. ",
    "Patients and events are in Supplementary Figure 6 and the full grid in Supplementary Figure 11. (b-d) ",
    "Kaplan-Meier curves from ADT day 180 for the bottom (lighter) and top (darker) 20% of scores, with ",
    "pointwise 95% confidence intervals and log-rank P values; keys give events/patients and the vertical axes do not start at zero. ",
    "Blue marks platinum treatment and indigo NEPC and AVPC, here and in f-h. (e) Separate univariable Cox hazard ratios ",
    "with 95% Wald intervals and two-sided Wald P values for the score (all scored patients), Gleason score (patients with a ",
    "Gleason score) and number of altered TP53, RB1 and PTEN genes (sequenced patients). ", ALT_LANDMARK_NOTE, " For tumor suppressor ",
    "genes (TSGs) the clock starts at the sequencing report. (f-h) Five-year event probability (1 - Kaplan-Meier) from 180 days ",
    "after the sequencing report, with 95% confidence intervals, in two groups for each predictor: scores below and above the median, ",
    "Gleason score \u22647 and \u22658, and no or any TSG alteration (lighter, lower-risk group; darker, higher-risk group). Events/patients ",
    "are under each bar. The score is recomputed from laboratory values before each landmark. ",
    ALT_NO_ADJUSTMENT, "\n\nADT, androgen-deprivation therapy; AUC(t), time-dependent area under the receiver-operating-characteristic ",
    "curve; AVPC, aggressive-variant prostate cancer; HR, hazard ratio; NEPC, neuroendocrine prostate cancer; SD, standard deviation."))
}

# ---- Figure 6 ---------------------------------------------------------------
# A small ROC panel; its key (one line per landmark, with the AUC) is returned apart and sits below the plot.
alt_roc <- function(t, outcome) {
  d <- t$roc[t$roc$outcome == outcome, ]
  s <- t$association[t$association$outcome == outcome & t$association$population == "all_scored", ]
  days <- c(0, 180); s <- s[match(days, s$landmark_days), ]
  if (length(s$auc) != 2L || !all(is.finite(c(s$auc, s$auc_low, s$auc_high)))) stop("Figure 6: missing AUC for ", outcome)
  d$day <- factor(d$landmark_days, days)
  # The two landmarks share the estimate colour; day 0 is the lighter line, as its points are open elsewhere.
  colours <- c("0" = ALT_NEUTRAL, "180" = ALT_NAVY)
  plot <- ggplot2::ggplot(d, ggplot2::aes(fpr, tpr, colour = day)) +
    ggplot2::annotate("segment", x = 0, y = 0, xend = 1, yend = 1, colour = ALT_MUTED, linewidth = .2, linetype = "22") +
    ggplot2::geom_path(linewidth = .5) + ggplot2::scale_colour_manual(values = colours) +
    ggplot2::scale_x_continuous(breaks = c(0, .5, 1), labels = c("0", "0.5", "1"), expand = ggplot2::expansion(0)) +
    ggplot2::scale_y_continuous(breaks = c(0, .5, 1), labels = c("0", "0.5", "1"), expand = ggplot2::expansion(0)) +
    ggplot2::coord_fixed(xlim = c(0, 1), ylim = c(0, 1), clip = "off") +
    ggplot2::labs(x = "1 \u2212 specificity", y = "Sensitivity") + alt_theme() +
    ggplot2::theme(plot.margin = ggplot2::margin(2, 6, 1, 1))
  list(plot = plot, key = alt_line_key(paste0("Day ", days, ": AUC ", alt_ci(s$auc, s$auc_low, s$auc_high)), unname(colours),
    x = alt_mm(1), top = 2))
}
# NE staining in the bottom and top 20% of scores. The bar is the share of the group with an NE stain and its dark
# part the share with a positive stain, so testing and positivity are read apart.
alt_staining <- function(d, W, H) {
  share <- function(k, n) paste0(alt_events(k, n), " (", alt_fixed(100 * k / n, 1), "%)")
  ticks <- pretty(c(0, 100 * max(d$stained / d$n)), n = 3)
  alt_forest(data.frame(group = alt_order(alt_landmark(d$landmark_days), unname(ALT_LANDMARKS)), label = factor(d$group, ALT_FIFTHS),
      est = NA_real_, lo = NA_real_, hi = NA_real_, stained_pct = 100 * d$stained / d$n, positive_pct = 100 * d$positive / d$n,
      stained = share(d$stained, d$n), positive = share(d$positive, d$stained)),
    W, H, alt_axis(range(ticks), ticks, "Patients with an NE stain (%)"),
    list(list(column = "stained", head = "NE-stained/N", width = 19), list(column = "positive", head = "NE-positive/stained", width = 23)),
    group_w = 19, label_w = 16, block_titles = FALSE, group_gap = .4,
    bars = list(columns = c("stained_pct", "positive_pct"), colours = c(ALT_INDIGO_PALE, ALT_SUBTYPE[["NEPC"]])))
}
# What the NE-stained rows say about testing, for the caption: an interval that holds 1 cannot be told from testing.
alt_staining_note <- function(d, staining) {
  x <- d[d$population == "ne_tested" & d$outcome == "ne_ihc_positive", ]; x <- x[order(x$landmark_days), ]
  beyond <- is.finite(x$or_low) & x$or_low > 1
  reading <- ifelse(beyond, "the association is not explained by who was stained", "the association cannot be separated from who was stained")
  ratio <- vapply(x$landmark_days, function(day) { g <- staining[staining$landmark_days == day, ]; g <- g[match(ALT_FIFTHS, g$group), ]
    sprintf("%s times as likely to be stained and, once stained, %s times as likely to be positive",
      alt_fixed(g$stained[2] / g$n[2] / (g$stained[1] / g$n[1]), 1), alt_fixed(g$positive[2] / g$stained[2] / (g$positive[1] / g$stained[1]), 1)) }, "")
  paste0(paste0("At day ", x$landmark_days, " the top 20% of scores were ", ratio, " as the bottom 20%, and the odds ratio among ",
    "NE-stained patients was ", alt_ci(x$odds_ratio, x$or_low, x$or_high), ": ", reading, ".", collapse = " "), " ")
}
ALT_IHC_ROWS <- c("all_scored ihc_tested" = "Lineage-panel IHC testing", "all_scored ne_ihc_positive" = "NE-positive IHC",
  "ihc_tested ne_ihc_positive" = "NE-positive IHC,\namong IHC-tested", "ne_tested ne_ihc_positive" = "NE-positive IHC,\namong NE-stained",
  "all_scored pr_loss" = "Prostate-lineage loss", "all_scored ar_loss" = "AR loss")
ALT_GENE_ROWS <- c("sequenced TP53_ANY" = "TP53", "sequenced RB1_ANY" = "RB1", "sequenced PTEN_ANY" = "PTEN",
  "sequenced two_of_three" = "Two or more\nof the three")
# One axis for both odds-ratio panels, wide enough for every estimate; intervals beyond it end in an arrow.
alt_or_axis <- function(est) {
  est <- est[is.finite(est)]; limits <- c(min(.85, .9 * est), max(2.1, 1.12 * est))
  breaks <- c(.25, .5, .75, 1, 1.25, 1.5, 2, 3, 4, 6, 8); breaks <- breaks[breaks >= limits[1] & breaks <= limits[2]]
  if (limits[2] > 2.6) breaks <- setdiff(breaks, c(.75, 1.25))
  alt_axis(limits, breaks, paste("Odds ratio per SD of", ALT_SCORE), ref = 1, log = TRUE, labels = ifelse(breaks %% 1 == 0, sprintf("%.1f", breaks), breaks))
}
alt_or_forest <- function(d, rows, height, axis) {
  percent <- function(n, N, pct) ifelse(is.finite(pct), paste0(alt_events(n, N), " (", alt_fixed(pct, 1), "%)"), "n/e")
  alt_forest(data.frame(group = factor(alt_recode(paste(d$population, d$outcome), rows, "Figure 6 row"), rows),
      label = factor(paste("Day", d$landmark_days), c("Day 0", "Day 180")), est = d$odds_ratio, lo = d$or_low, hi = d$or_high,
      filled = d$landmark_days == 180, counts = alt_events(d$events, d$n), high = percent(d$high_n, d$high_N, d$high_pct),
      low = percent(d$low_n, d$low_N, d$low_pct), ci = alt_ci(d$odds_ratio, d$or_low, d$or_high), p = alt_p(d$p_lrt)),
    ALT_WIDTH, height, axis,
    list(list(column = "ci", head = "OR (95% CI)", width = 21), list(column = "p", head = "italic(P)", width = 14, parse = TRUE, parse_head = TRUE),
      list(column = "counts", head = "Events/N", width = 16), list(column = "low", head = "Bottom 20%", width = 22),
      list(column = "high", head = "Top 20%", width = 23)),
    group_w = 32, label_w = 12.5, block_titles = FALSE, group_gap = .4, italic = c("TP53", "RB1", "PTEN"))
}
alt_figure6 <- function(t) {
  d <- t$association; ihc <- d[d$clock == "adt", ]; genes <- d[d$clock == "sequencing", ]; full <- nrow(genes) > 0
  axis <- alt_or_axis(d$odds_ratio); synthetic <- isTRUE(t$manifest$synthetic)
  # A ROC panel is 36 mm wide; its two key lines take 7 mm below the square plot.
  roc <- function(outcome, x, y, tag) { r <- alt_roc(t, outcome)
    list(alt_panel(r$plot, x, y, 36, 39, tag, ALT_IHC_ROWS[[paste("all_scored", outcome)]]), alt_panel(r$key, x, y + 39, 36, 7)) }
  title <- paste(ALT_SCORE, "and later IHC findings")
  stain <- data.frame(label = c("NE-positive", "NE-stained, negative"), colour = c(ALT_SUBTYPE[["NEPC"]], ALT_INDIGO_PALE), shape = 22)
  panels <- if (full) c(list(
    alt_panel(alt_or_forest(ihc, ALT_IHC_ROWS, 60.5, axis), 0, 0, ALT_WIDTH, 65, "a", title),
    alt_panel(alt_or_forest(genes, ALT_GENE_ROWS, 43.5, axis), 0, 67, ALT_WIDTH, 48, "b",
      paste(ALT_SCORE, "and tumor alterations, days from sequencing report")),
    alt_panel(alt_staining(t$staining, 105, 30), 0, 117.5, 105, 30 + ALT_HEAD, "c", "NE staining and result by score group"),
    alt_panel(alt_key_grob(stain, 105), 0, 117.5 + 30 + ALT_HEAD + .5, 105, 4)),
    roc("ihc_tested", 109, 117.5, "d"), roc("ne_ihc_positive", 147, 117.5, "e")) else c(list(
    alt_panel(alt_or_forest(ihc, ALT_IHC_ROWS, 46, axis), 0, 0, ALT_WIDTH, 50.5, "a", title)),
    roc("ihc_tested", 30, 54, "b"), roc("ne_ihc_positive", 110, 54, "c"))
  height <- if (full) 164 else 100.5
  if (synthetic) panels <- c(panels, list(alt_synthetic_mark(height)))
  curves <- if (full) c("d,e", "d", "e") else c("b,c", "b", "c")
  list(page = alt_page(height, panels), caption = paste0(if (synthetic) "SYNTHETIC DATA.\n\n",
    "Figure 6. Transferred ", ALT_SCORE, ", later immunohistochemistry (IHC) findings", if (full) " and tumor alterations", ".\n\n",
    "(a) Odds ratios per standard deviation of the platinum-trained XGBoost score with 95% Wald intervals and nominal two-sided ",
    "likelihood-ratio P values, in all scored patients", if (full) paste0(" unless a row names a tested group: patients with any ",
      "lineage-panel IHC result, or with an NE stain result, in the same report window. Clinicians choose who is stained, so ",
      "the odds ratios among tested patients can be biased in either direction"), ". ", ALT_LANDMARK_NOTE, " The last two columns ",
    "give patients with the finding among the bottom and top 20% of scores at each landmark. ", if (full) paste0("(b) The same ",
      "odds ratios for alterations in TP53, RB1 and PTEN and in two or more of the three, in scored patients with an OncoPanel ",
      "report (the report closest to ADT start). Here day 0 and day 180 count from the sequencing report, and the score uses ",
      "laboratory values up to that day. An alteration is any mutation, structural variant or copy-number call; one-copy and ",
      "two-copy deletions are not separated, and a gene without a call counts as unaltered. Odds ratios are not adjusted for how ",
      "many other genes are altered. Standard deviations and 20% groups in a and b come from all scored patients in that ",
      "analysis at that landmark, not from the tested patients. (c) NE staining in the bottom and top 20% of scores: the bar is ",
      "the share of the group with an NE stain result and its dark part the share with a positive stain. ",
      alt_staining_note(d, t$staining)),
    "(", curves[1], ") Receiver-operating-characteristic curves for lineage-panel IHC ",
    "testing (", curves[2], ") and NE-positive IHC (", curves[3], ") in all scored patients, from out-of-fold predictions of a score-only ",
    "logistic model (5-fold cross-validation), ",
    "with bootstrap 95% confidence intervals.\n\nIHC testing requires an interpretable AR, prostate-lineage or neuroendocrine (NE) ",
    "stain in an eligible tumor part; Ki-67 alone does not qualify. NE-positive IHC requires positive or focal/weak synaptophysin, ",
    "chromogranin, INSM1 or a generic NE-marker statement; CD56, NSE and morphology-only diagnoses do not qualify. Prostate-lineage ",
    "loss requires all called prostate markers in a part to be negative or weak/focal. AR loss requires negative or weak/focal AR ",
    "with no fully positive AR in that part. Reports are dated after the landmark and within 3,650 days of ADT start. Prior findings ",
    "do not exclude patients, testing opportunities vary, and analyses do not adjust for censoring, so these are later documented ",
    "findings and not incident transformation. ", ALT_NO_ADJUSTMENT, "\n\nADT, androgen-deprivation therapy; AR, androgen receptor; ",
    "AUC, area under the curve; OR, odds ratio; SD, standard deviation."))
}
