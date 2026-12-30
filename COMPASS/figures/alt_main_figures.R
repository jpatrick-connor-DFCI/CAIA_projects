# Alternative main figures 2-6. Each function takes the prepared tables of one figure (alt_figure_data.R) and
# returns list(page =, caption =). Panel letters follow the standard figures.

ALT_NO_ADJUSTMENT <- paste("The elastic-net Cox and XGBoost models use no adjustment terms at inference: laboratory",
  "observation counts and missing-value indicators were fitted during federated training and dropped before export, so",
  "predictions use laboratory features and age alone (Extended Data Fig. 4 keeps these terms).")
ALT_TEST_NOTE <- "Circles mark P < 0.05 and diamonds P \u2265 0.05."
ALT_LANDMARK_NOTE <- paste("Open points, ADT day 0; filled points, ADT day 180.", ALT_TEST_NOTE)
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
    ggplot2::theme(axis.line = ggplot2::element_blank(), axis.ticks = ggplot2::element_blank(),
      axis.text.x = ggplot2::element_text(size = ALT_PT[["name"]]), axis.text.y = ggplot2::element_text(size = ALT_PT[["name"]]))
}
alt_figure2 <- function(t) {
  classes <- c("PRAD", "AVPC", "NEPC T1", "NEPC T2", "NEPC T3"); names <- c("PRAD", "AVPC", "NEPC\ntier 1", "NEPC\ntier 2", "NEPC\ntier 3")
  m <- t$confusion; m$fraction <- m$row_fraction
  m$truth <- names[match(m$truth, classes)]; m$pred <- names[match(m$pred, classes)]
  a <- alt_heatmap(m, "pred", "truth", "LLM label", "Chart review", names, names, as.character(m$n))
  s <- t$metrics
  b <- alt_forest(data.frame(group = factor(s$metric, c("Accuracy", "Precision", "Recall", "Specificity")),
      label = factor(s$class, names(ALT_SUBTYPE)), colour = unname(ALT_SUBTYPE[s$class]),
      est = s$estimate, lo = s$lower, hi = s$upper, counts = alt_events(s$events, s$n),
      ci = alt_ci(s$estimate, s$lower, s$upper)),
    104, 70.3, alt_axis(c(.5, 1), seq(.5, 1, .1), "One-vs-rest estimate"),
    list(list(column = "counts", head = "n/N"), list(column = "ci", head = "Estimate (95% CI)")),
    group_w = 19, label_w = 0, block_titles = FALSE)
  k <- t$composition; k$subtype <- factor(k$subtype, rev(names(ALT_SUBTYPE)))
  totals <- tapply(k$n, k$platinum, sum)
  rows <- c(positive = paste0("Platinum\n(n = ", alt_count(totals[["positive"]]), ")"),
    negative = paste0("No platinum\n(n = ", alt_count(totals[["negative"]]), ")"))
  k$row <- factor(rows[k$platinum], rev(rows)); k <- k[order(k$row, rev(k$subtype)), ]
  k$end <- stats::ave(k$fraction, k$row, FUN = cumsum); k$mid <- k$end - k$fraction / 2
  # Shares too narrow for their label are written above the bar.
  k$inside <- k$fraction > .1; k$text <- paste0(alt_fixed(100 * k$fraction, 1), "%")
  # c and d share row positions: bars of one thickness, close together and close to the panel letters.
  bar <- .65; rows_y <- ggplot2::scale_y_discrete(expand = ggplot2::expansion(add = c(bar / 2 + .12, bar / 2 + .04)))
  c_panel <- ggplot2::ggplot(k, ggplot2::aes(fraction, row)) +
    ggplot2::geom_col(ggplot2::aes(fill = subtype), width = bar, colour = "white", linewidth = .3) +
    ggplot2::geom_text(data = k[k$inside, ], ggplot2::aes(x = mid, label = text),
      colour = ifelse(k$subtype[k$inside] == "PRAD", ALT_INK, "white"), size = alt_size("small"), family = FIGURE_FONT) +
    ggplot2::geom_text(data = k[!k$inside, ], ggplot2::aes(x = ifelse(subtype == "NEPC", .968, .955), label = text,
      hjust = ifelse(subtype == "NEPC", 0, 1)), nudge_y = .435, size = alt_size("small"), family = FIGURE_FONT, colour = ALT_INK) +
    ggplot2::scale_fill_manual(values = ALT_SUBTYPE) +
    ggplot2::scale_x_continuous(breaks = seq(0, 1, .25), labels = function(x) paste0(100 * x, "%"), expand = ggplot2::expansion(mult = c(0, .02))) + rows_y +
    ggplot2::coord_cartesian(clip = "off") + ggplot2::labs(x = "Patients", y = NULL) + alt_theme() + alt_named_rows()
  p <- t$platinum; p <- p[match(c("AVPC or NEPC", "PRAD"), p$group), ]
  p$group <- sub("or NEPC", "or\nNEPC", p$group); p$group <- factor(p$group, rev(p$group))
  p$text <- paste0(alt_fixed(100 * p$estimate, 1), "%  (", alt_events(p$events, p$n), ")")
  d <- ggplot2::ggplot(p, ggplot2::aes(estimate, group)) +
    ggplot2::geom_col(width = bar, fill = ALT_BLUE[["high"]]) +
    ggplot2::geom_errorbar(ggplot2::aes(xmin = lower, xmax = upper), orientation = "y", width = .16, linewidth = .85, colour = "white") +
    ggplot2::geom_errorbar(ggplot2::aes(xmin = lower, xmax = upper), orientation = "y", width = .16, linewidth = ALT_CI, colour = ALT_INK) +
    ggplot2::geom_text(ggplot2::aes(x = upper + .018, label = text), hjust = 0, size = alt_size("small"),
      colour = ALT_INK, family = FIGURE_FONT) +
    ggplot2::scale_x_continuous(breaks = seq(0, .5, .1), labels = function(x) paste0(100 * x, "%"), expand = c(0, 0)) + rows_y +
    ggplot2::coord_cartesian(xlim = c(0, .5), clip = "off") +
    ggplot2::labs(x = "Patients given platinum", y = NULL) + alt_theme() + alt_named_rows() + ggplot2::theme(plot.margin = ggplot2::margin(2, 65, 1, 0))
  odds <- grid::textGrob(parse(text = paste0("'Odds ratio ", alt_fixed(t$enrichment$OR, 1), ", '*", alt_p(t$enrichment$p_value, TRUE))),
    gp = alt_gp("text"))
  key <- data.frame(label = names(ALT_SUBTYPE), colour = unname(ALT_SUBTYPE), shape = 22)
  # The first row names of c and d start under the letters, so those plots start 2.5 mm lower.
  h1 <- 77.5; y2 <- h1 + ALT_KEY_GAP; h2 <- 43; end <- y2 + 2.5 + h2 + ALT_KEY_GAP
  page <- alt_page(end + ALT_STEP, list(
    alt_letter("a", 0, 0), alt_panel(a, 0, 0, 82, h1),
    alt_letter("b", 86.5, 0), alt_panel(b, 86.5, 0, 104, 70.3),
    alt_key_panel(transform(key, shape = 21), 86.5, 70.3 + ALT_KEY_GAP, 104),
    alt_letter("c", 0, y2), alt_panel(c_panel, 0, y2 + 2.5, 90, h2),
    alt_key_panel(key, 0, end, 90),
    alt_letter("d", 94.5, y2), alt_panel(d, 94.5, y2 + 2.5, 96, h2),
    alt_panel(odds, 94.5, end, 96, ALT_STEP)))
  list(page = page, caption = paste0("Figure 2. Large language model (LLM) classification of prostate cancer subtypes in the ",
    "DFCI analysis cohort.\n\n(a) LLM labels against manual chart review among ", sum(m$n), " reviewed patients; cells give ",
    "patients and shading the share of each chart-review row. (b) One-vs-rest accuracy, precision, recall and specificity by subtype. ",
    "Each metric shows PRAD, AVPC and NEPC from top to bottom. Points give estimates, lines show 95% Wilson intervals and n/N gives the numerator and denominator. ",
    "(c) LLM subtype among patients with (n = ", alt_count(totals[["positive"]]), ") and without (n = ", alt_count(totals[["negative"]]),
    ") any dated platinum treatment. (d) Share of patients given platinum among those with AVPC or NEPC and those with PRAD; ",
    "whiskers show 95% Wilson intervals. The odds ratio and two-sided P value are from Fisher's exact test. ", ALT_COUNT_NOTE, "\n\n",
    "AVPC, aggressive-variant prostate cancer; NEPC, neuroendocrine prostate cancer; PRAD, prostate adenocarcinoma. NEPC tiers ",
    "1 to 3 run from the most to the least specific pathology evidence."))
}

# ---- Figure 3 ---------------------------------------------------------------
alt_volcano <- function(d, landmark, ylab = TRUE) {
  d <- d[d$landmark == landmark, ]; d <- d[order(d$q_value), ]
  # Labelled: the eight smallest q values, and PSA, testosterone and alkaline phosphatase wherever they fall.
  d$text <- ifelse(seq_len(nrow(d)) <= 8 | d$lab %in% c("PSA", "Testosterone") | grepl("alkaline phosphatase", d$label), d$label, "")
  d$text <- sub("alkaline phosphatase", "ALP", sub("body temperature", "temperature", d$text))
  # On two lines at day 0, where the leader of ALP passes beside it.
  if (landmark == "ADT day 0") d$text <- sub("^(\\w+) PSA$", "\\1\nPSA", d$text)
  # Labels of points in the dense corner start above it.
  corner <- nzchar(d$text) & d$y < 9 & d$hazard_ratio < 1.25; psa <- corner & d$lab == "PSA"
  lift <- ifelse(psa, 4.5, ifelse(corner, 5.5, 0)); shift <- ifelse(psa, .02, 0)
  lift[corner & grepl("alkaline", d$label)] <- 11
  shift[corner & d$lab == "Platelets"] <- .055
  # At day 180 temperature sits level with albumin, so the albumin label goes below both.
  low <- landmark == "ADT day 180" & grepl("albumin", d$text); lift[low] <- -3.5; shift[low] <- .04
  d$category <- factor(d$category, names(ALT_LAB)); q_line <- -log10(.05)
  ggplot2::ggplot(d, ggplot2::aes(hazard_ratio, y)) +
    ggplot2::geom_hline(yintercept = q_line, colour = ALT_MUTED, linewidth = ALT_THIN, linetype = "22") +
    ggplot2::annotate("text", x = 1.78, y = q_line + .9, label = "italic(q)*' = 0.05'", parse = TRUE, hjust = 1,
      size = alt_size("small"), family = FIGURE_FONT, colour = ALT_MUTED) +
    ggrepel::geom_text_repel(ggplot2::aes(label = text), size = alt_size("text"), family = FIGURE_FONT, colour = ALT_INK,
      lineheight = .9, segment.size = .15, segment.colour = ALT_MUTED, min.segment.length = .1, box.padding = .22, point.padding = .12,
      max.overlaps = Inf, seed = 1, force = 2, nudge_x = shift, nudge_y = lift, max.time = 3, max.iter = 50000) +
    ggplot2::geom_point(ggplot2::aes(fill = category, shape = category), colour = "white", size = 2.4, stroke = .2) +
    ggplot2::scale_fill_manual(values = ALT_LAB) + ggplot2::scale_shape_manual(values = ALT_LAB_SHAPE) +
    ggplot2::scale_x_log10(limits = c(1, 1.8), breaks = c(1, 1.2, 1.4, 1.6, 1.8), expand = ggplot2::expansion(mult = c(.01, .03))) +
    ggplot2::scale_y_continuous(limits = c(0, 33), breaks = c(0, 10, 20, 30), labels = c("0", "10", "20", "\u226530"),
      expand = ggplot2::expansion(mult = c(0, 0))) +
    ggplot2::coord_cartesian(clip = "off") +
    ggplot2::labs(x = "Hazard ratio per SD (log scale)", y = if (ylab) expression(bold(-log[10]*"("*q*")")) else NULL,
      title = landmark) + alt_theme()
}
# What the horizontal axis of both volcano plots means, as in the standard figure: an arrow away from 1.
alt_direction_guide <- function(x = c(.22, .78)) grid::gTree(children = grid::gList(
  grid::segmentsGrob(x[1], alt_mm(5.4), x[2], alt_mm(5.4), arrow = grid::arrow(length = alt_mm(1.6), type = "closed"),
    gp = grid::gpar(col = ALT_INK, fill = ALT_INK, lwd = 1.1)),
  grid::segmentsGrob(x[1], alt_mm(4.5), x[1], alt_mm(6.3), gp = grid::gpar(col = ALT_INK, lwd = 1.1)),
  grid::textGrob("1", grid::unit(x[1], "npc") - alt_mm(2.2), alt_mm(5.4), gp = alt_gp("text")),
  grid::textGrob("Larger association with platinum hazard in the labeled direction", .5, alt_mm(1.7), gp = alt_gp("text"))))
alt_trajectory <- function(d, ylab, title) {
  d$status <- ifelse(d$stratum == 1, "Platinum", "No platinum"); d$months <- d$t_mid / 30.4375
  colours <- c("No platinum" = ALT_NEUTRAL, Platinum = ALT_BLUE[["high"]])
  ggplot2::ggplot(d, ggplot2::aes(months, mean, colour = status, fill = status)) +
    ggplot2::geom_vline(xintercept = 0, colour = ALT_MUTED, linewidth = ALT_THIN, linetype = "22") +
    ggplot2::geom_ribbon(ggplot2::aes(ymin = ci_lo, ymax = ci_hi), alpha = .16, colour = NA) +
    ggplot2::geom_line(linewidth = ALT_CURVE) + ggplot2::geom_point(size = .9, shape = 16) +
    ggplot2::scale_colour_manual(values = colours) + ggplot2::scale_fill_manual(values = colours) +
    ggplot2::scale_x_continuous(breaks = seq(-24, 60, 12), labels = alt_minus) +
    ggplot2::labs(x = "Months from ADT start", y = ylab, title = title) + alt_theme()
}
alt_figure3 <- function(t) {
  centred <- ggplot2::theme(plot.title = ggplot2::element_text(hjust = .5))   # laboratory names over the middle of c-f
  trajectory <- function(lab, unit) alt_trajectory(t$trajectory[t$trajectory$lab == lab, ],
    parse(text = sprintf("bold('Mean '*log[10]*'(1 + %s)')", unit)), lab) + centred
  # PSA and testosterone are androgen-axis values, so their groups take that colour: lighter bottom, darker top 20%.
  km <- function(lab) { s <- t$km_stats[t$km_stats$lab == lab, ]
    alt_km(t$km[t$km$lab == lab, ], alt_quintile_groups(c(s$n_bottom, s$n_top), c(s$events_bottom, s$events_top), unname(ALT_INDIGO)),
      ylab = "Platinum-free (%)", p_value = s$logrank_p, title = lab) + centred }
  left <- alt_align(list(alt_volcano(t$volcano, "ADT day 0"), trajectory("PSA", "PSA"), km("PSA")))
  right <- alt_align(list(alt_volcano(t$volcano, "ADT day 180", ylab = FALSE), trajectory("Testosterone", "testosterone"), km("Testosterone")))
  status <- data.frame(label = c("No platinum", "Platinum"), colour = c(ALT_NEUTRAL, ALT_BLUE[["high"]]), shape = NA)
  W <- ALT_COLUMN; x2 <- W + ALT_GAP; top <- 68.3; lower <- 56.1
  y2 <- top + ALT_KEY_ROW + 7; y3 <- y2 + lower + ALT_KEY_ROW
  # One key for both volcano plots and one for both trajectories; the counts in the Kaplan-Meier keys differ by panel.
  page <- alt_page(y3 + lower, list(
    alt_letter("a", 0, 0), alt_panel(left[[1]], 0, 0, W, top),
    alt_letter("b", x2, 0), alt_panel(right[[1]], x2, 0, W, top),
    alt_key_panel(alt_lab_key(t$volcano$category), 0, top + ALT_KEY_GAP, ALT_WIDTH),
    alt_panel(alt_direction_guide(), 0, top + ALT_KEY_ROW, ALT_WIDTH, 7),
    alt_letter("c", 0, y2), alt_panel(left[[2]], 0, y2, W, lower),
    alt_letter("d", x2, y2), alt_panel(right[[2]], x2, y2, W, lower),
    alt_key_panel(status, 0, y2 + lower + ALT_KEY_GAP, ALT_WIDTH),
    alt_letter("e", 0, y3), alt_panel(left[[3]], 0, y3, W, lower),
    alt_letter("f", x2, y3), alt_panel(right[[3]], x2, y3, W, lower)))
  n <- table(t$volcano$landmark)
  list(page = page, caption = paste0("Figure 3. Pooled laboratory associations with platinum treatment across four sites.\n\n",
    "(a,b) Federated univariable Cox associations of pre-landmark mean laboratory values at ADT day 0 (a; ", n[["ADT day 0"]],
    " features) and day 180 (b; ", n[["ADT day 180"]], " features). Hazard ratios are per standard deviation on a logarithmic scale, in ",
    "the direction associated with higher risk; labels say whether the higher or the lower value carries it (hazard ratios for ",
    "lower values are reciprocals). The vertical axis is capped at 30. The dashed line marks q = 0.05 (Benjamini-Hochberg, within ",
    "landmark). The eight smallest q values, PSA, testosterone and alkaline phosphatase are labelled. (c,d) Mean ",
    "log10(1 + x) PSA (c) and testosterone (d) by later platinum treatment, with 95% confidence intervals; bins with at least 10 ",
    "patients per group are shown and the dashed line marks ADT start. (e,f) Kaplan-Meier curves of freedom from platinum ",
    "treatment from ADT day 180 for the bottom (lighter) and top (darker) 20% of mean PSA (e) and testosterone (f), with ",
    "pointwise 95% confidence intervals and log-rank P values; keys give events/patients and the vertical axes do not start at zero. The middle 60% is not shown.\n\nCohorts included ",
    "22,140 patients (665 platinum events) at day 0 and 21,215 (565) at day 180, from Dana-Farber, Fred Hutch, Johns Hopkins and ",
    "Memorial Sloan Kettering. Site counts are rounded to the nearest 5. ADT, androgen-deprivation therapy; ALP, alkaline phosphatase; CBC, complete blood ",
    "count; CMP, comprehensive metabolic panel; LFT, liver function test; PSA, prostate-specific antigen; SD, standard deviation."))
}

# ---- Figure 4 (and S4) ------------------------------------------------------
# Ranked lollipops for the `ALT_TOP` largest terms: both models use the same laboratory colours.
ALT_TOP <- 12
alt_feature_panels <- function(t) {
  days <- unname(ALT_LANDMARKS)
  top <- function(d, far) do.call(rbind, lapply(days, function(day) { x <- d[d$landmark == day, ]
    x[order(-far(x$value)), ][seq_len(min(ALT_TOP, nrow(x))), ] }))
  # Long names are shortened here so that the text can be large; the caption spells them out.
  short <- function(d) { d$label <- sub("Alkaline phosphatase", "ALP", sub("blood pressure", "BP", d$label)); d }
  t$elastic_net <- short(t$elastic_net); t$xgboost <- short(t$xgboost)
  en <- top(t$elastic_net, function(v) abs(log(v))); gain <- top(t$xgboost, identity)
  en$colour <- alt_recode(en$category, ALT_LAB, "laboratory category")
  gain$colour <- alt_recode(gain$category, ALT_LAB, "laboratory category")
  rows <- function(d) max(table(d$landmark))
  stretch <- range(en$value); limits <- exp(1.08 * c(min(log(stretch[1]), -.01), max(log(stretch[2]), .01)))
  breaks <- c(.6, .8, 1, 1.2, 1.4); breaks <- breaks[breaks >= limits[1] & breaks <= limits[2]]
  hazard <- lapply(days, function(day) alt_importance_lollipops(en[en$landmark == day, ], "Elastic-net HR per SD", day, ref = 1,
    log = TRUE, limits = limits, breaks = breaks, labels = format(breaks, trim = TRUE), rows = rows(en)))
  gains <- lapply(days, function(day) alt_importance_lollipops(gain[gain$landmark == day, ], "XGBoost split gain", day,
    limits = c(0, max(gain$value)), rows = rows(gain)))
  left <- alt_align(list(hazard[[1]], gains[[1]])); right <- alt_align(list(hazard[[2]], gains[[2]]))
  list(en = list(left[[1]], right[[1]]), gain = list(left[[2]], right[[2]]), rows = c(en = rows(en), gain = rows(gain)),
    en_category = split(en$category, en$landmark)[days], gain_category = split(gain$category, gain$landmark)[days])
}
# Bars from chance, one cluster per landmark: age-only baselines in grey, XGBoost (the model carried to Figures 5 and 6)
# dark, and the other models in the colours of S5.
ALT_MODEL_COLOURS <- c("Age-only Cox" = ALT_NEUTRAL, "Age-only XGBoost" = ALT_RULE, "Elastic-net Cox" = ALT_STEEL,
  XGBoost = ALT_NAVY, "Dynamic DeepHit" = ALT_PALE)
alt_test_auc <- function(a) alt_auc_clusters(data.frame(group = factor(a$landmark, unname(ALT_LANDMARKS)),
  label = alt_order(a$model, ALT_MODEL_ORDER), est = a$estimate, lo = a$lower, hi = a$upper,
  colour = alt_recode(a$model, ALT_MODEL_COLOURS, "model")))
alt_model_figure <- function(t, pitch = 4.7) {
  auc_h <- ALT_BARS - ALT_HEAD; auc_end <- ALT_DROP + auc_h; width <- ALT_WIDTH; W <- ALT_COLUMN; x2 <- W + ALT_GAP
  f <- alt_feature_panels(t); models <- levels(alt_order(t$auc$model, ALT_MODEL_ORDER))
  # b and c each have one key under both landmarks, of the laboratory categories either one shows.
  category <- function(present) { key <- alt_lab_key(unique(as.character(unlist(lapply(present, as.character))))); key$shape <- 21
    alt_key_panel(key, 0, 0, width) }
  en_key <- category(f$en_category); gain_key <- category(f$gain_category); at <- function(key, y) { key$y <- y; list(key) }
  h <- 16.5 + pitch * f$rows; y <- auc_end + ALT_KEY_ROW
  key_y <- y + h[["en"]] + ALT_KEY_GAP; y2 <- key_y + en_key$h + ALT_KEY_GAP; y3 <- y2 + h[["gain"]] + ALT_KEY_GAP
  model <- data.frame(label = models, colour = unname(ALT_MODEL_COLOURS[models]), shape = 22)
  alt_page(y3 + gain_key$h, c(at(en_key, key_y), at(gain_key, y3), list(
    alt_letter("a", 0, 0), alt_panel(alt_test_auc(t$auc), 0, ALT_DROP, width, auc_h),
    alt_key_panel(model, 0, auc_end + ALT_KEY_GAP, width), alt_letter("b", 0, y), alt_letter("c", 0, y2),
    alt_panel(f$en[[1]], 0, y, W, h[["en"]]), alt_panel(f$en[[2]], x2, y, W, h[["en"]]),
    alt_panel(f$gain[[1]], 0, y2, W, h[["gain"]]), alt_panel(f$gain[[2]], x2, y2, W, h[["gain"]]))))
}
ALT_FEATURE_NOTE <- paste("In b and c, each dot represents a laboratory input. Parentheses identify the summary of results",
  "before the landmark. Colour indicates laboratory category. Lines extend from 1 for hazard ratios and 0 for split gain.",
  "Age is excluded from the ranking.")
ALT_MODEL_NOTE <- paste("Models were trained on pooled Dana-Farber, Fred Hutch, Johns Hopkins and Memorial Sloan Kettering data;",
  "test sets held 4,429 patients (133 events) at day 0 and 4,245 (113) at day 180. Gains measure split improvement and have no",
  "direction. ADT, androgen-deprivation therapy; AUC(t), time-dependent area under the receiver-operating-characteristic curve;",
  "ALP, alkaline phosphatase; BP, blood pressure; CBC, complete blood count; CMP, comprehensive metabolic panel; HR, hazard ratio; LFT, liver function test; SD, standard deviation.")
alt_figure4 <- function(t) list(page = alt_model_figure(t), caption = paste0(
  "Figure 4. Federated multivariable laboratory models of platinum treatment.\n\n(a) Mean AUC(t) in held-out test patients at ADT ",
  "days 0 and 180, for models trained on all four sites and an age-only baseline (grey); XGBoost, the model carried forward, is dark. ",
  "Bars start at 0.5 (no discrimination), lines are 95% confidence intervals and the value is written above. (b) The ", ALT_TOP,
  " largest elastic-net Cox coefficients at each landmark, as hazard ratios per SD on a logarithmic axis: above 1, higher platinum ",
  "hazard given the other features. (c) The ", ALT_TOP, " largest XGBoost split gains. ", ALT_FEATURE_NOTE, "\n\n", ALT_NO_ADJUSTMENT,
  " Dynamic DeepHit was not refit without these terms and is used as delivered. ", ALT_MODEL_NOTE))

# ---- Figure 5 ---------------------------------------------------------------
ALT_ENDPOINT_ORDER <- unname(ALT_ENDPOINTS[c("platinum", "nepc_t1", "nepc_t1_t2", "nepc_t1_t2_t3", "avpc")])
alt_transfer_auc <- function(a) {
  alt_auc_clusters(data.frame(group = alt_order(a$endpoint, ALT_ENDPOINT_ORDER),
    label = factor(a$landmark_days, c(0, 180)), est = a$estimate, lo = a$lower, hi = a$upper,
    colour = unname(ALT_DAY_COLOURS[as.character(a$landmark_days)])))
}
alt_figure5 <- function(t) {
  W <- ALT_WIDTH; discrimination <- alt_transfer_auc(t$auc)
  auc_key <- data.frame(label = ALT_LANDMARK_KEY$label, colour = unname(ALT_DAY_COLOURS), shape = 22)
  shown <- c("Platinum", "NEPC tiers 1\u20133", "AVPC")
  # Curves take the colour of their endpoint, as in Figure 1e: blue for platinum, indigo for NEPC and AVPC.
  km <- alt_align(lapply(1:3, function(i) { s <- t$km_stats[t$km_stats$endpoint == shown[i], ]
    s <- s[match(ALT_FIFTHS, s$stratum), ]
    alt_km(t$km[t$km$endpoint == shown[i], ], alt_quintile_groups(s$n, s$events, alt_pair(shown[i])),
      ylab = paste0(sub(" .*", "", shown[i]), "-free (%)"), p_value = s$logrank_p[1]) +
      ggplot2::theme(plot.margin = ggplot2::margin(1, 3, 0, 1), axis.title.x = ggplot2::element_text(margin = ggplot2::margin(t = 1.5)),
        axis.title.y = ggplot2::element_text(margin = ggplot2::margin(r = 1.5))) }))
  h <- t$hazard
  e_h <- 53.8; predictor <- c(score = ALT_SCORE, gleason = ALT_GLEASON, tsg_count = ALT_TSG)
  predictor[] <- paste0(predictor, c(", per SD", ", per point", ", per gene"))
  e <- alt_forest(data.frame(block = factor(h$endpoint, shown), group = factor(predictor[h$predictor], predictor),
      label = factor(h$landmark_days, c(0, 180)), colour = ALT_DAY_COLOURS[as.character(h$landmark_days)],
      est = h$estimate, lo = h$lower, hi = h$upper,
      filled = h$landmark_days == 180, significant = h$p_value < .05, ci = alt_ci(h$estimate, h$lower, h$upper), p = alt_p(h$p_value)),
    W, e_h, alt_axis(c(.9, 5), c(1, 2, 4), "Hazard ratio", ref = 1, log = TRUE),
    list(list(column = "ci", head = "HR (95% CI)"), list(column = "p", head = "italic(P)", parse = TRUE, parse_head = TRUE)),
    label_w = 0, block_gap = 3, group_gap = .3, group_above = .85,
    group_face = "plain", group_role = "name")
  # Every stratifier splits all patients in two, so the three contrasts are like for like.
  p <- t$probability; strata <- c(score_half = ALT_SCORE, gleason_group = ALT_GLEASON, trio_group = ALT_TSG)
  short <- c("Lower half" = "Low", "Upper half" = "High"); p$name <- ifelse(p$group %in% names(short), short[p$group], p$group)
  p$x <- 3 * (match(p$stratifier, names(strata)) - 1) + 1.5 + ifelse(p$tier == "high", .75, -.75)
  heads <- data.frame(label = sub(" ", "\n", unname(strata)), x = 3 * (0:2) + 1.5)
  points <- alt_align(lapply(shown, function(endpoint) { d <- p[p$endpoint == endpoint, ]; d <- d[order(d$x), ]
    alt_probability_points(data.frame(x = d$x, label = d$name, events = d$events, n = d$n, est = 100 * d$probability,
      lo = 100 * d$probability_lo, hi = 100 * d$probability_hi, colour = alt_pair(endpoint)[1 + (d$tier == "high")]), heads,
      ylab = paste("5-year", sub("Platinum", "platinum", sub(" .*", "", endpoint)), "risk (%)")) }), "heights")
  # The plots of b-d and f-h start just below their letters, which sit left of the axis. The endpoint names of e start at the
  # left edge, so they are on a line of their own.
  gap <- 1.5; w <- (W - 2 * gap) / 3; x <- (0:2) * (w + gap)
  a_h <- 34.5; km_h <- 49.4; risk_h <- 51.1
  y_km <- ALT_DROP + a_h + ALT_KEY_ROW; y_e <- y_km + ALT_DROP + km_h + ALT_KEY_GAP; end_e <- y_e + 3 + e_h; y_risk <- end_e + ALT_KEY_ROW
  page <- alt_page(y_risk + ALT_DROP + risk_h, c(list(alt_letter("a", 0, 0), alt_panel(discrimination, 0, ALT_DROP, W, a_h),
      alt_key_panel(auc_key, 0, ALT_DROP + a_h + ALT_KEY_GAP, W)),
    lapply(1:3, function(i) alt_letter(letters[i + 1], x[i], y_km)),
    lapply(1:3, function(i) alt_panel(km[[i]], x[i], y_km + ALT_DROP, w, km_h)),
    list(alt_letter("e", 0, y_e), alt_panel(e, 0, y_e + 3, W, e_h),
      alt_key_panel(alt_test_key(ALT_LANDMARK_KEY), 0, end_e + ALT_KEY_GAP, W)),
    lapply(1:3, function(i) alt_letter(letters[i + 5], x[i], y_risk)),
    lapply(1:3, function(i) alt_panel(points[[i]], x[i], y_risk + ALT_DROP, w, risk_h))))
  list(page = page, caption = paste0("Figure 5. Transfer of the COMPASS score to Dana-Farber.\n\n",
    "The COMPASS score is the risk score of the platinum-trained federated XGBoost model, trained at Fred Hutch, Johns Hopkins ",
    "and Memorial Sloan Kettering and applied unchanged. (a) Mean AUC(t) ",
    "for each endpoint at ADT day 0 and day 180. Bars start at 0.5 and vertical lines show 95% confidence intervals. ",
    "Extended Data Fig. 5 gives events and patient counts. (b-d) ",
    "Kaplan-Meier curves from ADT day 180 for the bottom (lighter) and top (darker) 20% of scores, with ",
    "pointwise 95% confidence intervals and log-rank P values; keys give events/patients and the vertical axes do not start at zero. ",
    "Blue marks platinum treatment and indigo NEPC and AVPC, here and in f-h. (e) Separate univariable Cox hazard ratios ",
    "with 95% Wald intervals and two-sided Wald P values for the score (all scored patients), Gleason score (patients with a ",
    "Gleason score) and number of altered TP53, RB1 and PTEN genes (sequenced patients). ", ALT_LANDMARK_NOTE, " For tumor suppressor ",
    "genes (TSGs) the clock starts at the sequencing report. (f-h) Five-year event probability (1 - Kaplan-Meier) from 180 days ",
    "after the sequencing report in two groups for each predictor: scores below and above the median, ",
    "Gleason score \u22647 and \u22658, and no or any TSG alteration (lighter, lower-risk group; darker, higher-risk group). Events and patients (N) ",
    "are under each point. Vertical lines show 95% confidence intervals. The score is recomputed from laboratory values before each landmark. ",
    ALT_NO_ADJUSTMENT, "\n\nADT, androgen-deprivation therapy; AUC(t), time-dependent area under the receiver-operating-characteristic ",
    "curve; AVPC, aggressive-variant prostate cancer; HR, hazard ratio; NEPC, neuroendocrine prostate cancer; SD, standard deviation."))
}

# ---- Figure 6 ---------------------------------------------------------------
# Each ROC panel has its own two AUC estimates below the plot.
alt_roc <- function(t, outcome) {
  d <- t$roc[t$roc$outcome == outcome, ]
  s <- t$association[t$association$outcome == outcome & t$association$population == "all_scored", ]
  days <- c(0, 180); s <- s[match(days, s$landmark_days), ]
  if (length(s$auc) != 2L || !all(is.finite(c(s$auc, s$auc_low, s$auc_high)))) stop("Figure 6: missing AUC for ", outcome)
  d$day <- factor(d$landmark_days, days)
  # Match the line colours to the landmark circles in the forest plots.
  colours <- ALT_DAY_COLOURS
  plot <- ggplot2::ggplot(d, ggplot2::aes(fpr, tpr, colour = day)) +
    ggplot2::annotate("segment", x = 0, y = 0, xend = 1, yend = 1, colour = ALT_MUTED, linewidth = ALT_THIN, linetype = "22") +
    ggplot2::geom_path(linewidth = ALT_CURVE) + ggplot2::scale_colour_manual(values = colours) +
    ggplot2::scale_x_continuous(breaks = c(0, .5, 1), labels = c("0", "0.5", "1"), expand = ggplot2::expansion(0)) +
    ggplot2::scale_y_continuous(breaks = c(0, .5, 1), labels = c("0", "0.5", "1"), expand = ggplot2::expansion(0)) +
    ggplot2::coord_fixed(xlim = c(0, 1), ylim = c(0, 1), clip = "off") +
    ggplot2::labs(x = "1 \u2212 specificity", y = if (outcome == "ihc_tested") "IHC testing sensitivity" else "NE-positive sensitivity") + alt_theme() +
    ggplot2::theme(plot.margin = ggplot2::margin(2, 6, 1, 1))
  list(plot = plot, key = alt_line_key(c("AUC (95% CI)", paste0("Day ", days, "  ", alt_ci(s$auc, s$auc_low, s$auc_high))), c(NA, unname(colours)),
    x = alt_mm(2), top = 2.6))
}
# NE staining in the bottom and top 20% of scores. The bar is the share of the group with an NE stain and its dark
# part the share with a positive stain, so testing and positivity are read apart.
alt_staining <- function(d, W, H) {
  share <- function(k, n) paste0(alt_events(k, n), "\n(", alt_fixed(100 * k / n, 1), "%)")
  ticks <- pretty(c(0, 100 * max(d$stained / d$n)), n = 3)
  alt_forest(data.frame(group = factor(d$landmark_days, c(0, 180), unname(ALT_LANDMARKS)), label = factor(d$group, ALT_FIFTHS),
      est = NA_real_, lo = NA_real_, hi = NA_real_, stained_pct = 100 * d$stained / d$n, positive_pct = 100 * d$positive / d$n,
      stained = share(d$stained, d$n), positive = share(d$positive, d$stained)),
    W, H, alt_axis(range(ticks), ticks, "NE-stained (%)"),
    list(list(column = "stained", head = "Stained"), list(column = "positive", head = "Positive")),
    label_w = 22.3, block_titles = FALSE, group_gap = .25, group_above = .55,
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
ALT_IHC_ROWS <- c("all_scored ihc_tested" = "Lineage-panel\nIHC testing", "all_scored ne_ihc_positive" = "NE-positive IHC",
  "ihc_tested ne_ihc_positive" = "NE-positive IHC,\namong IHC-tested", "ne_tested ne_ihc_positive" = "NE-positive IHC,\namong NE-stained",
  "all_scored pr_loss" = "Prostate-lineage\nloss", "all_scored ar_loss" = "AR loss")
ALT_GENE_ROWS <- c("sequenced TP53_ANY" = "TP53", "sequenced RB1_ANY" = "RB1", "sequenced PTEN_ANY" = "PTEN",
  "sequenced two_of_three" = "Two or more\nof the three")
# One axis for both odds-ratio panels, wide enough for every estimate; intervals beyond it end in an arrow.
alt_or_axis <- function(est) {
  est <- est[is.finite(est)]; limits <- c(min(.85, .9 * est), max(2.1, 1.12 * est))
  breaks <- c(.25, .5, .75, 1, 1.25, 1.5, 2, 3, 4, 6, 8); breaks <- breaks[breaks >= limits[1] & breaks <= limits[2]]
  if (limits[2] > 2.6) breaks <- setdiff(breaks, c(.75, 1.25))
  alt_axis(limits, breaks, paste("Odds ratio per SD of", ALT_SCORE), ref = 1, log = TRUE, labels = ifelse(breaks %% 1 == 0, sprintf("%.1f", breaks), breaks))
}
# `all` has the rows of every panel drawn with this one: columns are sized for all of them, so the panels line up.
alt_or_forest <- function(d, rows, height, axis, all = d, or_head = "OR (95% CI)") {
  percent <- function(n, N, pct) ifelse(is.finite(pct), paste0(alt_events(n, N), " (", alt_fixed(pct, 1), "%)"), "n/e")
  entries <- function(d) data.frame(counts = alt_events(d$events, d$n), high = percent(d$high_n, d$high_N, d$high_pct),
    low = percent(d$low_n, d$low_N, d$low_pct), ci = alt_ci(d$odds_ratio, d$or_low, d$or_high), p = alt_p(d$p_lrt))
  fit <- entries(all); column <- function(name, head, ...) list(column = name, head = head, fit = fit[[name]], ...)
  alt_forest(data.frame(group = factor(alt_recode(paste(d$population, d$outcome), rows, "Figure 6 row"), rows),
      label = factor(d$landmark_days, c(0, 180)), colour = ALT_DAY_COLOURS[as.character(d$landmark_days)],
      est = d$odds_ratio, lo = d$or_low, hi = d$or_high,
      filled = d$landmark_days == 180, significant = d$p_lrt < .05, entries(d)),
    ALT_WIDTH, height, axis,
    list(column("ci", or_head), column("p", "italic(P)", parse = TRUE, parse_head = TRUE),
      column("counts", "Events/N"), column("low", "Bottom 20%"), column("high", "Top 20%")),
    group_w = 33, label_w = 0, block_titles = FALSE, group_gap = .4, italic = c("TP53", "RB1", "PTEN"))
}
alt_figure6 <- function(t) {
  d <- t$association; ihc <- d[d$clock == "adt", ]; genes <- d[d$clock == "sequencing", ]; full <- nrow(genes) > 0
  axis <- alt_or_axis(d$odds_ratio); synthetic <- isTRUE(t$manifest$synthetic)
  roc_w <- 50.5; roc_h <- 51.5
  roc <- function(outcome, x, y, tag) { r <- alt_roc(t, outcome)
    list(alt_letter(tag, x, y), alt_panel(r$plot, x, y + ALT_DROP, roc_w, roc_h), alt_panel(r$key, x, y + ALT_DROP + roc_h, roc_w, 14.5)) }
  stain <- data.frame(label = c("NE-positive", "NE-stained, negative"), colour = c(ALT_SUBTYPE[["NEPC"]], ALT_INDIGO_PALE), shape = 22)
  # Both odds-ratio plots have the day and test key; staining and ROC rows name each day.
  test_key <- function(y) alt_key_panel(alt_test_key(ALT_LANDMARK_KEY), 0, y, ALT_WIDTH)
  a_h <- 74.3; b_h <- 53.3; c_h <- 58.8; b_y <- a_h + ALT_KEY_ROW; y <- if (full) b_y + b_h + ALT_KEY_ROW else b_y
  panels <- if (full) c(list(
    alt_letter("a", 0, 0), alt_panel(alt_or_forest(ihc, ALT_IHC_ROWS, a_h, axis, d), 0, 0, ALT_WIDTH, a_h), test_key(a_h + ALT_KEY_GAP),
    alt_letter("b", 0, b_y), alt_panel(alt_or_forest(genes, ALT_GENE_ROWS, b_h, axis, d, "aOR (95% CI)"), 0, b_y, ALT_WIDTH, b_h), test_key(b_y + b_h + ALT_KEY_GAP),
    alt_letter("c", 0, y), alt_panel(alt_staining(t$staining, 85, c_h), 0, y, 85, c_h),
    alt_key_panel(stain, 0, y + c_h + ALT_KEY_GAP, 85)),
    roc("ihc_tested", 89, y, "d"), roc("ne_ihc_positive", 140, y, "e")) else c(list(
    alt_letter("a", 0, 0), alt_panel(alt_or_forest(ihc, ALT_IHC_ROWS, a_h, axis, d), 0, 0, ALT_WIDTH, a_h), test_key(a_h + ALT_KEY_GAP)),
    roc("ihc_tested", 22, y, "b"), roc("ne_ihc_positive", 118, y, "c"))
  height <- y + ALT_DROP + roc_h + 14.5
  if (synthetic) panels <- c(panels, list(alt_synthetic_mark(height)))
  curves <- if (full) c("d,e", "d", "e") else c("b,c", "b", "c")
  list(page = alt_page(height, panels), caption = paste0(if (synthetic) "SYNTHETIC DATA.\n\n",
    "Figure 6. Transferred ", ALT_SCORE, ", later immunohistochemistry (IHC) findings", if (full) " and tumor alterations", ".\n\n",
    "(a) Odds ratios per standard deviation of the platinum-trained COMPASS score with 95% Wald intervals and nominal two-sided ",
    "likelihood-ratio P values, in all scored patients", if (full) paste0(" unless a row names a tested group: patients with any ",
      "lineage-panel IHC result, or with an NE stain result, in the same report window. Clinicians choose who is stained, so ",
      "the odds ratios among tested patients can be biased in either direction"), ". ", ALT_LANDMARK_NOTE, " The last two columns ",
    "give patients with the finding among the bottom and top 20% of scores at each landmark. ", if (full) paste0("(b) Adjusted ",
      "odds ratios (aOR) per standard deviation of the score for alterations in TP53, RB1 and PTEN and in two or more of the three, in scored patients with an OncoPanel ",
      "report (the report closest to ADT start). Here day 0 and day 180 count from the sequencing report, and the score uses ",
      "laboratory values up to that day. An alteration is any mutation, structural variant or copy-number call; one-copy and ",
      "two-copy deletions are not separated, and a gene without a call counts as unaltered. Logistic models are adjusted ",
      "for log(1 + number of other altered genes), a proxy for genome instability that leaves out TP53, RB1 and PTEN; ",
      "the counts and percentages are not adjusted. Standard deviations and 20% groups in a and b come from all scored patients in that ",
      "analysis at that landmark, not from the tested patients. (c) NE staining in the bottom and top 20% of scores: the bar is ",
      "the share of the group with an NE stain result and its dark part the share with a positive stain. ",
      alt_staining_note(d, t$staining)),
    "(", curves[1], ") Receiver-operating-characteristic curves for lineage-panel IHC ",
    "testing (", curves[2], ") and NE-positive IHC (", curves[3], ") in all scored patients, from out-of-fold predictions of a score-only ",
    "logistic model (5-fold cross-validation). Grey lines indicate day 0 and dark lines day 180. AUCs are shown ",
    "with bootstrap 95% confidence intervals.\n\nIHC testing requires an interpretable AR, prostate-lineage or neuroendocrine (NE) ",
    "stain in an eligible tumor part; Ki-67 alone does not qualify. NE-positive IHC requires positive or focal/weak synaptophysin, ",
    "chromogranin, INSM1 or a generic NE-marker statement; CD56, NSE and morphology-only diagnoses do not qualify. Prostate-lineage ",
    "loss requires all called prostate markers in a part to be negative or weak/focal. AR loss requires negative or weak/focal AR ",
    "with no fully positive AR in that part. Reports are dated after the landmark and within 3,650 days of ADT start. Prior findings ",
    "do not exclude patients, testing opportunities vary, and analyses do not adjust for censoring, so these are later documented ",
    "findings and not incident transformation. ", ALT_NO_ADJUSTMENT, "\n\nADT, androgen-deprivation therapy; AR, androgen receptor; ",
    "AUC, area under the curve; OR, odds ratio; SD, standard deviation."))
}
