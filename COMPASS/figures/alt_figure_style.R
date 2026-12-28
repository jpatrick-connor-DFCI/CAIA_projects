# Style of the alternative manuscript figures (alt_figure_run.R): one typeface, three text sizes, one colour
# map and one page grid, all at final print size. Nothing here changes the standard figures.
#
# Every figure is drawn at the size it is printed (183 mm wide), so a 7 pt label is 7 pt on the page.
# Text is black; colour is carried by marks only. Each colour has one meaning in every figure:
#   blue / red   low / high risk, value or severity (score and lab quintiles, platinum, PRAD < AVPC < NEPC)
#   navy         a model estimate; an open point is ADT day 0, a filled point ADT day 180
#   five hues    laboratory category (with a second cue: point shape, or the row label)

ALT_WIDTH <- 183                                              # mm, double column
ALT_PT <- c(text = 7, small = 6, tag = 8)                     # points
ALT_INK <- "#1A1A1A"; ALT_MUTED <- "#6B6B6B"; ALT_RULE <- "#D9D9D9"; ALT_BAND <- "#F4F5F7"
ALT_LINE <- .25                                               # mm, axes and ticks
ALT_NAVY <- "#1F3A5F"
ALT_LOW <- "#2F6DB5"; ALT_HIGH <- "#B02A30"; ALT_MID <- "#E0913A"; ALT_NEUTRAL <- "#8A8A8A"
ALT_SUBTYPE <- c(PRAD = ALT_LOW, AVPC = ALT_MID, NEPC = ALT_HIGH)
ALT_LAB <- c("Androgen axis" = "#5E3C99", CBC = "#009E73", LFT = "#E69F00", CMP = "#CC79A7", Vitals = "#0072B2",
  Other = "#8A8A8A")
ALT_LAB_SHAPE <- c("Androgen axis" = 23, CBC = 21, LFT = 22, CMP = 24, Vitals = 25, Other = 21)
ALT_SEQUENTIAL <- c("#FFFFFF", "#C9D5E3", "#7F9CBD", ALT_NAVY)

alt_mm <- function(x) grid::unit(x, "mm")
alt_size <- function(role = "small") ALT_PT[[role]] / ggplot2::.pt
alt_gp <- function(role = "text", ...) grid::gpar(fontfamily = FIGURE_FONT, fontsize = ALT_PT[[role]], col = ALT_INK,
  lineheight = 1, ...)

# ---- Text formats -----------------------------------------------------------
# Values that round to zero lose their sign: "0.00", not "-0.00".
alt_fixed <- function(x, digits = 2) sub("^-", "\u2212", sub("^-(0(\\.0+)?)$", "\\1", formatC(x, format = "f", digits = digits)))
alt_ci <- function(est, lo, hi, digits = 2, sep = "\u2013", signed = FALSE) {
  one <- function(x) paste0(ifelse(signed & x > 0 & round(x, digits) != 0, "+", ""), alt_fixed(x, digits))
  ifelse(is.finite(est), ifelse(is.finite(lo) & is.finite(hi), paste0(one(est), " (", one(lo), sep, one(hi), ")"),
    paste0(one(est), " (no CI)")), "n/e")
}
alt_count <- function(x) trimws(format(round(x), big.mark = ",", scientific = FALSE, trim = TRUE))
alt_events <- function(events, n) paste0(alt_count(events), "/", alt_count(n))
alt_minus <- function(x) sub("^-", "\u2212", format(x, trim = TRUE))
# Plotmath source for a P value: two significant figures, powers of ten below 0.001.
alt_p <- function(p, prefix = FALSE) vapply(p, function(x) {
  if (!is.finite(x)) return("''")
  if (x >= .001) value <- paste0("'", formatC(signif(x, 2), format = "fg", digits = 2, flag = "#"), "'") else {
    exponent <- floor(log10(x)); mantissa <- round(x / 10^exponent, 1)
    if (mantissa >= 10) { mantissa <- 1; exponent <- exponent + 1 }
    value <- sprintf("'%.1f \u00d7 10'^'\u2212%d'", mantissa, abs(exponent))
  }
  if (prefix) paste0("italic(P)*' = '*", value) else value
}, character(1), USE.NAMES = FALSE)

# ---- ggplot theme -----------------------------------------------------------
alt_theme <- function() {
  text <- function(role, ...) ggplot2::element_text(family = FIGURE_FONT, size = ALT_PT[[role]], colour = ALT_INK,
    face = "plain", lineheight = 1, ...)
  line <- ggplot2::element_line(colour = ALT_INK, linewidth = ALT_LINE)
  ggplot2::theme_classic(base_size = ALT_PT[["text"]], base_family = FIGURE_FONT) + ggplot2::theme(
    text = text("text"), axis.title = text("text"), axis.text = text("small"),
    axis.line = line, axis.ticks = line, axis.ticks.length = alt_mm(1),
    axis.title.x = text("text", margin = ggplot2::margin(t = 3)),
    axis.title.y = text("text", angle = 90, margin = ggplot2::margin(r = 3)),
    legend.position = "none", plot.title = text("text", hjust = 0, margin = ggplot2::margin(b = 3)),
    plot.background = ggplot2::element_blank(), panel.background = ggplot2::element_blank(),
    plot.margin = ggplot2::margin(2, 2, 1, 1))
}

# ---- Keys -------------------------------------------------------------------
# One horizontal key for a page or a panel; `marks` has label, colour and shape (NA draws a line).
alt_key_grob <- function(marks, W, H = 4, gap = 5, x0 = 0, center = TRUE) {
  label_w <- vapply(marks$label, function(s) grid::convertWidth(grid::grobWidth(
    grid::textGrob(s, gp = alt_gp("small"))), "mm", valueOnly = TRUE), numeric(1))
  w <- 4 + label_w; at <- x0 + cumsum(c(0, head(w + gap, -1)))
  if (center) at <- at + (W - x0 - sum(w) - gap * (length(w) - 1)) / 2
  grobs <- lapply(seq_along(at), function(i) {
    is_line <- is.na(marks$shape[i])
    fill <- if (is.null(marks$fill)) marks$colour[i] else marks$fill[i]
    grid::gList(
      if (is_line) grid::segmentsGrob(alt_mm(at[i]), alt_mm(H / 2), alt_mm(at[i] + 3), alt_mm(H / 2),
        gp = grid::gpar(col = marks$colour[i], lwd = 1.6, lineend = "butt")) else
        grid::pointsGrob(alt_mm(at[i] + 1.7), alt_mm(H / 2), pch = marks$shape[i], size = alt_mm(1.7),
          gp = grid::gpar(col = marks$colour[i], fill = fill, lwd = .8)),
      grid::textGrob(marks$label[i], alt_mm(at[i] + 4), alt_mm(H / 2), hjust = 0, gp = alt_gp("small")))
  })
  grid::gTree(children = do.call(grid::gList, unlist(lapply(grobs, as.list), recursive = FALSE) |>
    Filter(f = grid::is.grob)))
}
ALT_LANDMARK_KEY <- data.frame(label = c("ADT day 0", "ADT day 180"), colour = ALT_NAVY, shape = 21,
  fill = c("white", ALT_NAVY))
alt_lab_key <- function(present) {
  present <- intersect(names(ALT_LAB), present)
  data.frame(label = present, colour = unname(ALT_LAB[present]), shape = unname(ALT_LAB_SHAPE[present]))
}
# Line key inside a panel, stacked from (x, y) given in npc.
alt_inset_key <- function(labels, colours, x = .04, y = .05, step = 3.1) {
  n <- length(labels)
  ggplot2::annotation_custom(grid::gTree(children = do.call(grid::gList, unlist(lapply(seq_len(n), function(i) {
    at <- grid::unit(y, "npc") + alt_mm(step * (n - i) + 1)
    list(grid::segmentsGrob(grid::unit(x, "npc"), at, grid::unit(x, "npc") + alt_mm(3), at,
        gp = grid::gpar(col = colours[i], lwd = 1.8, lineend = "butt")),
      grid::textGrob(labels[i], grid::unit(x, "npc") + alt_mm(4), at, hjust = 0, gp = alt_gp("small")))
  }), recursive = FALSE))))
}

# ---- Forest panel -----------------------------------------------------------
# The one form used for every estimate with an interval. Drawn in millimetres on a W x H canvas, so text columns,
# rows and axes line up across blocks and figures.
#   d       one row per estimate: block, group, label (factors set the order), est, lo, hi, filled, colour,
#           plus the columns named in `text`.
#   axes    one axis, or a list named by block: limits, breaks, labels, log, ref, title.
#   italic  groups set in italics (gene symbols)
#   text    columns to the right of each block's axis: list(column=, head=, width=, parse=)
alt_axis <- function(limits, breaks, title, ref = NULL, log = FALSE, labels = NULL) list(limits = limits,
  breaks = breaks, title = title, ref = ref, log = log, labels = if (is.null(labels)) format(breaks, trim = TRUE) else labels)
ALT_AUC_AXIS <- alt_axis(c(.4, 1), seq(.4, 1, .2), "Mean AUC(t)", ref = .5, labels = c("0.4", "0.6", "0.8", "1.0"))

alt_forest <- function(d, W, H, axes, text, group_w = 0, label_w = 26, block_gap = 4, group_gap = .55,
                       headers = TRUE, block_titles = TRUE, bottom = 7.2,
                       italic = character()) {
  factorise <- function(x) if (is.factor(x)) droplevels(x) else factor(x, unique(x))
  for (column in c("block", "group", "label")) d[[column]] <- factorise(if (is.null(d[[column]])) "" else d[[column]])
  if (is.null(d$filled)) d$filled <- TRUE
  if (is.null(d$colour)) d$colour <- ALT_NAVY
  blocks <- levels(d$block); groups <- levels(d$group)
  # By position from here on: a panel without blocks has one block named "".
  per_block <- function(x, shared) unname(if (shared) rep(list(x), length(blocks)) else x[blocks])
  axes <- per_block(axes, !is.null(axes$limits)); text <- per_block(text, !is.null(text[[1]]$column))
  if (anyDuplicated(d[c("block", "group", "label")])) stop("alt_forest: repeated block/group/label row")
  rows <- unique(d[c("group", "label")]); rows <- rows[order(rows$group, rows$label), ]
  top <- 3.6 * block_titles + 3.6 * headers + .6
  slots <- seq_len(nrow(rows)) - 1 + group_gap * (as.integer(rows$group) - 1)
  pitch <- (H - top - bottom) / (max(slots) + 1)
  if (pitch < 2.5) stop(sprintf("alt_forest: rows are %.1f mm apart; give the panel more height", pitch))
  rows$y <- H - top - (slots + .5) * pitch
  d$y <- rows$y[match(paste(d$group, d$label, sep = "\r"), paste(rows$group, rows$label, sep = "\r"))]
  left <- group_w + label_w; block_w <- (W - 1 - left - block_gap * (length(blocks) - 1)) / length(blocks)
  p <- ggplot2::ggplot() + ggplot2::coord_cartesian(xlim = c(0, W), ylim = c(0, H), expand = FALSE, clip = "off") +
    ggplot2::theme_void() + ggplot2::theme(plot.margin = ggplot2::margin(0, 0, 0, 0))
  put <- function(x, y, label, hjust = 0, role = "small", parse = FALSE, vjust = .5, colour = ALT_INK, face = "plain")
    ggplot2::annotate("text", x = x, y = y, label = label, hjust = hjust, vjust = vjust, size = alt_size(role),
      family = FIGURE_FONT, colour = colour, parse = parse, lineheight = .95, fontface = face)
  seg <- function(x, y, xend, yend, colour = ALT_INK, width = ALT_LINE, linetype = 1)
    ggplot2::annotate("segment", x = x, y = y, xend = xend, yend = yend, colour = colour, linewidth = width,
      linetype = linetype)
  # Alternate groups (or rows, without groups) carry a faint band that ties the text columns to their marks.
  bands <- if (length(groups) > 1L) do.call(rbind, lapply(groups[seq_along(groups) %% 2 == 1], function(g) {
    y <- rows$y[rows$group == g]; data.frame(lo = min(y) - pitch * (.5 + group_gap / 2.4), hi = max(y) + pitch * (.5 + group_gap / 2.4))
  })) else { y <- rows$y[seq_len(nrow(rows)) %% 2 == 1]; data.frame(lo = y - pitch / 2, hi = y + pitch / 2) }
  bands$hi <- pmin(bands$hi, H - top + .3)
  p <- p + ggplot2::annotate("rect", xmin = 0, xmax = W, ymin = bands$lo, ymax = bands$hi, fill = ALT_BAND)
  p <- p + put(group_w + 1, rows$y, as.character(rows$label), role = "text")
  if (group_w > 0) for (g in groups) {
    y <- rows$y[rows$group == g]
    p <- p + put(1, mean(range(y)), g, role = "text", face = if (g %in% italic) "italic" else "plain")
  }
  for (j in seq_along(blocks)) {
    b <- blocks[j]; ax <- axes[[j]]; columns <- text[[j]]; here <- d[d$block == b, ]
    x0 <- left + (j - 1) * (block_w + block_gap); text_w <- sum(vapply(columns, `[[`, numeric(1), "width"))
    plot_w <- block_w - text_w - 1.5
    scale <- if (ax$log) log else identity
    x_of <- function(v) x0 + (scale(v) - scale(ax$limits[1])) / diff(scale(ax$limits)) * plot_w
    floor_y <- bottom - .4; ceiling_y <- H - top
    if (block_titles) p <- p + put(x0, H - 1.6, b, role = "text", face = "bold")
    if (!is.null(ax$ref)) p <- p + seg(x_of(ax$ref), floor_y, x_of(ax$ref), ceiling_y, ALT_MUTED, .2, "22")
    p <- p + seg(x0, floor_y, x0 + plot_w, floor_y) + seg(x_of(ax$breaks), floor_y, x_of(ax$breaks), floor_y - .9) +
      put(x_of(ax$breaks), floor_y - 2.2, ax$labels, hjust = .5) +
      put(x0 + plot_w / 2, floor_y - 5.2, ax$title, hjust = .5, role = "text")
    drawn <- here[is.finite(here$est), ]
    if (any(drawn$est < ax$limits[1] | drawn$est > ax$limits[2])) stop("alt_forest: an estimate falls outside the axis of ", b)
    # An interval that leaves the axis is cut at its edge and ends in an arrow; the printed interval is complete.
    interval <- drawn[is.finite(drawn$lo) & is.finite(drawn$hi), ]
    if (nrow(interval)) {
      lo <- pmax(interval$lo, ax$limits[1]); hi <- pmin(interval$hi, ax$limits[2])
      p <- p + ggplot2::annotate("segment", x = x_of(lo), xend = x_of(hi), y = interval$y, yend = interval$y,
        colour = interval$colour, linewidth = .4)
      arrow <- function(at, from, to) ggplot2::annotate("segment", x = from, xend = to, y = at, yend = at,
        colour = interval$colour[match(at, interval$y)], linewidth = .4, arrow = grid::arrow(length = alt_mm(1), type = "closed"))
      cut <- interval$y[interval$lo < ax$limits[1]]; if (length(cut)) p <- p + arrow(cut, x0 + 1, x0)
      cut <- interval$y[interval$hi > ax$limits[2]]; if (length(cut)) p <- p + arrow(cut, x0 + plot_w - 1, x0 + plot_w)
    }
    if (nrow(drawn)) p <- p + ggplot2::annotate("point", x = x_of(drawn$est), y = drawn$y, shape = 21, size = 1.45,
      stroke = .45, colour = drawn$colour, fill = ifelse(drawn$filled, drawn$colour, "white"))
    at <- x0 + plot_w + 1.5
    for (column in columns) {
      if (headers) p <- p + put(at + column$width, H - top + 1.9, column$head, hjust = 1, parse = isTRUE(column$parse_head), colour = ALT_MUTED)
      value <- here[[column$column]]
      if (isTRUE(column$parse)) {
        # alt_p() strings. Plotmath sits at a height that depends on the graphics device, so the exponent is
        # drawn as its own text: 5 pt, raised, with the mantissa ending where it starts (Arial advance widths).
        exponent <- ifelse(grepl("^", value, fixed = TRUE), gsub("^.*\\^'|'$", "", value), "")
        value <- gsub("'", "", sub("\\^.*$", "", value))
        shift <- ifelse(nzchar(exponent), (.584 + .556 * (nchar(exponent) - 1)) * 5 * 25.4 / 72 + .1, 0)
        raised <- nzchar(exponent)
        if (any(raised)) p <- p + ggplot2::annotate("text", x = at + column$width, y = here$y[raised] + .75, label = exponent[raised],
          hjust = 1, vjust = .5, size = 5 / ggplot2::.pt, family = FIGURE_FONT, colour = ALT_INK)
      } else shift <- 0
      p <- p + put(at + column$width - shift, here$y, value, hjust = 1)
      at <- at + column$width
    }
  }
  p
}

# ---- Lollipops --------------------------------------------------------------
# Ranked features of one model at one landmark: the row label names the feature, colour its laboratory category.
alt_lollipop <- function(d, value, xlab, title = NULL, ref = 0, log = FALSE, limits = NULL, breaks = ggplot2::waiver(),
                         colour = ALT_LAB[d$category], shape = ALT_LAB_SHAPE[d$category], labels = ggplot2::waiver()) {
  d$row <- factor(seq_len(nrow(d)), rev(seq_len(nrow(d)))); d$x <- d[[value]]
  p <- ggplot2::ggplot(d, ggplot2::aes(x = x, y = row)) +
    ggplot2::geom_vline(xintercept = ref, colour = ALT_MUTED, linewidth = .2) +
    ggplot2::geom_segment(ggplot2::aes(xend = ref, yend = row), colour = colour, linewidth = .5) +
    ggplot2::geom_point(shape = shape, fill = colour, colour = colour, size = 1.6, stroke = .2) +
    ggplot2::scale_y_discrete(labels = stats::setNames(as.character(d$label), as.character(d$row))) +
    ggplot2::labs(x = xlab, y = NULL, title = title) + alt_theme() +
    ggplot2::theme(axis.line.y = ggplot2::element_blank(), axis.ticks.y = ggplot2::element_blank())
  p + if (log) ggplot2::scale_x_log10(limits = limits, breaks = breaks, labels = labels) else
    ggplot2::scale_x_continuous(limits = limits, breaks = breaks, labels = labels,
      expand = ggplot2::expansion(mult = c(if (ref == 0 && all(d$x >= 0)) 0 else .04, .05)))
}

# ---- Kaplan-Meier -----------------------------------------------------------
# `d` has stratum, time (days), survival, lower, upper; `groups` maps strata to labels and colours.
alt_km <- function(d, groups, ylab, ylim, breaks, p_value = NULL, xlab = "Years from ADT day 180") {
  d <- d[order(d$stratum, d$time), ]; d$years <- d$time / 365.25
  # The band follows the steps of the curve.
  band <- do.call(rbind, lapply(split(d, d$stratum), function(s) { n <- nrow(s); if (n < 2L) return(s)
    out <- s[rep(seq_len(n), each = 2)[-1], ]; out[c("lower", "upper")] <- s[rep(seq_len(n), each = 2)[-(2 * n)], c("lower", "upper")]; out }))
  band$lower <- pmax(band$lower, ylim[1]); band$upper <- pmax(band$upper, ylim[1])
  if (any(d$survival < ylim[1])) stop("alt_km: a curve falls below the axis")
  colours <- stats::setNames(groups$colour, groups$stratum)
  p <- ggplot2::ggplot(d, ggplot2::aes(x = years, group = stratum)) +
    ggplot2::geom_ribbon(data = band, ggplot2::aes(ymin = lower, ymax = upper, fill = stratum), alpha = .16) +
    ggplot2::geom_step(ggplot2::aes(y = survival, colour = stratum), linewidth = .55) +
    ggplot2::scale_colour_manual(values = colours) + ggplot2::scale_fill_manual(values = colours) +
    ggplot2::scale_x_continuous(breaks = seq(0, 10, 2), expand = ggplot2::expansion(mult = c(0, .02))) +
    ggplot2::scale_y_continuous(breaks = breaks, labels = function(x) paste0(round(100 * x, 1), "%"),
      expand = ggplot2::expansion(mult = c(0, .02))) +
    ggplot2::coord_cartesian(xlim = c(0, 10), ylim = ylim) + ggplot2::labs(x = xlab, y = ylab) + alt_theme()
  if (nrow(groups) > 1L) p <- p + alt_inset_key(groups$label, groups$colour)
  if (!is.null(p_value)) p <- p + ggplot2::annotation_custom(grid::textGrob(parse(text = paste0("'Log-rank '*", alt_p(p_value, TRUE))),
    x = grid::unit(.04, "npc"), y = grid::unit(.05, "npc") + alt_mm(3.1 * nrow(groups) + 1), hjust = 0, gp = alt_gp("small")))
  p
}

# ---- Page -------------------------------------------------------------------
# Panels are placed in millimetres from the top left. `tag` and `title` sit above the panel in a 4.5 mm strip.
alt_panel <- function(plot, x, y, w, h, tag = NULL, title = NULL) list(plot = plot, x = x, y = y, w = w, h = h,
  tag = tag, title = title)
ALT_HEAD <- 4.5
# Laid over a page drawn from an export marked synthetic.
alt_synthetic_mark <- function(height) alt_panel(grid::textGrob("SYNTHETIC LAYOUT TEST - NOT RESULTS", rot = 30,
  gp = grid::gpar(fontfamily = FIGURE_FONT, fontsize = 28, col = "#B02A3055")), 0, 0, ALT_WIDTH, height)
alt_gtable <- function(p) if (grid::is.grob(p)) p else ggplot2::ggplotGrob(p)
# Same left-axis and right-margin widths (stacked panels) or heights (side by side).
alt_align <- function(plots, dimension = "widths") {
  g <- lapply(plots, alt_gtable)
  if (length(unique(vapply(g, function(x) length(x[[dimension]]), 1L))) != 1L) stop("alt_align: panels differ in layout")
  shared <- do.call(grid::unit.pmax, lapply(g, `[[`, dimension))
  lapply(g, function(x) { x[[dimension]] <- shared; x })
}
alt_page <- function(height, panels, width = ALT_WIDTH) {
  grobs <- unlist(lapply(panels, function(q) {
    if (q$x < 0 || q$y < 0 || q$x + q$w > width + .01 || q$y + q$h > height + .01)
      stop("alt_page: panel ", q$tag, " leaves the page")
    head <- if (is.null(q$tag) && is.null(q$title)) 0 else ALT_HEAD
    box <- function(y, h) grid::viewport(x = alt_mm(q$x), y = grid::unit(1, "npc") - alt_mm(y), width = alt_mm(q$w),
      height = alt_mm(h), just = c("left", "top"))
    list(
      if (!is.null(q$tag)) grid::textGrob(q$tag, 0, .62, hjust = 0, gp = alt_gp("tag", fontface = "bold"), vp = box(q$y, ALT_HEAD)),
      if (!is.null(q$title)) grid::textGrob(q$title, alt_mm(if (is.null(q$tag)) 0 else 3.6), .62, hjust = 0, gp = alt_gp("text"),
        vp = box(q$y, ALT_HEAD)),
      grid::gTree(children = grid::gList(alt_gtable(q$plot)), vp = box(q$y + head, q$h - head)))
  }), recursive = FALSE)
  structure(list(grob = grid::gTree(children = do.call(grid::gList, Filter(Negate(is.null), grobs))),
    width = width, height = height), class = "alt_page")
}
alt_save_page <- function(page, path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  temporary <- paste0(path, ".tmp")
  figure_pdf_device(temporary, width = page$width / 25.4, height = page$height / 25.4)
  tryCatch(grid::grid.draw(page$grob), finally = grDevices::dev.off())
  if (!file.rename(temporary, path)) stop("Could not write ", path)
  invisible(path)
}
