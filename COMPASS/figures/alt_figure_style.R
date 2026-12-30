# Style of the alternative manuscript figures (alt_figure_run.R): one typeface, a fixed set of text sizes, one colour
# map and one page grid, all at final print size. Nothing here changes the standard figures.
#
# Every page is ALT_WIDTH wide and at most ALT_PAGE_MAX high: the text area of a letter-size Word page with 0.5 in side
# and 1 in top and bottom margins (7.5 x 9 in). Placed there at 100%, text prints at the sizes below. Text roles:
#   tag 10.5 bold panel letters
#   text 8.5 bold panel, block and strip titles, axis titles
#   key 8         numeric tick labels and keys
#   row 7.5       names in place of numbers on a vertical axis: rows, features and groups of rows
#   category 7    names in place of numbers under a horizontal axis, with their counts; names written across a plot
#   small 7.5     values, counts and column heads (5.5 pt exponents)
# Every panel with more than one colour or shape has its own key, except Figure 3a,b and 3c,d, which
# share one key per pair, and Figure 5f-h, where the ticks name the groups.
# The colours are those of Figure 1 (read from the drawing commands of its PDF) and keep the meaning they have there:
#   ink        text, axes and model estimates; an open point is ADT day 0, a filled point ADT day 180
#   blue       platinum treatment; the lighter blue is the lower-score group, the darker the higher
#   indigo     AVPC and NEPC, and the androgen-axis laboratory values; lighter is lower, darker higher
#   slate      a reference: no platinum, a baseline model, not significant, other
#   navy, steel, pale   XGBoost, elastic-net Cox and dynamic DeepHit; without other models, steel is a second comparison
#   pale blue  prostate adenocarcinoma (PRAD)
#   six hues   laboratory category (with a second cue: point shape, or the row label)

ALT_WIDTH <- 190.5; ALT_GAP <- 4; ALT_PAGE_MAX <- 228.6       # mm, page width, space between panels, greatest page height
ALT_COLUMN <- (ALT_WIDTH - ALT_GAP) / 2; ALT_THIRD <- (ALT_WIDTH - 2 * ALT_GAP) / 3   # panel in a row of two and three
ALT_BARS <- 53                                                # mm, height of a row of AUC bars with its letter
ALT_PT <- c(text = 8.5, key = 8, small = 7.5, row = 7.5, category = 7, tag = 10.5); ALT_EXPONENT <- 5.5   # points
ALT_STEP <- 4.7                                               # mm, between lines of a key
ALT_INK <- "#15213A"; ALT_MUTED <- "#5D6880"; ALT_RULE <- "#C9D1DC"; ALT_BAND <- "#EDF2F7"
ALT_LINE <- .5                                                # ggplot linewidth, axes and ticks (about 1 pt)
ALT_THIN <- .2; ALT_CI <- .4; ALT_CURVE <- .55                # reference lines, intervals and stems, curves
ALT_POINT <- 2.1; ALT_DOT <- 2.4                           # estimate with an interval, end of a lollipop
ALT_NAVY <- ALT_INK; ALT_NEUTRAL <- "#9AA6B8"; ALT_STEEL <- "#4377A4"; ALT_ORANGE <- "#D58213"; ALT_PALE <- "#BFD4E6"
ALT_BLUE <- c(low = "#51B9F5", high = "#17699C"); ALT_INDIGO <- c(low = "#7F78DA", high = "#37308F"); ALT_INDIGO_PALE <- "#BDB9EC"
ALT_SUBTYPE <- c(PRAD = ALT_PALE, AVPC = "#5A53C6", NEPC = "#37308F")
ALT_LAB <- c("Androgen axis" = "#5A53C6", CBC = "#2F888F", LFT = "#A42955", CMP = "#F2C690", Vitals = "#1B3361",
  Other = "#9EA4AC")
ALT_LAB_SHAPE <- c("Androgen axis" = 23, CBC = 21, LFT = 22, CMP = 24, Vitals = 25, Other = 21)
ALT_SEQUENTIAL <- c("#FFFFFF", "#DCE7F1", ALT_STEEL, ALT_INK)
# Lower and higher group of an endpoint: blue for platinum, indigo for AVPC and NEPC.
alt_pair <- function(endpoint) unname(if (grepl("^Platinum", endpoint)) ALT_BLUE else ALT_INDIGO)

alt_mm <- function(x) grid::unit(x, "mm")
alt_size <- function(role = "small") ALT_PT[[role]] / ggplot2::.pt
alt_gp <- function(role = "text", ...) grid::gpar(fontfamily = FIGURE_FONT, fontsize = ALT_PT[[role]], col = ALT_INK,
  lineheight = 1, ...)

alt_text_width <- function(s, role = "small", ...) grid::convertWidth(grid::grobWidth(grid::textGrob(s, gp = alt_gp(role, ...))), "mm", valueOnly = TRUE)
# Space (mm) before the first and each later value column of a forest. A column is as wide as its longest entry, and the
# axis takes the rest.
ALT_COLUMN_GAP <- c(first = 1.8, later = 1.3)

# ---- Text formats -----------------------------------------------------------
# Values that round to zero lose their sign: "0.00", not "-0.00".
alt_fixed <- function(x, digits = 2) sub("^-", "\u2212", sub("^-(0(\\.0+)?)$", "\\1", formatC(x, format = "f", digits = digits)))
alt_ci <- function(est, lo, hi, digits = 2, sep = "\u2013", signed = FALSE) {
  one <- function(x) paste0(ifelse(signed & x > 0 & round(x, digits) != 0, "+", ""), alt_fixed(x, digits))
  ifelse(is.finite(est), ifelse(is.finite(lo) & is.finite(hi), paste0(one(est), " (", one(lo), sep, one(hi), ")"),
    paste0(one(est), " (no CI)")), "n/e")
}
# Wilson 95% interval of k/n, for proportions published with their counts.
alt_wilson <- function(k, n, z = stats::qnorm(.975)) {
  p <- k / n; centre <- (p + z^2 / (2 * n)) / (1 + z^2 / n)
  half <- z * sqrt(p * (1 - p) / n + z^2 / (4 * n^2)) / (1 + z^2 / n)
  data.frame(estimate = p, lower = pmax(0, centre - half), upper = pmin(1, centre + half))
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
    value <- sprintf("'%.1f\u00d710'^'\u2212%d'", mantissa, abs(exponent))
  }
  if (prefix) paste0("italic(P)*' = '*", value) else value
}, character(1), USE.NAMES = FALSE)

# ---- ggplot theme -----------------------------------------------------------
alt_theme <- function() {
  text <- function(role, face = "plain", ...) ggplot2::element_text(family = FIGURE_FONT, size = ALT_PT[[role]], colour = ALT_INK,
    face = face, lineheight = 1, ...)
  line <- ggplot2::element_line(colour = ALT_INK, linewidth = ALT_LINE)
  ggplot2::theme_classic(base_size = ALT_PT[["text"]], base_family = FIGURE_FONT) + ggplot2::theme(
    text = text("text"), axis.title = text("text", "bold"), axis.text = text("key"),
    axis.line = line, axis.ticks = line, axis.ticks.length = alt_mm(1),
    axis.title.x = text("text", "bold", margin = ggplot2::margin(t = 3)),
    axis.title.y = text("text", "bold", angle = 90, margin = ggplot2::margin(r = 3)),
    legend.position = "none", plot.title = text("text", "bold", hjust = 0, margin = ggplot2::margin(b = 3)),
    strip.background = ggplot2::element_blank(), strip.text = text("text", "bold", hjust = 0),
    plot.background = ggplot2::element_blank(), panel.background = ggplot2::element_blank(),
    plot.margin = ggplot2::margin(2, 2, 1, 1))
}

# Names of rows in place of a vertical axis.
alt_named_rows <- function(...) ggplot2::theme(axis.line.y = ggplot2::element_blank(), axis.ticks.y = ggplot2::element_blank(),
  axis.text.y = ggplot2::element_text(size = ALT_PT[["row"]], ...))

# ---- Keys -------------------------------------------------------------------
# One horizontal key for a panel; `marks` has label, colour and shape (NA draws a line). Squares stand for bars and
# cells, circles for points. With `parse`, labels are plotmath source. A key wider than W continues on a second line, in
# columns; attribute "height" gives its height in mm.
alt_key_grob <- function(marks, W, gap = 6, role = "key") {
  text <- lapply(marks$label, function(s) if (!isTRUE(marks$parse[1])) s else
    if (grepl("^'[^']*'$", s)) gsub("'", "", s) else parse(text = s))   # plain text sits at the height of its mark
  label_w <- vapply(text, alt_text_width, numeric(1), role = role)
  w <- 5 + label_w; n <- length(w); lines <- if (sum(w) + gap * (n - 1) <= W) 1 else 2
  per_line <- ceiling(n / lines); column <- (seq_len(n) - 1) %% per_line + 1; line <- (seq_len(n) - 1) %/% per_line
  wide <- as.numeric(tapply(w, column, max)); spare <- W - sum(wide) - gap * (per_line - 1)
  if (spare < 0) stop("alt_key_grob: the key does not fit ", W, " mm: ", paste(marks$label, collapse = ", "))
  at <- (spare / 2 + cumsum(c(0, head(wide + gap, -1))))[column]; height <- ALT_STEP * lines
  y <- grid::unit(1, "npc") - alt_mm(ALT_STEP * (line + .5))
  grobs <- lapply(seq_along(at), function(i) {
    is_line <- is.na(marks$shape[i])
    fill <- if (is.null(marks$fill)) marks$colour[i] else marks$fill[i]
    grid::gList(
      if (is_line) grid::segmentsGrob(alt_mm(at[i]), y[i], alt_mm(at[i] + 3.6), y[i],
        gp = grid::gpar(col = marks$colour[i], lwd = 1.6, lineend = "butt")) else
        grid::pointsGrob(alt_mm(at[i] + 2.1), y[i], pch = marks$shape[i], size = alt_mm(2.6),
          gp = grid::gpar(col = marks$colour[i], fill = fill, lwd = .8)),
      grid::textGrob(text[[i]], alt_mm(at[i] + 5), y[i], hjust = 0, gp = alt_gp(role)))
  })
  structure(grid::gTree(children = do.call(grid::gList, unlist(lapply(grobs, as.list), recursive = FALSE) |>
    Filter(f = grid::is.grob))), height = height)
}
# The key as a panel of its own height, with its top at `y`.
alt_key_panel <- function(marks, x, y, w, ...) { key <- alt_key_grob(marks, w, ...); alt_panel(key, x, y, w, attr(key, "height")) }
ALT_DAY_COLOURS <- c("0" = ALT_MUTED, "180" = ALT_NAVY)
# Hazard-ratio and odds-ratio points are circles when the test passes 0.05 and diamonds when it does not.
ALT_TEST_SHAPES <- c(significant = 21, not = 23)
# The same key with the two test shapes after it; `marks` has plain labels. The shapes are grey, or white where grey is a group.
alt_test_key <- function(marks, fill = ALT_NEUTRAL, test = "italic(P)") {
  if (is.null(marks$fill)) marks$fill <- marks$colour
  rbind(data.frame(marks[c("label", "colour", "shape", "fill")], parse = TRUE) |> transform(label = paste0("'", label, "'")),
    data.frame(label = paste0(test, c("*' < 0.05'", "*' \u2265 0.05'")), colour = if (fill == "white") ALT_NAVY else fill,
      shape = unname(ALT_TEST_SHAPES), fill = fill, parse = TRUE))
}
ALT_LANDMARK_KEY <- data.frame(label = c("Day 0", "Day 180"), colour = unname(ALT_DAY_COLOURS), shape = 21,
  fill = c("white", ALT_NAVY))
alt_lab_key <- function(present) {
  present <- intersect(names(ALT_LAB), present)
  data.frame(label = present, colour = unname(ALT_LAB[present]), shape = unname(ALT_LAB_SHAPE[present]))
}
# Line key: one line per label, stacked down from `top` (mm below the top edge) or up from `y` (npc).
alt_line_key <- function(labels, colours, x = grid::unit(.04, "npc"), y = .05, step = ALT_STEP, top = NULL, role = "key") {
  n <- length(labels)
  grid::gTree(children = do.call(grid::gList, unlist(lapply(seq_len(n), function(i) {
    at <- if (is.null(top)) grid::unit(y, "npc") + alt_mm(step * (n - i) + 1) else grid::unit(1, "npc") - alt_mm(top + step * (i - 1))
    list(grid::segmentsGrob(x, at, x + alt_mm(3.6), at, gp = grid::gpar(col = colours[i], lwd = 1.8, lineend = "butt")),
      grid::textGrob(labels[i], x + alt_mm(4.8), at, hjust = 0, gp = alt_gp(role)))
  }), recursive = FALSE)))
}
alt_inset_key <- function(labels, colours, x = .04, ...) ggplot2::annotation_custom(alt_line_key(labels, colours,
  grid::unit(x, "npc"), ...))

# ---- Forest panel -----------------------------------------------------------
# The one form used for every estimate with an interval. Drawn in millimetres on a W x H canvas, so text columns,
# rows and axes line up across blocks and figures.
#   d       one row per estimate: block, group, label (factors set the order), est, lo, hi, filled, colour,
#           significant (a circle, otherwise a diamond; circles without the column),
#           plus the columns named in `text`.
#   axes    one axis, or a list named by block: limits, breaks, labels, log, ref, title.
#   italic  groups set in italics (gene symbols)
#   text    columns to the right of each block's axis, sized to their entries: list(column=, head=, parse=, parse_head=, fit=);
#           `fit` holds entries of another panel that the column must also have room for, so that the two line up
#   group_w, label_w  widths of the group names and row names, both to the left of the axes, level with their rows
#   group_above  height, in rows, of a line for the group name in bold above its rows, not beside them (group_w is then 0)
#   group_face, group_role  face and type size of those names
#   block_titles  block names, on the line of the column heads
#   bars    list(columns=, colours=): bars from the start of the axis, drawn in that order (longest first), for
#           counts that nest; rows then need no estimate
alt_axis <- function(limits, breaks, title, ref = NULL, log = FALSE, labels = NULL) list(limits = limits,
  breaks = breaks, title = title, ref = ref, log = log, labels = if (is.null(labels)) format(breaks, trim = TRUE) else labels)
ALT_AUC_AXIS <- alt_axis(c(.4, 1), seq(.4, 1, .2), "Mean AUC(t)", ref = .5, labels = c("0.4", "0.6", "0.8", "1.0"))

# alt_p() strings in the parts a forest draws. Plotmath sits at a height that depends on the graphics device, so the
# exponent is its own text: smaller, raised, with the mantissa ending where it starts (`shift` mm, Arial advance widths).
alt_p_parts <- function(value) {
  exponent <- ifelse(grepl("^", value, fixed = TRUE), gsub("^.*\\^'|'$", "", value), "")
  list(value = gsub("'", "", sub("\\^.*$", "", value)), exponent = exponent,
    shift = ifelse(nzchar(exponent), (.584 + .556 * (nchar(exponent) - 1)) * ALT_EXPONENT * 25.4 / 72 + .1, 0))
}
alt_forest <- function(d, W, H, axes, text, group_w = 0, label_w = 26, block_gap = 4, group_gap = .55,
                       headers = TRUE, block_titles = TRUE, bottom = 8.9,
                       italic = character(), bars = NULL, group_above = 0, group_face = "bold", group_role = "text") {
  factorise <- function(x) if (is.factor(x)) droplevels(x) else factor(x, unique(x))
  for (column in c("block", "group", "label")) d[[column]] <- factorise(if (is.null(d[[column]])) "" else d[[column]])
  if (is.null(d$filled)) d$filled <- TRUE
  if (is.null(d$colour)) d$colour <- ALT_NAVY
  if (is.null(d$significant)) d$significant <- TRUE
  if (anyNA(d$significant[is.finite(d$est)])) stop("alt_forest: an estimate has no P value to set its shape")
  blocks <- levels(d$block); groups <- levels(d$group)
  # By position from here on: a panel without blocks has one block named "".
  per_block <- function(x, shared) unname(if (shared) rep(list(x), length(blocks)) else x[blocks])
  axes <- per_block(axes, !is.null(axes$limits)); text <- per_block(text, !is.null(text[[1]]$column))
  if (anyDuplicated(d[c("block", "group", "label")])) stop("alt_forest: repeated block/group/label row")
  rows <- unique(d[c("group", "label")]); rows <- rows[order(rows$group, rows$label), ]
  if (block_titles && !headers) stop("alt_forest: block titles share the line of the column heads")
  top <- 5.2 * headers + .8
  slots <- seq_len(nrow(rows)) - 1 + group_gap * (as.integer(rows$group) - 1) + group_above * as.integer(rows$group)
  pitch <- (H - top - bottom) / (max(slots) + 1)
  if (pitch < 3.6) stop(sprintf("alt_forest: rows are %.1f mm apart; give the panel more height", pitch))
  rows$y <- H - top - (slots + .5) * pitch
  d$y <- rows$y[match(paste(d$group, d$label, sep = "\r"), paste(rows$group, rows$label, sep = "\r"))]
  left <- group_w + label_w; block_w <- (W - 1 - left - block_gap * (length(blocks) - 1)) / length(blocks)
  # Widths are taken over all blocks, so that their axes stay the same length.
  widths <- lapply(text, function(columns) vapply(seq_along(columns), function(k) {
    column <- columns[[k]]
    values <- as.character(c(d[[column$column]], column$fit))
    entry <- if (isTRUE(column$parse)) alt_p_parts(values) else list(value = values, shift = 0)
    head <- if (!headers) 0 else alt_text_width(if (isTRUE(column$parse_head)) parse(text = column$head) else column$head)
    max(head, vapply(entry$value, alt_text_width, numeric(1)) + entry$shift) + ALT_COLUMN_GAP[[min(k, 2)]]
  }, numeric(1)))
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
    y <- rows$y[rows$group == g]; data.frame(lo = min(y) - pitch * (.5 + group_gap / 2.4), hi = max(y) + pitch * (.5 + group_above + group_gap / 2.4))
  })) else { y <- rows$y[seq_len(nrow(rows)) %% 2 == 1]; data.frame(lo = y - pitch / 2, hi = y + pitch / 2) }
  bands$hi <- pmin(bands$hi, H - top + .3)
  p <- p + ggplot2::annotate("rect", xmin = 0, xmax = W, ymin = bands$lo, ymax = bands$hi, fill = ALT_BAND)
  # With a colour key, label still determines row order without taking up a text column.
  if (label_w > 0) p <- p + put(left - label_w + 1, rows$y, as.character(rows$label), role = "row")
  if (group_above > 0) for (g in groups)
    p <- p + put(1, max(rows$y[rows$group == g]) + pitch * (.5 + group_above / 2), g, role = group_role, face = group_face)
  if (group_w > 0) for (g in groups) {
    y <- rows$y[rows$group == g]
    p <- p + put(1, mean(range(y)), g, role = "row", face = if (g %in% italic) "italic" else "plain")
  }
  for (j in seq_along(blocks)) {
    b <- blocks[j]; ax <- axes[[j]]; columns <- text[[j]]; here <- d[d$block == b, ]
    x0 <- left + (j - 1) * (block_w + block_gap); plot_w <- block_w - sum(widths[[j]])
    scale <- if (ax$log) log else identity
    x_of <- function(v) x0 + (scale(v) - scale(ax$limits[1])) / diff(scale(ax$limits)) * plot_w
    floor_y <- bottom - .4; ceiling_y <- H - top
    if (block_titles) p <- p + put(x0, H - top + 2.8, b, role = "text", face = "bold")
    if (!is.null(ax$ref)) {
      # The reference line stops at group names written across the plot.
      ends <- if (group_above > 0) vapply(groups, function(g) max(rows$y[rows$group == g]) + pitch * .5, 0) else ceiling_y
      starts <- if (group_above > 0) c(vapply(groups, function(g) min(rows$y[rows$group == g]) - pitch * .5, 0)[-length(groups)], floor_y) else floor_y
      p <- p + seg(x_of(ax$ref), unname(starts), x_of(ax$ref), unname(ends), ALT_MUTED, ALT_THIN, "22")
    }
    p <- p + seg(x0, floor_y, x0 + plot_w, floor_y) + seg(x_of(ax$breaks), floor_y, x_of(ax$breaks), floor_y - .9) +
      put(x_of(ax$breaks), floor_y - 2.5, ax$labels, hjust = .5, role = "key") +
      put(max(x0 + plot_w / 2, alt_text_width(ax$title, "text", fontface = "bold") / 2 + .5), floor_y - 6.8, ax$title, hjust = .5, role = "text", face = "bold")
    if (!is.null(bars)) for (k in seq_along(bars$columns)) { value <- here[[bars$columns[k]]]
      if (any(value < ax$limits[1] | value > ax$limits[2])) stop("alt_forest: a bar leaves the axis of ", b)
      p <- p + ggplot2::annotate("rect", xmin = x0, xmax = x_of(value), ymin = here$y - pitch * .3, ymax = here$y + pitch * .3,
        fill = bars$colours[k]) }
    drawn <- here[is.finite(here$est), ]
    if (any(drawn$est < ax$limits[1] | drawn$est > ax$limits[2])) stop("alt_forest: an estimate falls outside the axis of ", b)
    # An interval that leaves the axis is cut at its edge and ends in an arrow; the printed interval is complete.
    interval <- drawn[is.finite(drawn$lo) & is.finite(drawn$hi), ]
    if (nrow(interval)) {
      lo <- pmax(interval$lo, ax$limits[1]); hi <- pmin(interval$hi, ax$limits[2])
      p <- p + ggplot2::annotate("segment", x = x_of(lo), xend = x_of(hi), y = interval$y, yend = interval$y,
        colour = interval$colour, linewidth = ALT_CI)
      arrow <- function(at, from, to) ggplot2::annotate("segment", x = from, xend = to, y = at, yend = at,
        colour = interval$colour[match(at, interval$y)], linewidth = ALT_CI, arrow = grid::arrow(length = alt_mm(1), type = "closed"))
      cut <- interval$y[interval$lo < ax$limits[1]]; if (length(cut)) p <- p + arrow(cut, x0 + 1, x0)
      cut <- interval$y[interval$hi > ax$limits[2]]; if (length(cut)) p <- p + arrow(cut, x0 + plot_w - 1, x0 + plot_w)
    }
    if (nrow(drawn)) p <- p + ggplot2::annotate("point", x = x_of(drawn$est), y = drawn$y,
      shape = unname(ALT_TEST_SHAPES[ifelse(drawn$significant, "significant", "not")]), size = ALT_POINT,
      stroke = .45, colour = drawn$colour, fill = ifelse(drawn$filled, drawn$colour, "white"))
    at <- x0 + plot_w
    for (k in seq_along(columns)) {
      column <- columns[[k]]; at <- at + widths[[j]][k]
      if (headers) p <- p + put(at, H - top + 2.8, column$head, hjust = 1, parse = isTRUE(column$parse_head), colour = ALT_MUTED)
      value <- here[[column$column]]
      if (isTRUE(column$parse)) {
        entry <- alt_p_parts(value); value <- entry$value; exponent <- entry$exponent; shift <- entry$shift
        raised <- nzchar(exponent)
        if (any(raised)) p <- p + ggplot2::annotate("text", x = at, y = here$y[raised] + 1.2, label = exponent[raised],
          hjust = 1, vjust = .5, size = ALT_EXPONENT / ggplot2::.pt, family = FIGURE_FONT, colour = ALT_INK)
      } else shift <- 0
      p <- p + put(at - shift, here$y, value, hjust = 1)
    }
  }
  p
}

# ---- Model inputs -----------------------------------------------------------
# Names of the summaries of a laboratory test.
ALT_STAT <- c(mean = "Mean", min = "Minimum", max = "Maximum", last = "Last", delta = "Change", n_observations = "No. of tests")

# ---- Kaplan-Meier curves ----------------------------------------------------
# Kaplan-Meier curves in percent. `d` has stratum, time (days), survival, lower, upper; `groups` maps strata to
# labels and colours. The axis ends at a round value below the curves, low enough that the key fits under the
# first 8.5 years of them at the bottom left. `from` sets the start of the axis instead, unless a curve or band goes below it.
alt_km <- function(d, groups, ylab = "Event-free (%)", p_value = NULL, xlab = "Years from ADT day 180",
                   title = NULL, from = NULL) {
  d <- d[order(d$stratum, d$time), ]; d$years <- d$time / 365.25
  d$free <- 100 * d$survival; d$low <- 100 * d$lower; d$high <- 100 * d$upper
  # The band follows the steps of the curve.
  band <- do.call(rbind, lapply(split(d, d$stratum), function(s) { n <- nrow(s); if (n < 2L) return(s)
    out <- s[rep(seq_len(n), each = 2)[-1], ]; out[c("low", "high")] <- s[rep(seq_len(n), each = 2)[-(2 * n)], c("low", "high")]; out }))
  early <- d$years <= 8.5; trough <- function(rows) min(d$low[rows], d$free[rows], 100, na.rm = TRUE)
  breaks <- pretty(c(max(0, min(trough(TRUE), (trough(early) - 44) / .56)), 100), n = 4)
  if (!is.null(from) && trough(TRUE) >= from) breaks <- pretty(c(from, 100), n = 4)
  breaks <- breaks[breaks >= 0 & breaks <= 100]; bottom <- min(breaks)
  colours <- stats::setNames(groups$colour, groups$stratum)
  p <- ggplot2::ggplot(d, ggplot2::aes(x = years, group = stratum)) +
    ggplot2::geom_ribbon(data = band, ggplot2::aes(ymin = low, ymax = high, fill = stratum), alpha = .16) +
    ggplot2::geom_step(ggplot2::aes(y = free, colour = stratum), linewidth = ALT_CURVE) +
    ggplot2::scale_colour_manual(values = colours) + ggplot2::scale_fill_manual(values = colours) +
    ggplot2::scale_x_continuous(breaks = seq(0, 10, 2), expand = ggplot2::expansion(mult = c(0, .02))) +
    ggplot2::scale_y_continuous(breaks = breaks, expand = ggplot2::expansion(mult = c(0, .02))) +
    ggplot2::coord_cartesian(xlim = c(0, 10), ylim = c(bottom, 100)) + ggplot2::labs(x = xlab, y = ylab, title = title) + alt_theme() +
    ggplot2::theme(plot.margin = ggplot2::margin(2, 5, 1, 1))
  lines <- nrow(groups) > 1L
  if (lines) p <- p + alt_inset_key(groups$label, groups$colour)
  if (!is.null(p_value)) p <- p + ggplot2::annotation_custom(grid::textGrob(parse(text = paste0("'Log-rank '*", alt_p(p_value, TRUE))),
    x = grid::unit(.04, "npc"), y = grid::unit(.05, "npc") + alt_mm(1 + ALT_STEP * lines * nrow(groups)), hjust = 0, gp = alt_gp("key")))
  p
}

# An interval over a bar: a white halo keeps the part inside a dark bar visible.
alt_interval <- function(mapping) list(ggplot2::geom_linerange(mapping, colour = "white", linewidth = .85),
  ggplot2::geom_linerange(mapping, colour = ALT_INK, linewidth = ALT_CI))

# ---- Displays by kind of result -----------------------------------------------
# Ranked lollipops start at 1 for hazard ratios and 0 for split gains.
alt_importance_lollipops <- function(d, xlab, title = NULL, ref = 0, log = FALSE, limits = NULL, breaks = ggplot2::waiver(),
                                labels = ggplot2::waiver(), rows = nrow(d)) {
  d <- d[order(-(if (log) abs(log(d$value / ref)) else abs(d$value - ref))), ]; d$row <- seq_len(nrow(d))
  if (rows < nrow(d)) stop("alt_importance_lollipops: ", nrow(d), " features do not fit ", rows, " rows")
  p <- ggplot2::ggplot(d, ggplot2::aes(x = value, y = row, colour = colour)) +
    ggplot2::geom_segment(ggplot2::aes(xend = ref, yend = row), linewidth = ALT_CI) +
    ggplot2::geom_vline(xintercept = ref, colour = ALT_INK, linewidth = ALT_LINE) +
    ggplot2::geom_point(size = ALT_DOT, shape = 16) +
    ggplot2::scale_colour_identity() +
    ggplot2::scale_y_reverse(breaks = d$row, labels = d$label, limits = c(rows + .6, .4), expand = c(0, 0)) +
    ggplot2::labs(x = xlab, y = NULL, title = title) + alt_theme() + alt_named_rows() +
    ggplot2::coord_cartesian(clip = "off")
  p + (if (log) ggplot2::scale_x_log10 else ggplot2::scale_x_continuous)(limits = limits, breaks = breaks, labels = labels,
    expand = if (ref == 0 && !log) ggplot2::expansion(mult = c(0, .05)) else ggplot2::expansion(mult = .025))
}
# Five-year probabilities and vertical confidence intervals, paired by predictor. Under each point: the group, then its
# events and patients on lines of their own, named at the left.
alt_probability_points <- function(d, heads, ylab) {
  ticks <- pretty(c(0, max(d$hi) * 1.55), n = 4); top <- max(ticks)
  ggplot2::ggplot(d, ggplot2::aes(x, est)) +
    ggplot2::geom_errorbar(ggplot2::aes(ymin = lo, ymax = hi, colour = colour), width = .34, linewidth = ALT_CI) +
    ggplot2::geom_point(ggplot2::aes(colour = colour), shape = 16, size = ALT_DOT) +
    ggplot2::geom_text(ggplot2::aes(y = hi, label = alt_fixed(est, 1)), vjust = -.75,
      size = alt_size("small"), family = FIGURE_FONT, colour = ALT_INK) +
    ggplot2::annotate("text", x = heads$x, y = top, label = heads$label, vjust = 1, lineheight = .95,
      size = alt_size("small"), family = FIGURE_FONT, colour = ALT_MUTED) +
    ggplot2::scale_colour_identity() +
    ggplot2::scale_x_continuous(breaks = d$x, labels = paste(d$label, alt_count(d$events), alt_count(d$n), sep = "\n"), expand = ggplot2::expansion(add = .7)) +
    ggplot2::scale_y_continuous(breaks = ticks, expand = ggplot2::expansion(mult = c(.045, 0))) +
    ggplot2::coord_cartesian(ylim = c(0, top), clip = "off") +
    ggplot2::annotation_custom(grid::textGrob("\nEvents\nN", alt_mm(-1), alt_mm(-1), hjust = 1, vjust = 1,
      gp = grid::gpar(fontfamily = FIGURE_FONT, fontsize = ALT_PT[["category"]], col = ALT_MUTED, lineheight = 1.05))) +
    ggplot2::labs(x = NULL, y = ylab) + alt_theme() +
    ggplot2::theme(axis.ticks.x = ggplot2::element_blank(), axis.text.x = ggplot2::element_text(size = ALT_PT[["category"]], lineheight = 1.05),
      axis.title.y = ggplot2::element_text(margin = ggplot2::margin(r = 7)))
}

# Several models for each of several outcomes: one cluster of bars per outcome (`group`), one bar per model (`label`), from 0.5.
# With a `head` column, clusters under one heading sit closer together and the heading is written above them; `tick` replaces
# `group` as the text under a cluster. A bar without an estimate is marked n/e.
alt_auc_clusters <- function(d, title = NULL, ylab = "Mean AUC(t)", floor = .5) {
  k <- nlevels(d$label); d$x <- (as.integer(d$group) - 1) * (k + 1) + as.integer(d$label)
  centres <- (seq_len(nlevels(d$group)) - 1) * (k + 1) + (k + 1) / 2
  headed <- !is.null(d$head); ticks <- if (is.null(d$tick)) levels(d$group) else d$tick[match(levels(d$group), d$group)]
  if (headed) {
    of <- as.integer(d$head)[match(levels(d$group), d$group)]; extra <- (of - 1) * .9
    d$x <- d$x + extra[as.integer(d$group)]; centres <- centres + extra
    heads <- data.frame(x = as.numeric(tapply(centres, of, mean)), label = levels(d$head))
  }
  empty <- d[!is.finite(d$est), ]; d <- d[is.finite(d$est), ]
  p <- ggplot2::ggplot(d, ggplot2::aes(x, est)) +
    ggplot2::geom_rect(ggplot2::aes(xmin = x - .42, xmax = x + .42, ymin = .5, ymax = pmax(est, floor), fill = colour)) +
    alt_interval(ggplot2::aes(ymin = pmax(lo, floor), ymax = hi)) +
    ggplot2::geom_text(ggplot2::aes(y = hi, label = alt_fixed(est, 2)), vjust = -.6, size = alt_size("small"), family = FIGURE_FONT,
      colour = ALT_INK) + ggplot2::scale_fill_identity() +
    (if (floor < .5) ggplot2::geom_hline(yintercept = .5, colour = ALT_MUTED, linewidth = ALT_THIN, linetype = "22")) +
    ggplot2::scale_x_continuous(breaks = centres, labels = ticks, expand = ggplot2::expansion(add = .6)) +
    ggplot2::scale_y_continuous(breaks = seq(floor, 1, .1), labels = function(x) formatC(x, format = "f", digits = 1), expand = c(0, 0)) +
    ggplot2::coord_cartesian(ylim = c(floor, 1), clip = "off") +   # a value above a high interval may pass 1.0
    ggplot2::labs(x = NULL, y = ylab, title = title) + alt_theme() +
    ggplot2::theme(axis.ticks.x = ggplot2::element_blank(), axis.text.x = ggplot2::element_text(size = ALT_PT[["category"]], lineheight = 1.05))
  if (nrow(empty)) p <- p + ggplot2::annotate("text", x = empty$x, y = floor, label = "n/e", vjust = -.6,
    size = alt_size("small"), family = FIGURE_FONT, colour = ALT_MUTED)
  if (headed) p <- p + ggplot2::annotate("text", x = heads$x, y = 1, label = heads$label, vjust = -1.6, size = alt_size("text"),
      family = FIGURE_FONT, colour = ALT_INK, fontface = "bold") + ggplot2::theme(plot.margin = ggplot2::margin(22, 2, 1, 1))
  p
}

# ---- Page -------------------------------------------------------------------
# Panels are placed in millimetres from the top left. Only the panel letter sits above the plot.
alt_panel <- function(plot, x, y, w, h, tag = NULL) list(plot = plot, x = x, y = y, w = w, h = h, tag = tag)
ALT_HEAD <- 5.5
# Rows of panels sit as close as their text allows. A letter shares the line of the plot's title or column heads, so the
# plot starts at the letter (or ALT_DROP mm below it, where only an axis label is beside it). A key starts ALT_KEY_GAP
# below its plot, and the next row ALT_KEY_ROW below the plot.
ALT_DROP <- 1.5; ALT_KEY_GAP <- .3; ALT_KEY_ROW <- ALT_STEP + 2 * ALT_KEY_GAP
alt_letter <- function(tag, x, y, w = 10) alt_panel(grid::nullGrob(), x, y, w, ALT_HEAD, tag)
# Laid over a page drawn from an export marked synthetic.
alt_synthetic_mark <- function(height, width = ALT_WIDTH) alt_panel(grid::textGrob("SYNTHETIC LAYOUT TEST - NOT RESULTS", rot = 30,
  gp = grid::gpar(fontfamily = FIGURE_FONT, fontsize = 28, col = paste0(ALT_ORANGE, "66"))), 0, 0, width, height)
alt_gtable <- function(p) if (grid::is.grob(p)) p else ggplot2::ggplotGrob(p)
# Same left-axis and right-margin widths (stacked panels) or heights (side by side).
alt_align <- function(plots, dimension = "widths") {
  g <- lapply(plots, alt_gtable)
  if (length(unique(vapply(g, function(x) length(x[[dimension]]), 1L))) != 1L) stop("alt_align: panels differ in layout")
  shared <- do.call(grid::unit.pmax, lapply(g, `[[`, dimension))
  lapply(g, function(x) { x[[dimension]] <- shared; x })
}
alt_page <- function(height, panels, width = ALT_WIDTH) {
  if (height > ALT_PAGE_MAX) stop("alt_page: ", height, " mm is higher than a page")
  grobs <- unlist(lapply(panels, function(q) {
    if (q$x < 0 || q$y < 0 || q$x + q$w > width + .01 || q$y + q$h > height + .01)
      stop("alt_page: panel ", q$tag, " leaves the page")
    head <- if (is.null(q$tag)) 0 else ALT_HEAD
    box <- function(y, h) grid::viewport(x = alt_mm(q$x), y = grid::unit(1, "npc") - alt_mm(y), width = alt_mm(q$w),
      height = alt_mm(h), just = c("left", "top"))
    list(
      if (!is.null(q$tag)) grid::textGrob(q$tag, 0, .62, hjust = 0, gp = alt_gp("tag", fontface = "bold"), vp = box(q$y, ALT_HEAD)),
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
