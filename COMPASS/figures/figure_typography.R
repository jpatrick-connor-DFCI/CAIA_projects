# Shared typography for every COMPASS figure writer. Sizes are points and also
# feed the Python survival plots through the same JSON file.
FIGURE_TYPOGRAPHY <- jsonlite::fromJSON(file.path(dirname(tail(Filter(Negate(is.null), lapply(sys.frames(), function(frame) frame$ofile)), 1)[[1]]),
  "..", "..", "survival_common", "figure_typography.json"))
FIGURE_FONT_SIZES <- unlist(FIGURE_TYPOGRAPHY$sizes)
# Full-width manuscript figures share a canvas so identical point sizes remain
# identical when the figures are placed at the same publication width.
FIGURE_MANUSCRIPT_WIDTH <- 10
figure_font_face <- function(role) if(role %in% c("axis_title","strip","title","tag")) "bold" else "plain"

# Resolve before constructing plots so measurement, text and devices agree.
figure_resolve_font <- function(installed=if(requireNamespace("systemfonts",quietly=TRUE))
    systemfonts::system_fonts()$family else character()) {
  candidates <- c(FIGURE_TYPOGRAPHY$family,FIGURE_TYPOGRAPHY$fallback_families)
  available <- candidates[tolower(candidates) %in% tolower(installed)]
  if(length(available)) available[[1]] else "sans"
}
FIGURE_FONT <- figure_resolve_font()

figure_require_font <- local({
  reported <- FALSE
  function() {
    if(!reported && FIGURE_FONT!=FIGURE_TYPOGRAPHY$family)
      message(FIGURE_TYPOGRAPHY$family," is unavailable or could not be verified on this rendering host; using ",
        FIGURE_FONT,". Figure sizes and styling are unchanged. For Arial output, install Arial and ",
        "the systemfonts R package on this host, then restart R.")
    reported <<- TRUE
    invisible(FIGURE_FONT)
  }
})

# Cairo otherwise uses a separate default family for plotmath glyphs, even
# when the surrounding grid text explicitly requests the resolved font.
figure_pdf_device <- function(filename, width=7, height=7, ...) {
  figure_require_font()
  grDevices::cairo_pdf(filename, width=width, height=height, family=FIGURE_FONT,
    symbolfamily=grDevices::cairoSymbolFont(FIGURE_FONT,usePUA=FALSE), ...)
}

figure_text_gpar <- function(role="body", ...) do.call(grid::gpar,
  utils::modifyList(list(fontfamily=FIGURE_FONT,fontsize=unname(FIGURE_FONT_SIZES[[role]]),
    fontface=figure_font_face(role),lineheight=1),list(...)))

figure_font_theme <- function() ggplot2::theme(
  text=ggplot2::element_text(family=FIGURE_FONT,size=FIGURE_FONT_SIZES[["body"]],face="plain",lineheight=1),
  axis.title=ggplot2::element_text(size=FIGURE_FONT_SIZES[["axis_title"]],face="bold"),
  axis.text=ggplot2::element_text(size=FIGURE_FONT_SIZES[["body"]],face="plain"),
  legend.text=ggplot2::element_text(size=FIGURE_FONT_SIZES[["legend"]],face="plain"),
  legend.title=ggplot2::element_text(size=FIGURE_FONT_SIZES[["legend"]],face="plain"),
  strip.text=ggplot2::element_text(size=FIGURE_FONT_SIZES[["strip"]],face="bold"),
  plot.title=ggplot2::element_text(size=FIGURE_FONT_SIZES[["title"]],face="bold"),
  plot.subtitle=ggplot2::element_text(size=FIGURE_FONT_SIZES[["subtitle"]]),
  plot.caption=ggplot2::element_text(size=FIGURE_FONT_SIZES[["caption"]],face="plain"),
  plot.tag=ggplot2::element_text(size=FIGURE_FONT_SIZES[["tag"]],face="bold"))

# Shared display policy for mean AUC(t), including standalone figure writers.
figure_mean_auc_display <- function() {
  mode <- tolower(Sys.getenv("COMPASS_MEAN_AUC_DISPLAY", "ci"))
  if(!mode %in% c("values","ci")) stop("COMPASS_MEAN_AUC_DISPLAY must be values or ci")
  mode
}
figure_mean_auc_ci <- function() identical(figure_mean_auc_display(),"ci")
figure_mean_auc_note <- function() if(figure_mean_auc_ci())
  "Mean AUC(t) error bars show 95% CIs where available; missing CIs are marked unavailable." else
  "Mean AUC(t) values are printed above the bars or points to three decimal places; CIs remain in the source tables where available."

# Since 2026-12-16 the primary elastic-net Cox / XGBoost models are the federated refits without adjustment
# terms at inference (adjustment_terms.PRIMARY; FEDERATED_PRIMARY_ADJUSTMENT in figure_workflow.R). Every
# caption showing them carries this note; supplement names the comparison figure (S5 since 2026-12-16, formerly S10)
# in the caption's own style.
figure_adjustment_terms_note <- function(supplement="Supplementary Figure S5", deephit=FALSE) paste0(
  "The elastic-net Cox and XGBoost models use no adjustment terms at inference: the laboratory observation counts and",
  " missing-value indicators were fitted during federated training and dropped before export, so predictions use the",
  " laboratory features and age alone (the same models keeping these terms are compared in ",supplement,").",
  if(deephit) " The dynamic DeepHit model was not refit without adjustment terms and is used as delivered." else "")

# Callers supply value/lo/hi and preserve their existing grouping/dodge. values=TRUE (vertical bars, ci
# display) also prints each estimate to two decimals above the top of its CI (Figures 4 and 5, 2026-12-16).
figure_mean_auc_layer <- function(position=ggplot2::position_identity(), horizontal=FALSE, width=.22,
    display=figure_mean_auc_display(), values=FALSE) {
  display <- match.arg(display,c("ci","values","unlabelled"))
  if(display=="unlabelled") return(NULL)
  text <- ggplot2::geom_text(
    ggplot2::aes(label=ifelse(is.finite(value),sprintf("%.3f",value),"")),
    position=position,vjust=-.7,size=2.5,show.legend=FALSE,na.rm=TRUE)
  if(display=="values") return(text)
  interval <- if(horizontal) ggplot2::geom_errorbar(
    ggplot2::aes(xmin=lo,xmax=hi),orientation="y",position=position,width=width,linewidth=.5,na.rm=TRUE) else
    ggplot2::geom_errorbar(ggplot2::aes(ymin=lo,ymax=hi),position=position,width=width,linewidth=.5,na.rm=TRUE)
  if(isTRUE(values) && !horizontal) return(list(interval,ggplot2::geom_text(
    ggplot2::aes(y=ifelse(is.finite(hi),hi,value),label=ifelse(!is.finite(value),"",
      ifelse(is.finite(lo) & is.finite(hi),sprintf("%.2f",value),sprintf("%.2f\nCI unavailable",value)))),
    position=position,vjust=-.45,size=2.5,lineheight=.9,show.legend=FALSE,na.rm=TRUE)))
  list(interval,ggplot2::geom_text(
    ggplot2::aes(label=ifelse(is.finite(value) & (!is.finite(lo) | !is.finite(hi)),"CI unavailable","")),
    position=position,vjust=-.7,size=2.5,show.legend=FALSE,na.rm=TRUE))
}

# Aligned horizontal estimates for aggregate validation figures. The numeric
# column is a separate panel so labels never distort the statistical axis.
# `tag` places a bold panel letter at the top left; headers=FALSE drops the
# "Estimate (95% CI)" / "Events/patients" headers above the numeric column.
figure_validation_panel <- function(d, outcomes, estimate, lo, hi, title,
    axis_title, log_scale=FALSE, show_outcomes=TRUE, p_column=NULL, tag=NULL, headers=TRUE) {
  d <- d[order(match(d$outcome,names(outcomes)),d$landmark_days),,drop=FALSE]
  d$landmark <- factor(paste("Day",d$landmark_days),levels=c("Day 0","Day 180"))
  d$y <- (length(outcomes)-match(d$outcome,names(outcomes)))*3 +
    ifelse(d$landmark_days==0,2,1)
  d$value <- d[[estimate]]; d$lo <- d[[lo]]; d$hi <- d[[hi]]
  mean_auc <- identical(estimate,"mean_auc")
  show_ci <- !mean_auc || figure_mean_auc_ci()
  d$label <- vapply(seq_len(nrow(d)),function(i) {
    value <- if(!is.finite(d$value[i])) "Not estimable" else if(!show_ci) sprintf("%.3f",d$value[i]) else
      if(all(is.finite(c(d$lo[i],d$hi[i]))))
        sprintf("%.2f (%.2f–%.2f)",d$value[i],d$lo[i],d$hi[i]) else
        sprintf("%.2f (CI unavailable)",d$value[i])
    counts <- sprintf("%s/%s",format(d$events[i],trim=TRUE,big.mark=","),
      format(d$n[i],trim=TRUE,big.mark=","))
    if(!is.null(p_column)) counts <- paste0(if(is.finite(d[[p_column]][i]))
      paste0("P = ",format.pval(d[[p_column]][i],digits=2,eps=1e-4)) else "P unavailable",
      " · ",counts)
    paste(value,counts,sep="\n")
  },character(1))
  yscale <- function() ggplot2::scale_y_continuous(limits=c(.25,length(outcomes)*3),
    breaks=d$y,labels=if(show_outcomes) ifelse(d$landmark_days==0,
      paste0(unname(outcomes[d$outcome]),"\nDay 0"),"Day 180") else rep("",nrow(d)),
    expand=ggplot2::expansion(0))
  theme <- ggplot2::theme_classic() + figure_font_theme() +
    ggplot2::theme(legend.position="none",axis.ticks.y=ggplot2::element_blank(),
      axis.line.y=ggplot2::element_blank(),plot.margin=ggplot2::margin(8,8,8,8))
  plot <- ggplot2::ggplot(d,ggplot2::aes(value,y,color=landmark,shape=landmark)) +
    ggplot2::geom_hline(yintercept=seq(.5,length(outcomes)*3,by=3),color="grey92",linewidth=.35) +
    ggplot2::geom_vline(xintercept=if(log_scale) 1 else .5,linetype="dashed",color="grey65") +
    (if(mean_auc) figure_mean_auc_layer(horizontal=TRUE,width=.16) else
      ggplot2::geom_errorbar(ggplot2::aes(xmin=lo,xmax=hi),orientation="y",width=.16,linewidth=.6,na.rm=TRUE)) +
    ggplot2::geom_point(size=2.5,na.rm=TRUE) +
    ggplot2::scale_color_manual(values=c(`Day 0`="#B58900",`Day 180`="#0072B2")) +
    ggplot2::scale_shape_manual(values=c(`Day 0`=16,`Day 180`=17)) + yscale() +
    ggplot2::labs(title=title,tag=tag,x=axis_title,y=NULL) + theme
  if(!is.null(tag)) plot <- plot + ggplot2::theme(plot.tag.position="topleft",
    plot.tag=ggplot2::element_text(face="bold",hjust=0,vjust=1))
  plot <- plot + if(log_scale) ggplot2::scale_x_log10(
    limits=range(c(.8,1.25,d$value,d$lo,d$hi),finite=TRUE)*c(.85,1.15)) else
    ggplot2::scale_x_continuous(limits=c(0,1),breaks=seq(0,1,.25),
      expand=ggplot2::expansion(if(mean_auc) c(.08,.08) else c(.02,.02)))
  labels <- ggplot2::ggplot(d,ggplot2::aes(x=0,y=y,label=label)) +
    ggplot2::geom_text(hjust=0,size=10/ggplot2::.pt,lineheight=1.05,family=FIGURE_FONT) +
    yscale() + ggplot2::scale_x_continuous(limits=c(0,1),expand=ggplot2::expansion(0)) +
    ggplot2::labs(title=if(headers) (if(show_ci) "Estimate (95% CI)" else "Estimate"),
      subtitle=if(headers) (if(is.null(p_column)) "Events/patients" else "Wald P · Events/patients"),
      tag=if(!is.null(tag)) " ",x=axis_title,y=NULL) + theme +
    ggplot2::theme(axis.text=ggplot2::element_blank(),axis.ticks=ggplot2::element_blank(),
      axis.line=ggplot2::element_blank(),axis.title.x=ggplot2::element_text(color="white"),
      plot.title=ggplot2::element_text(size=10))
  list(plot=plot,labels=labels,data=d)
}

# footer=FALSE drops the landmark legend line under the panels (a key=TRUE panel carries it instead).
figure_validation_scene <- function(panels,title=NULL,widths,footer=TRUE) {
  grobs <- unlist(lapply(panels,function(p) list(figure_plot_grob(p$plot),figure_plot_grob(p$labels))),recursive=FALSE)
  heights <- do.call(grid::unit.pmax,lapply(grobs,function(g) g$heights))
  for(i in seq_along(grobs)) grobs[[i]]$heights <- heights
  gridExtra::arrangeGrob(grobs=grobs,nrow=1,widths=widths,
    top=if(!is.null(title)) grid::textGrob(title,gp=figure_text_gpar("title")) else NULL,
    bottom=if(footer) grid::textGrob(paste0("●  Day 0       ▲  Day 180     |     Landmarks after ADT initiation; ",
      if(figure_mean_auc_ci()) "bars show 95% CIs" else "HR bars show 95% CIs; mean AUC(t) values label points"),
      gp=figure_text_gpar("legend")) else NULL)
}

# Decluttered variant (Supplementary Figure S8, NEPC tiers, 2026-12-16, matching main Figure 6a): one y label per outcome,
# centred on its day-0/day-180 pair; the text beside the forest is a headed table (estimate (95% CI), optional
# P, Events/N, the last column right-aligned); key=TRUE draws the Day 0 / Day 180 key in the forest's header row,
# so the scene needs no footer. P values read "<0.001" or three decimals, as in Figure 6.
figure_validation_table_panel <- function(d, outcomes, estimate, lo, hi, axis_title, estimate_header,
    log_scale=FALSE, show_outcomes=TRUE, p_column=NULL, tag=NULL, key=FALSE, positions=NULL) {
  d <- d[order(match(d$outcome,names(outcomes)),d$landmark_days),,drop=FALSE]
  d$landmark <- factor(paste("Day",d$landmark_days),levels=c("Day 0","Day 180"))
  base <- (length(outcomes)-match(d$outcome,names(outcomes)))*3
  d$y <- base+ifelse(d$landmark_days==0,2,1)
  d$value <- d[[estimate]]; d$lo <- d[[lo]]; d$hi <- d[[hi]]
  mean_auc <- identical(estimate,"mean_auc")
  show_ci <- !mean_auc || figure_mean_auc_ci()
  # Rows sit at base+2 (day 0) and base+1 (day 180); separators fall midway between groups (base+3); the
  # header row sits just above the first group.
  top <- length(outcomes)*3; header <- top+.2; ylim <- c(.4,top+.65)
  groups <- data.frame(outcome=names(outcomes),y=(length(outcomes)-seq_along(outcomes))*3+1.5)
  yscale <- function() ggplot2::scale_y_continuous(limits=ylim,breaks=groups$y,
    labels=if(show_outcomes) unname(outcomes) else rep("",nrow(groups)),expand=ggplot2::expansion(0))
  # show_ci is a scalar: branch with if(), not ifelse(), which would recycle the first row's text to every row.
  estimate_text <- ifelse(!is.finite(d$value),"Not estimable",if(!show_ci) sprintf("%.3f",d$value) else
    ifelse(is.finite(d$lo) & is.finite(d$hi),sprintf("%.2f (%.2f–%.2f)",d$value,d$lo,d$hi),
      sprintf("%.2f; CI unavailable",d$value)))
  columns <- list(estimate_text)
  names(columns) <- if(show_ci) estimate_header else sub(" \\(95% CI\\)$","",estimate_header)
  if(!is.null(p_column)) columns[["P (Wald)"]] <- ifelse(!is.finite(d[[p_column]]),"—",
    ifelse(d[[p_column]]<.001,"<0.001",sprintf("%.3f",d[[p_column]])))
  columns[["Events/N"]] <- sprintf("%s/%s",format(d$events,trim=TRUE,big.mark=","),format(d$n,trim=TRUE,big.mark=","))
  # The first (estimate) column is left-aligned at its position; later columns are right-aligned at theirs.
  if(is.null(positions)) positions <- c(0,if(!is.null(p_column)) .66,1)
  xlim <- if(log_scale) range(c(.8,1.25,d$value,d$lo,d$hi),finite=TRUE)*c(.85,1.15) else c(0,1)
  at <- function(f) if(log_scale) 10^(log10(xlim[1])+f*diff(log10(xlim))) else xlim[1]+f*diff(xlim)
  theme <- ggplot2::theme_classic() + figure_font_theme() +
    ggplot2::theme(legend.position="none",axis.ticks.y=ggplot2::element_blank(),
      axis.line.y=ggplot2::element_blank(),plot.margin=ggplot2::margin(8,8,8,8))
  plot <- ggplot2::ggplot(d,ggplot2::aes(value,y,color=landmark,shape=landmark)) +
    (if(length(outcomes)>1) ggplot2::geom_hline(yintercept=seq(3,top-3,by=3),color="grey88",linewidth=.35)) +
    # The reference line stops below the header row so it never crosses the key.
    ggplot2::annotate("segment",x=if(log_scale) 1 else .5,xend=if(log_scale) 1 else .5,y=ylim[1],yend=top-.4,
      linetype="dashed",color="grey65") +
    (if(mean_auc) figure_mean_auc_layer(horizontal=TRUE,width=.16) else
      ggplot2::geom_errorbar(ggplot2::aes(xmin=lo,xmax=hi),orientation="y",width=.16,linewidth=.6,na.rm=TRUE)) +
    ggplot2::geom_point(size=2.5,na.rm=TRUE) +
    ggplot2::scale_color_manual(values=c(`Day 0`="#B58900",`Day 180`="#0072B2"),drop=FALSE) +
    ggplot2::scale_shape_manual(values=c(`Day 0`=16,`Day 180`=17),drop=FALSE) + yscale() +
    ggplot2::labs(tag=tag,x=axis_title,y=NULL) + theme
  if(key) {
    # Left-anchored with room for "Day 0" before the second symbol.
    legend_key <- data.frame(landmark=factor(c("Day 0","Day 180"),levels=c("Day 0","Day 180")),
      value=at(c(.04,.46)),text_x=at(c(.09,.51)),y=header)
    plot <- plot + ggplot2::geom_point(data=legend_key,size=2.5) +
      ggplot2::geom_text(data=legend_key,ggplot2::aes(text_x,y,label=landmark),inherit.aes=FALSE,hjust=0,
        color="black",size=FIGURE_FONT_SIZES[["body"]]/ggplot2::.pt,family=FIGURE_FONT)
  }
  if(!is.null(tag)) plot <- plot + ggplot2::theme(plot.tag.position="topleft",
    plot.tag=ggplot2::element_text(face="bold",hjust=0,vjust=1))
  plot <- plot + if(log_scale) ggplot2::scale_x_log10(limits=xlim,
    breaks=function(lim) {b <- 2^(-4:6); b[b>=lim[1] & b<=lim[2]]},labels=function(b) format(b,trim=TRUE,drop0trailing=TRUE)) else
    ggplot2::scale_x_continuous(limits=c(0,1),breaks=seq(0,1,.25),labels=c("0","","0.5","","1"),
      expand=ggplot2::expansion(if(mean_auc) c(.08,.08) else c(.02,.02)))
  hjust <- function(j) if(j==1L) 0 else 1
  cells <- do.call(rbind,lapply(seq_along(columns),function(j)
    data.frame(x=positions[j],y=d$y,label=columns[[j]],hjust=hjust(j))))
  headers <- data.frame(x=positions,y=header,label=names(columns),hjust=vapply(seq_along(columns),hjust,numeric(1)))
  labels <- ggplot2::ggplot(cells,ggplot2::aes(x,y,label=label,hjust=hjust)) +
    ggplot2::geom_text(size=FIGURE_FONT_SIZES[["body"]]/ggplot2::.pt,family=FIGURE_FONT) +
    ggplot2::geom_text(data=headers,fontface="bold",size=FIGURE_FONT_SIZES[["body"]]/ggplot2::.pt,family=FIGURE_FONT) +
    yscale() + ggplot2::scale_x_continuous(limits=c(0,1),expand=ggplot2::expansion(0)) +
    ggplot2::labs(tag=if(!is.null(tag)) " ",x=axis_title,y=NULL) + theme +
    ggplot2::theme(axis.text=ggplot2::element_blank(),axis.ticks=ggplot2::element_blank(),
      axis.line=ggplot2::element_blank(),axis.title.x=ggplot2::element_text(color="white"))
  list(plot=plot,labels=labels,data=d)
}

# Normalize before layout measurement, including plot-specific overrides. Keep
# blank axes, label colors, rotations, margins and deliberate bold annotations.
# options(compass.figure_font_scale=x) scales every role size for one figure (main Figure 6, 2026-12-16);
# the default 1 leaves all other figures unchanged.
figure_font_scale <- function() {
  x <- getOption("compass.figure_font_scale",1)
  if(!is.numeric(x) || length(x)!=1L || !is.finite(x) || x<=0) stop("compass.figure_font_scale must be a positive number")
  x
}
figure_style_plot <- function(p, legend_size=NULL) {
  if(!inherits(p,"ggplot")) return(figure_style_grob(p))
  scale <- figure_font_scale()
  complete <- ggplot2::theme_get() + p$theme
  roles <- c(text="body",plot.title="title",plot.subtitle="subtitle",plot.caption="caption",plot.tag="tag",
    axis.title="axis_title",axis.title.x="axis_title",axis.title.y="axis_title",
    axis.text="body",axis.text.x="body",axis.text.y="body",
    legend.text="legend",legend.title="legend",strip.text="strip",strip.text.x="strip",strip.text.y="strip")
  extra <- names(complete)[vapply(complete,function(x) inherits(x,"element_text"),logical(1))]
  for(field in setdiff(extra,names(roles))) roles[[field]] <- if(startsWith(field,"axis.title")) "axis_title" else
    if(startsWith(field,"strip.text")) "strip" else if(startsWith(field,"legend")) "legend" else "body"
  overrides <- lapply(names(roles),function(field) {
    element <- ggplot2::calc_element(field,complete)
    if(!inherits(element,"element_text")) return(element)
    role <- roles[[field]]
    element$family <- FIGURE_FONT
    element$size <- scale*(if(role == "legend" && !is.null(legend_size)) legend_size else
      unname(FIGURE_FONT_SIZES[[role]]))
    if(field!="plot.subtitle") element$face <- figure_font_face(role)
    element$lineheight <- 1
    element
  })
  p <- p + do.call(ggplot2::theme,stats::setNames(overrides,names(roles)))
  p$layers <- lapply(p$layers,function(layer) {
    if(!any(vapply(c("GeomText","GeomLabel","GeomTextRepel","GeomLabelRepel"),
      function(geom) inherits(layer$geom,geom),logical(1)))) return(layer)
    copy <- ggplot2::ggproto(NULL,layer)
    copy$aes_params$family <- FIGURE_FONT
    # Checklist cards explicitly size their text and spacing together.
    font_size <- layer$figure_font_size
    if(is.null(font_size)) font_size <- FIGURE_FONT_SIZES[["body"]]
    copy$aes_params$size <- scale * font_size / ggplot2::.pt
    if(!is.null(copy$geom_params$size.unit)) copy$geom_params$size.unit <- "mm"
    copy
  })
  p
}

# Nested grid objects (panel letters, footnotes and assembled legends) do not
# inherit ggplot themes. Their role sizes are set at construction; enforce the
# same family throughout the tree without changing measured layout geometry.
figure_style_grob <- function(g) {
  if(!grid::is.grob(g)) return(g)
  if(inherits(g,"text")) {
    if(is.null(g$gp)) g$gp <- figure_text_gpar()
    g$gp$fontfamily <- FIGURE_FONT
  }
  if(length(g$grobs)) g$grobs <- lapply(g$grobs,figure_style_grob)
  if(length(g$children)) g$children <- do.call(grid::gList,lapply(g$children,figure_style_grob))
  g
}

# Shared AUC(t) axis: zero, a marked break, then a linear scale from 0.25.
# Bars stay continuous to zero; figure_plot_grob() draws the break mark.
auc_break_transform <- function() {
  scales::trans_new("esmo_auc_break",
    transform = function(x) ifelse(x < .25, x * .36, x - .16),
    inverse = function(x) ifelse(x < .09, x / .36, x + .16))
}

auc_break_axis <- function(p, upper = 1) {
  suppressMessages(p +
    ggplot2::scale_y_continuous(transform = auc_break_transform(), breaks = seq(0, 1, .25),
      labels = scales::label_number(accuracy = .01), expand = ggplot2::expansion(mult = c(0, 0))) +
    ggplot2::coord_cartesian(ylim = c(0, upper)))
}

# Overlay a white-backed double slash inside the compressed axis segment.
auc_break_mark <- function(g, p, axis="y") {
  built <- ggplot2::ggplot_build(p)
  limits <- built$layout$panel_params[[1]][[paste0(axis,".range")]]
  y <- (auc_break_transform()$transform(.125) - limits[1]) / diff(limits)
  panels <- g$layout[grepl("^panel($|-)", g$layout$name), ]
  panel <- panels[which.min(panels$l), ]
  mark <- if(axis=="x") grid::grobTree(
    grid::rectGrob(x=y,y=0,width=grid::unit(10,"pt"),height=grid::unit(8,"pt"),
      gp=grid::gpar(fill="white",col=NA)),
    grid::segmentsGrob(x0=grid::unit(y,"npc")+grid::unit(c(-4,0),"pt"),
      x1=grid::unit(y,"npc")+grid::unit(c(0,4),"pt"),
      y0=grid::unit(-3,"pt"),y1=grid::unit(3,"pt"),
      gp=grid::gpar(col="black",lwd=1))) else grid::grobTree(
    grid::rectGrob(x = 0, y = y, width = grid::unit(8, "pt"), height = grid::unit(10, "pt"),
      gp = grid::gpar(fill = "white", col = NA)),
    grid::segmentsGrob(x0 = grid::unit(-3, "pt"), x1 = grid::unit(3, "pt"),
      y0 = grid::unit(y, "npc") + grid::unit(c(-4, 0), "pt"),
      y1 = grid::unit(y, "npc") + grid::unit(c(0, 4), "pt"),
      gp = grid::gpar(col = "black", lwd = 1)))
  gtable::gtable_add_grob(g, mark, t = panel$t, b = panel$b, l = panel$l, r = panel$r,
    clip = "off", z = Inf, name = if(axis=="y") "auc-axis-break" else "auc-axis-break-x")
}

auc_break_plot <- function(p, axis="y") {
  scale <- tryCatch(p$scales$get_scales(axis), error = function(e) NULL)
  trans <- if (is.null(scale)) NULL else if (!is.null(scale$transformation)) scale$transformation else scale$trans
  !is.null(trans) && identical(trans$name, "esmo_auc_break")
}

figure_plot_grob <- function(p, legend_size=NULL) {
  figure_require_font()
  # grid measures labels while building the gtable. Base PDF/PostScript devices
  # cannot resolve system fonts, and R otherwise opens one from a null device.
  if(names(grDevices::dev.cur()) %in% c("null device","pdf","postscript")) {
    size <- if(grDevices::dev.cur()==1L) c(7,7) else grDevices::dev.size("in")
    path <- tempfile(fileext=".pdf")
    figure_pdf_device(path,width=size[1],height=size[2])
    on.exit({grDevices::dev.off();unlink(path)},add=TRUE)
  }
  styled <- figure_style_plot(p, legend_size=legend_size)
  g <- ggplot2::ggplotGrob(styled)
  if (auc_break_plot(styled)) g <- auc_break_mark(g, styled)
  if (auc_break_plot(styled,"x")) g <- auc_break_mark(g,styled,"x")
  figure_style_grob(g)
}

# The standalone checklist metrics use base graphics instead of ggplot.
figure_base_par <- function() graphics::par(family=FIGURE_FONT,ps=FIGURE_FONT_SIZES[["body"]],
  cex=1,cex.axis=1,cex.lab=FIGURE_FONT_SIZES[["axis_title"]]/FIGURE_FONT_SIZES[["body"]],
  cex.main=FIGURE_FONT_SIZES[["title"]]/FIGURE_FONT_SIZES[["body"]],font=1,font.axis=1,font.lab=2,font.main=2)
