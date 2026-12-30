# Data for the alternative manuscript figures. The standard render publishes one checksummed table per panel
# (ADT_figures/manuscript_data/<section>/<figure>/plot_data); this stage checks those tables, gives every
# figure the same model, endpoint, landmark and laboratory names, and stores the result. No value is
# recalculated, except units stated on an axis (days to years, 0-1 to percent)
# and the Wilson intervals of Figure 2b, which come from the published class counts.
#
# Supplementary numbers are those of this set: S1 as in the standard set, then one lower than the standard number (S2 is
# the standard S3 with the standard S2 as its first panel). `source` keeps the standard name.
# figure2-figure6 and S1-S9 are the short keys used in code; the published files are fig_<n> and extended_data_fig_<n>.
#
# Three figures also read a notebook export: S6 the two-definition metastatic tables from notebook 04
# (metastatic_transfer_union/), S8 its adjusted hazard ratios (clinical_baselines_detail/), and
# Figure 6 the tested-only and alteration odds ratios from notebook 05_NE_specificity (ne_specificity/).
# Without the last, Figure 6 keeps the standard rows alone; S6 and S8 need theirs.

# One name each for the score and its two clinical comparators, in every figure. The score is that of the transferred
# XGBoost model; "XGBoost" names the model itself where models are compared (Figure 4, S4, S5).
ALT_SCORE <- "COMPASS score"; ALT_GLEASON <- "Gleason score"; ALT_TSG <- "Altered TSGs"
# A label as it reads inside a sentence: first letter lower case, abbreviations kept.
alt_inline <- function(x) paste0(tolower(substr(x, 1, 1)), substring(x, 2))

ALT_MODELS <- c("Cox baseline (age)" = "Age-only Cox", "XGBoost baseline (age)" = "Age-only XGBoost",
  "Elastic-Net Cox" = "Elastic-net Cox", "XGBoost Survival" = "XGBoost", "Dynamic DeepHit" = "Dynamic DeepHit",
  elastic_net_cox = "Elastic-net Cox", xgboost_cox = "XGBoost", dynamic_deephit = "Dynamic DeepHit")
ALT_MODEL_ORDER <- unique(unname(ALT_MODELS))
ALT_ENDPOINTS <- c(platinum = "Platinum", nepc_t1 = "NEPC tier 1", nepc_t1_t2 = "NEPC tiers 1\u20132",
  nepc_t1_t2_t3 = "NEPC tiers 1\u20133", avpc = "AVPC", nepc = "NEPC")
ALT_LANDMARKS <- c("0" = "ADT day 0", "180" = "ADT day 180")

alt_recode <- function(x, map, what) {
  out <- unname(map[as.character(x)])
  if (anyNA(out)) stop("Unknown ", what, ": ", paste(unique(x[is.na(out)]), collapse = ", "))
  out
}
alt_model <- function(x) alt_recode(x, ALT_MODELS, "model")
alt_endpoint <- function(x) alt_recode(x, ALT_ENDPOINTS, "endpoint")
alt_landmark <- function(x) {
  day <- suppressWarnings(as.integer(gsub("[^0-9]", "", as.character(x))))
  alt_recode(day, ALT_LANDMARKS, "landmark")
}
# "WBC (delta missing)" -> "WBC (change, missing)"; "Neutrophils absolute (min)" -> "Neutrophils (min)".
alt_lab_label <- function(x) {
  x <- gsub(" absolute", "", x, fixed = TRUE)
  x <- sub("\\((\\w+) missing\\)", "(\\1, missing)", x)
  x <- sub("(delta", "(change", x, fixed = TRUE)
  sub("(n_observations)", "(no. of tests)", x, fixed = TRUE)
}
# "Lower Hemoglobin" -> "Lower hemoglobin"; acronyms (RBC, PSA) stay.
alt_risk_label <- function(x) {
  x <- gsub(" absolute", "", x, fixed = TRUE)
  gsub("^(Lower|Higher) ([A-Z])(?=[a-z])", "\\1 \\L\\2", x, perl = TRUE)
}
alt_threshold <- function(x) {
  x <- gsub(">=", "\u2265", gsub("<=", "\u2264", x, fixed = TRUE), fixed = TRUE)
  x <- gsub(" abs.", "", x, fixed = TRUE)
  x <- sub("([0-9.]+) %", "\\1%", x)
  sub("([0-9.]+) 10\u00b3", "\\1\u00d710\u00b3", x)
}
alt_need <- function(d, columns, what) {
  missing <- setdiff(columns, names(d))
  if (length(missing)) stop(what, " lacks column(s): ", paste(missing, collapse = ", "))
  if (!nrow(d)) stop(what, " has no rows")
  d
}

# ---- Source tables ----------------------------------------------------------
alt_component <- function(i, suffix = "values") sprintf("plot_data/component_%02d_%s.csv", i, suffix)
ALT_FIGURES <- list(
  figure2 = list(section = "main", source = "02_llm_phenotyping", file = "fig_2",
    tables = c(confusion = alt_component(1), metrics = alt_component(2), composition = alt_component(3),
      platinum = alt_component(4), enrichment = "statistics/enrichment.csv", counts = "statistics/classification_by_class.csv")),
  figure3 = list(section = "main", source = "03_federated_lab_associations", file = "fig_3",
    tables = c(day0 = alt_component(1, "layer_7"), day180 = alt_component(2, "layer_7"), psa_mean = alt_component(3),
      psa_km = alt_component(4), testosterone_mean = alt_component(5), testosterone_km = alt_component(6),
      km_stats = "statistics/source/03_univariate/federated/km/federated_km_quintile_summary__platinum.csv")),
  figure4 = list(section = "main", source = "04_federated_predictions", file = "fig_4",
    tables = c(auc = alt_component(1), en0 = alt_component(2), en180 = alt_component(3), xgb0 = alt_component(4),
      xgb180 = alt_component(5))),
  figure5 = list(section = "main", source = "05_federated_transfer_to_DFCI", file = "fig_5",
    tables = c(auc = alt_component(1), km_platinum = alt_component(2), km_nepc = alt_component(3), km_avpc = alt_component(4),
      hazard = alt_component(5), probability_platinum = alt_component(6), probability_nepc = alt_component(7),
      probability_avpc = alt_component(8), km_stats = "statistics/source/05_transfer_survival/km/transfer_km_summary_no_dfci__platinum.csv",
      gradient = "statistics/source/05_transfer_survival/km/transfer_km_gradient_no_dfci__platinum.csv",
      horizon = "statistics/source/05_transfer_survival/transfer_auc_t_no_dfci__platinum.csv")),
  figure6 = list(section = "main", source = "06_ihc_validation", file = "fig_6",
    tables = c(association = "statistics/shown_figure6_compiled_data.csv", roc = "statistics/shown_roc_points.csv")),
  S1 = list(section = "supplement", source = "S1_cohort_overview", file = "extended_data_fig_1",
    tables = c(selection = alt_component(1), km = alt_component(2), span = alt_component(3, "bins_layer_1"),
      span_summary = alt_component(3, "distribution_summary"), to_adt = alt_component(4, "bins_layer_1"),
      to_adt_summary = alt_component(4, "distribution_summary"), to_platinum = alt_component(5, "bins_layer_1"),
      to_platinum_summary = alt_component(5, "distribution_summary"))),
  S2 = list(section = "supplement", source = "S3_cohort_sensitivity", file = "extended_data_fig_2",
    tables = c(rate = alt_component(1), hazard = alt_component(3)),
    extra = list(source = "S2_llm_metastatic_vs_adt_intent",
      tables = c(agreement = alt_component(1), summary = "statistics/agreement.csv"))),
  S3 = list(section = "supplement", source = "S4_checklist_supplement_platinum", file = "extended_data_fig_3",
    tables = c(auc = alt_component(1),
      items = "statistics/source/04_multivariate/federated/checklist_supplement_items__platinum.csv")),
  S4 = list(section = "supplement", source = "S5_models_with_adjustment_terms", file = "extended_data_fig_4",
    tables = c(auc = alt_component(1), en0 = alt_component(2), en180 = alt_component(3), xgb0 = alt_component(4),
      xgb180 = alt_component(5))),
  S5 = list(section = "supplement", source = "S6_transfer_model_comparison", file = "extended_data_fig_5",
    tables = c(auc = alt_component(1))),
  S6 = list(section = "supplement", source = NA, file = "extended_data_fig_6"),
  S7 = list(section = "supplement", source = "S8_nepc_tier_specificity", file = "extended_data_fig_7",
    tables = c(hazard = alt_component(1), auc = alt_component(2))),
  S8 = list(section = "supplement", source = "S9_clinical_increment_alternate", file = "extended_data_fig_8",
    tables = c(gleason = alt_component(1), tsg = alt_component(2))),
  S9 = list(section = "supplement", source = "S10_score_drivers", file = "extended_data_fig_9",
    tables = c(shap = alt_component(1), gap = alt_component(2))))

# "NA" is text in label columns only where a table says so; UTF-8 throughout.
alt_read <- function(path) utils::read.csv(path, stringsAsFactors = FALSE, check.names = FALSE, encoding = "UTF-8",
  na.strings = c("NA", ""))
alt_md5 <- function(path) unname(tools::md5sum(path))

# Notebook exports: a folder with its own figure_manifest.json, written last.
ALT_EXPORTS <- list(
  S6 = list(root = "metastatic_union_root", figure = "S7_metastatic_transfer_union", notebook = "04_federated_transfer",
    tables = c(auc = "metastatic_mean_auc.csv", hazard = "metastatic_hazard.csv")),
  S8 = list(root = "clinical_detail_root", figure = "S9_clinical_baselines_detail", notebook = "04_federated_transfer",
    tables = c(hazard = "clinical_adjusted_hazard.csv")),
  figure6 = list(root = "ne_specificity_root", figure = "06_ne_specificity", tables = c(specificity = "odds_ratios.csv"),
    notebook = "05_NE_specificity"))

alt_checked_files <- function(figure, root, tables, expected, rerun) {
  path <- file.path(root, tables)
  absent <- !file.exists(path) | !tables %in% names(expected)
  if (any(absent)) stop(figure, ": ", root, " lacks ", paste(tables[absent], collapse = ", "), ". Rerun ", rerun, ".")
  md5 <- alt_md5(path); changed <- md5 != expected[tables]
  if (any(changed)) stop(figure, ": checksum mismatch for ", paste(tables[changed], collapse = ", "))
  data.frame(table = names(tables), path = normalizePath(path), md5 = md5,
    origin = file.path(basename(root), unname(tables)))
}
alt_export_manifest <- function(figure, config) {
  export <- ALT_EXPORTS[[figure]]; if (is.null(export)) return(NULL)
  path <- file.path(config[[export$root]], "figure_manifest.json")
  if (!file.exists(path)) return(NULL)
  manifest <- jsonlite::fromJSON(path)
  if (!identical(manifest$figure, export$figure) || !identical(manifest$status, "complete"))
    stop(figure, ": ", path, " is not a complete ", export$figure, " export")
  manifest
}
alt_source_files <- function(figure, config) {
  spec <- ALT_FIGURES[[figure]]; export <- ALT_EXPORTS[[figure]]; manifest <- alt_export_manifest(figure, config)
  exported <- if (!is.null(manifest)) alt_checked_files(figure, config[[export$root]], export$tables,
    stats::setNames(manifest$files$md5, manifest$files$name), paste("notebook", export$notebook))
  if (is.na(spec$source)) return(exported)
  if (!is.null(export) && is.null(exported)) message(figure, ": drawn without the notebook ", export$notebook, " rows; no export in ",
    config[[export$root]])
  standard <- function(source) {
    root <- file.path(config$source_root, "manuscript_data", spec$section, source$source)
    path <- file.path(root, "manifest.csv")
    if (!file.exists(path)) return(NULL)
    published <- utils::read.csv(path, stringsAsFactors = FALSE)
    alt_checked_files(figure, root, source$tables, stats::setNames(published$md5, published$file),
      "the standard render (run_figure_render.R)")
  }
  files <- standard(spec)
  if (is.null(files)) return(NULL)
  if (!is.null(spec$extra)) {
    extra <- standard(spec$extra)
    if (is.null(extra)) return(NULL)
    files <- rbind(files, extra)
  }
  rbind(files, exported)
}

# ---- Tidy tables, one function per figure -----------------------------------
alt_tidy_auc <- function(d) data.frame(landmark_days = d$landmark_days, endpoint = alt_endpoint(d$endpoint),
  model = alt_model(d$model_family), n = d$n_patients, events = d$n_events, estimate = d$value, lower = d$lo, upper = d$hi)
alt_tidy_test_auc <- function(d) data.frame(landmark = alt_landmark(d$landmark), model = alt_model(d$name),
  estimate = d$value, lower = d$lo, upper = d$hi)
# One row per model input: its laboratory test, the summary of that test ("delta missing" is the missing-value
# indicator of the change) and its laboratory category.
alt_tidy_features <- function(t) {
  one <- function(d, landmark, value) { alt_need(d, c("label", "lab_name", "feature_stat", "category", value), "Feature table")
    data.frame(landmark = ALT_LANDMARKS[[landmark]], label = alt_lab_label(d$label), analyte = alt_lab_label(d$lab_name),
      statistic = alt_recode(sub(" missing$", "", d$feature_stat), ALT_STAT, "feature summary"),
      missing = grepl(" missing$", d$feature_stat), category = d$category, value = d[[value]]) }
  list(elastic_net = rbind(one(t$en0, "0", "hazard_ratio"), one(t$en180, "180", "hazard_ratio")),
    xgboost = rbind(one(t$xgb0, "0", "gain"), one(t$xgb180, "180", "gain")))
}
alt_tidy_km <- function(d) d[c("stratum", "time", "survival", "lower", "upper")]
alt_tidy_volcano <- function(d, landmark) {
  alt_need(d, c("risk_label", "category", "risk_hr", "risk_ci_lower", "risk_ci_upper", "q_value", "y"), "Figure 3 volcano")
  data.frame(landmark = ALT_LANDMARKS[[landmark]], label = alt_risk_label(d$risk_label), lab = d$lab_name,
    category = d$category, hazard_ratio = d$risk_hr, lower = d$risk_ci_lower, upper = d$risk_ci_upper,
    q_value = d$q_value, y = d$y, capped = -log10(d$q_value) > d$y + 1e-9)
}

# AUC(t) of the transferred COMPASS score at each horizon of the grid behind its mean AUC(t) (weeks after the
# landmark, given in days). The published mean must lie within the range of its horizons.
alt_tidy_horizons <- function(horizon, auc, endpoints, figure) {
  h <- alt_need(horizon, c("endpoint", "bundle", "landmark_days", "config", "horizon_days", "auc", "n_cases"), paste(figure, "AUC(t) table"))
  h <- h[h$bundle == "xgboost_federated_model_adt" & h$config == "both" & h$endpoint %in% endpoints, ]
  mean_auc <- auc[auc$model_family == "xgboost_cox" & auc$endpoint %in% endpoints, ]
  span <- stats::aggregate(auc ~ endpoint + landmark_days, h, range)
  at <- match(paste(mean_auc$endpoint, mean_auc$landmark_days), paste(span$endpoint, span$landmark_days))
  if (nrow(mean_auc) != 2L * length(endpoints) || nrow(span) != nrow(mean_auc) || anyNA(at) ||
      any(mean_auc$value < span$auc[at, 1] - 1e-9 | mean_auc$value > span$auc[at, 2] + 1e-9))
    stop(figure, ": the AUC(t) horizons and the mean AUC(t) of Figure 5a come from different runs; rerun run_figure_render.R")
  data.frame(endpoint = alt_endpoint(h$endpoint), landmark_days = h$landmark_days, years = h$horizon_days / 365.25,
    auc = h$auc, cases = h$n_cases)
}
ALT_TIDY <- list(
  figure2 = function(t) {
    # One-vs-rest metrics as counts, so that each has a Wilson interval; they must reproduce the published values.
    k <- alt_need(t$counts, c("class", "TP", "FP", "TN", "FN"), "Figure 2 class counts")
    parts <- list(Accuracy = list(k$TP + k$TN, k$TP + k$FP + k$TN + k$FN), Precision = list(k$TP, k$TP + k$FP),
      Recall = list(k$TP, k$TP + k$FN), Specificity = list(k$TN, k$TN + k$FP))
    metrics <- do.call(rbind, lapply(names(parts), function(m) data.frame(
      class = alt_recode(k$class, c(conventional = "PRAD", avpc = "AVPC", nepc = "NEPC"), "subtype"), metric = m,
      events = parts[[m]][[1]], n = parts[[m]][[2]], alt_wilson(parts[[m]][[1]], parts[[m]][[2]]))))
    published <- t$metrics$value[match(paste(metrics$class, metrics$metric), paste(t$metrics$class, t$metrics$metric))]
    if (nrow(metrics) != nrow(t$metrics) || anyNA(published) || any(abs(published - metrics$estimate) > 1e-9))
      stop("Figure 2: the class counts do not reproduce the published one-vs-rest metrics")
    list(confusion = t$confusion, metrics = metrics,
      composition = data.frame(platinum = t$composition$platinum_status, subtype = t$composition$primary_label,
        n = t$composition$count, fraction = t$composition$frac),
      platinum = data.frame(group = ifelse(grepl("^PRAD", t$platinum$group), "PRAD", "AVPC or NEPC"), events = t$platinum$k,
        n = t$platinum$n, estimate = t$platinum$prop, lower = t$platinum$lo, upper = t$platinum$hi),
      enrichment = t$enrichment)
  },
  figure3 = function(t) {
    stats <- t$km_stats[t$km_stats$scope == "pooled" & t$km_stats$landmark_days == 180, ]
    if (nrow(stats) != 2L || !setequal(stats$lab, c("PSA", "Testosterone"))) stop("Figure 3: expected one pooled day-180 row per lab")
    list(volcano = rbind(alt_tidy_volcano(t$day0, "0"), alt_tidy_volcano(t$day180, "180")),
      trajectory = rbind(cbind(lab = "PSA", t$psa_mean), cbind(lab = "Testosterone", t$testosterone_mean)),
      km = rbind(cbind(lab = "PSA", alt_tidy_km(t$psa_km)), cbind(lab = "Testosterone", alt_tidy_km(t$testosterone_km))),
      km_stats = stats[c("lab", "q_low", "q_high", "n_bottom", "events_bottom", "n_top", "events_top", "logrank_p")])
  },
  figure4 = function(t) c(list(auc = alt_tidy_test_auc(t$auc)), alt_tidy_features(t)),
  figure5 = function(t) {
    endpoints <- c(platinum = "platinum", nepc = "nepc_t1_t2_t3", avpc = "avpc")
    stack <- function(prefix, f) do.call(rbind, lapply(names(endpoints), function(e)
      cbind(endpoint = alt_endpoint(endpoints[[e]]), f(t[[paste0(prefix, e)]]))))
    stats <- t$km_stats[t$km_stats$model_family == "xgboost_cox" & t$km_stats$landmark_days == 180 &
      t$km_stats$view == "score" & t$km_stats$clock == "adt" & t$km_stats$endpoint %in% endpoints, ]
    if (nrow(stats) != 6L) stop("Figure 5: expected two score quintile groups for each of three endpoints")
    stats <- data.frame(endpoint = alt_endpoint(stats$endpoint), stats[c("stratum", "n", "events", "logrank_p")])
    # Five-year probabilities for like-for-like groups: each stratifier splits every patient in two (the score at
    # its median). The Gleason and TSG rows are also in the standard panels and must agree with them.
    lower <- c("low score" = "Lower half", "Gleason \u22647" = "\u22647", "TP53/RB1/PTEN wild-type" = "None")
    upper <- c("high score" = "Upper half", "Gleason \u22658" = "\u22658", "TP53/RB1/PTEN altered" = "\u22651")
    g <- alt_need(t$gradient, c("endpoint", "model_family", "landmark_days", "stratifier", "clock", "horizon_days", "group", "n",
      "events", "event_free", "lo", "hi"), "Figure 5 five-year table")
    g <- g[g$model_family == "xgboost_cox" & g$landmark_days == 180 & g$clock == "sequencing" & g$horizon_days == 1825 &
      g$endpoint %in% endpoints & g$stratifier %in% c("score_half", "gleason_group", "trio_group"), ]
    if (nrow(g) != 18L) stop("Figure 5: expected two groups of three stratifiers for each of three endpoints")
    probability <- data.frame(endpoint = alt_endpoint(g$endpoint), stratifier = g$stratifier,
      group = alt_recode(g$group, c(lower, upper), "five-year group"), tier = ifelse(g$group %in% names(lower), "low", "high"),
      n = g$n, events = g$events, probability = 1 - g$event_free, probability_lo = 1 - g$hi, probability_hi = 1 - g$lo)
    shown <- stack("probability_", function(d) d[d$stratifier != "score_extreme", c("stratifier", "tier", "n", "events", "probability")])
    same <- merge(shown, probability, by = c("endpoint", "stratifier", "tier"))
    if (nrow(same) != nrow(shown) || any(same$n.x != same$n.y | same$events.x != same$events.y) ||
        any(abs(same$probability.x - same$probability.y) > 1e-9))
      stop("Figure 5: the five-year table and the standard panels come from different runs; rerun run_figure_render.R")
    list(auc = alt_tidy_auc(t$auc), horizon = alt_tidy_horizons(t$horizon, t$auc, unique(t$auc$endpoint), "Figure 5"),
      km = stack("km_", alt_tidy_km), km_stats = stats,
      hazard = data.frame(endpoint = alt_endpoint(t$hazard$endpoint), predictor = t$hazard$predictor,
        landmark_days = t$hazard$landmark_days, n = t$hazard$n, events = t$hazard$events, estimate = t$hazard$hazard_ratio,
        lower = t$hazard$ci_lower, upper = t$hazard$ci_upper, p_value = t$hazard$p_value),
      probability = probability)
  },
  figure6 = function(t) {
    if (is.null(t$specificity)) return(list(association = cbind(clock = "adt", t$association), roc = t$roc))
    d <- t$specificity; shown <- d[d$population == "all_scored", ]
    # Panel b is adjusted for the number of other altered genes; older exports are not, and must not carry its caption.
    if (is.null(d$adjusted_for) || any(d$adjusted_for[d$clock == "sequencing"] != "other_altered_genes"))
      stop("Figure 6: the alteration odds ratios are not adjusted for other altered genes; rerun the last section of ",
        "notebook 05_NE_specificity, then alt_final_figure_data_prep.R")
    # The same analysis is in both sources; a difference means they come from different runs of the notebook.
    at <- match(paste(t$association$outcome, t$association$landmark_days), paste(shown$outcome, shown$landmark_days))
    same <- c("n", "events", "odds_ratio", "or_low", "or_high", "p_lrt")
    if (nrow(shown) != nrow(t$association) || anyNA(at) ||
        !isTRUE(all.equal(as.matrix(shown[at, same]), as.matrix(t$association[same]), check.attributes = FALSE, tolerance = 1e-6)))
      stop("Figure 6: the notebook 05_NE_specificity export and the standard figure come from different runs; rerun ",
        "final_figure_data_prep.R and run_figure_render.R (group ihc_validation_v2)")
    # The ROC panels' AUCs are only in the standard figure's table.
    auc <- c("auc", "auc_low", "auc_high"); d[auc] <- NA_real_
    d[match(paste(t$association$outcome, t$association$landmark_days, "all_scored"),
      paste(d$outcome, d$landmark_days, d$population)), auc] <- t$association[auc]
    # NE staining and its result in the bottom and top 20% of scores: who was stained, and who of them was positive.
    row <- function(population) { x <- d[d$population == population & d$outcome == "ne_ihc_positive", ]
      x[match(c(0, 180), x$landmark_days), ] }
    all <- row("all_scored"); stained <- row("ne_tested")
    if (anyNA(stained$landmark_days) || any(all$high_n != stained$high_n | all$low_n != stained$low_n))
      stop("Figure 6: NE-positive counts differ between all scored and NE-stained patients")
    one <- function(group, prefix) data.frame(landmark_days = all$landmark_days, group = group, n = all[[paste0(prefix, "_N")]],
      stained = stained[[paste0(prefix, "_N")]], positive = stained[[paste0(prefix, "_n")]])
    list(association = d, roc = t$roc, staining = rbind(one("Bottom 20%", "low"), one("Top 20%", "high")))
  },
  S1 = function(t) {
    selection <- unique(data.frame(step = t$selection$i, label = gsub("\\s+", " ", t$selection$label), n = t$selection$n))
    selection <- selection[order(selection$step), ]; selection$removed <- c(NA, -diff(selection$n))
    bins <- function(d) d[c("xmin", "xmax", "count")]
    list(selection = selection, km = t$km[c("time", "n.risk", "surv", "lower", "upper")],
      histogram = rbind(cbind(panel = "span", bins(t$span)), cbind(panel = "to_adt", bins(t$to_adt)),
        cbind(panel = "to_platinum", bins(t$to_platinum))),
      summary = rbind(cbind(panel = "span", t$span_summary), cbind(panel = "to_adt", t$to_adt_summary),
        cbind(panel = "to_platinum", t$to_platinum_summary)))
  },
  S2 = function(t) {
    cohort <- function(x) {
      x <- gsub("\\s+", " ", x); x <- sub("Metastatic (ADT intent)", "Metastatic by ADT intent", x, fixed = TRUE)
      x <- sub("Metastatic (LLM)", "Metastatic by LLM", x, fixed = TRUE)
      sub("; no prior castrate", ", no prior castration", x)
    }
    rate <- t$rate[t$rate$available, ]; key <- stats::setNames(cohort(rate$label), rate$cohort)
    list(agreement = t$agreement, summary = t$summary,
      rate = data.frame(cohort = cohort(rate$label), endpoint = alt_endpoint(rate$endpoint), n = rate$n_patients,
        events = rate$n_events),
      hazard = data.frame(cohort = unname(key[t$hazard$cohort]), analyte = alt_risk_label(t$hazard$analyte),
        statistic = t$hazard$feature_stat, n = t$hazard$n_patients_used, events = t$hazard$n_events_used,
        estimate = t$hazard$hazard_ratio_per_sd, lower = t$hazard$ci_lower, upper = t$hazard$ci_upper, q_value = t$hazard$q_value))
  },
  S3 = function(t) list(
    auc = data.frame(landmark = alt_landmark(t$auc$landmark_days), horizon = t$auc$horizon, checklist = t$auc$series,
      n = t$auc$n, events = t$auc$n_cases, estimate = t$auc$auc, lower = t$auc$auc_lower, upper = t$auc$auc_upper),
    items = data.frame(landmark = alt_landmark(t$items$landmark_days), horizon = ifelse(t$items$horizon_days == 365, "1-year", "5-year"),
      checklist = ifelse(t$items$config == "both", "Checklist", "Age-only checklist"), position = t$items$position,
      item = alt_threshold(t$items$display_item), needed = t$items$M, of = t$items$N)),
  S4 = function(t) c(list(auc = alt_tidy_test_auc(t$auc)), alt_tidy_features(t)),
  S5 = function(t) list(auc = alt_tidy_auc(t$auc)),
  # The COMPASS score only. Both tables must count the same patients.
  S6 = function(t) {
    cohort <- function(x) alt_recode(x, c(Full = "All patients", "Metastatic any" = "Metastatic, any time",
      "Metastatic at landmark" = "Metastatic by landmark", "Not metastatic at landmark" = "Not metastatic by landmark"), "metastatic cohort")
    a <- t$auc[t$auc$model_family == "xgboost_cox", ]; h <- t$hazard
    cell <- function(x) paste(x$endpoint, x$landmark_days, x$cohort, x$n, x$events)
    if (!all(cell(h[h$adjusted_for == "none", ]) %in% cell(a)))
      stop("S6: the hazard ratios and the mean AUC(t) table come from different runs; rerun the S7 cells of notebook 04")
    h <- h[h$adjusted_for == "none", ]                                       # the adjusted rows stay in the export, undrawn
    key <- function(x) data.frame(landmark_days = x$landmark_days, endpoint = alt_endpoint(x$endpoint))
    list(auc = cbind(key(a), cohort = cohort(a$cohort), n = a$n, events = a$events, estimate = a$mean_auc, lower = a$lower, upper = a$upper),
      hazard = cbind(key(h), cohort = cohort(h$cohort), n = h$n, events = h$events,
        estimate = h$hazard_ratio, lower = h$lower, upper = h$upper, p_value = h$p_value, p_interaction = h$p_interaction))
  },
  S7 = function(t) {
    outcome <- c(t1_t2_t3 = "Tiers 1\u20133", t2_t3_no_t1 = "Tiers 2\u20133, never tier 1", t3_no_t1_t2 = "Tier 3, never tier 1 or 2")
    one <- function(d) data.frame(outcome = alt_recode(d$outcome, outcome, "tier contrast"), landmark_days = d$landmark_days,
      n = d$n, events = d$events, estimate = d$value, lower = d$lo, upper = d$hi)
    list(hazard = cbind(one(t$hazard), p_value = t$hazard$p_wald), auc = one(t$auc))
  },
  S8 = function(t) {
    one <- function(d, baseline, short) data.frame(baseline = baseline, endpoint = alt_endpoint(d$endpoint), landmark_days = d$landmark_days,
      model = alt_recode(d$model, c(baseline = paste("Age +", baseline), compass = ALT_SCORE, combined = paste("Age +", short, "+", ALT_SCORE)),
        "model"), n = d$n, events = d$events, estimate = d$mean_auc, lower = d$lower, upper = d$upper)
    if (any(grepl("^fewer than [0-9]+ events", c(t$gleason$note, t$tsg$note))))
      warning("S8: the standard source omitted low-event estimates. Rerun the clinical_baselines cell in notebook 04 and refresh standard S9.")
    if (is.null(t$hazard)) stop("S8: no clinical_baselines_detail export; rerun the S9 cell of notebook 04")
    baseline <- function(x) alt_recode(x, c(gleason = ALT_GLEASON, somatic = alt_inline(ALT_TSG)), "analysis set")
    # The hazard ratios are from the same analysis cells as the mean AUC(t) rows.
    cells <- function(d, set, n, events) paste(set, d$endpoint, d$landmark_days, n, events)
    if (!all(cells(t$hazard, t$hazard$analysis_set, t$hazard$n, t$hazard$events) %in%
        c(cells(t$gleason, "gleason", t$gleason$n, t$gleason$events), cells(t$tsg, "somatic", t$tsg$n, t$tsg$events))))
      stop("S8: the detail export and the standard figure come from different runs; rerun the S9 cell of notebook 04, ",
        "then final_figure_data_prep.R and run_figure_render.R")
    list(hazard = data.frame(baseline = baseline(t$hazard$analysis_set), endpoint = alt_endpoint(t$hazard$endpoint),
        landmark_days = t$hazard$landmark_days, n = t$hazard$n, events = t$hazard$events, estimate = t$hazard$hazard_ratio,
        lower = t$hazard$lower, upper = t$hazard$upper, p_value = t$hazard$p_lrt),
      auc = rbind(one(t$gleason, ALT_GLEASON, "Gleason"), one(t$tsg, alt_inline(ALT_TSG), "TSGs")))
  },
  S9 = function(t) list(
    shap = data.frame(endpoint = alt_endpoint(t$shap$endpoint), flagged = t$shap$n_flagged_cases, cases = t$shap$n_cases,
      rank = t$shap$rank, label = t$shap$label, estimate = t$shap$mean_abs_shap),
    gap = data.frame(endpoint = alt_endpoint(t$gap$endpoint), group = t$gap$group, n = t$gap$n_group, row_type = t$gap$row_type,
      label = sub("All other inputs", "Other inputs", sub("Score gap (total)", "Total score gap", t$gap$label, fixed = TRUE), fixed = TRUE), estimate = t$gap$difference,
      lower = t$gap$ci_lo, upper = t$gap$ci_hi, all_cases = sub('.*"All cases ([^"]*)".*', "\\1", t$gap$strip))))

# ---- Prepare and load -------------------------------------------------------
alt_table_dir <- function(figure, config) file.path(config$data_root, ALT_FIGURES[[figure]]$section,
  ALT_FIGURES[[figure]]$file)

alt_prepare_figure <- function(figure, config) {
  files <- alt_source_files(figure, config)
  if (is.null(files)) return(FALSE)
  out <- alt_table_dir(figure, config); manifest <- file.path(out, "source.json")
  # Snapshot only the declared aggregate inputs, so rendering can publish offline.
  files$snapshot <- file.path("statistics", paste0(files$table, ".csv"))
  for (i in seq_len(nrow(files))) manuscript_copy_file(files$path[i], file.path(out, files$snapshot[i]))
  inputs <- stats::setNames(lapply(file.path(out, files$snapshot), alt_read), files$table)
  for (name in names(inputs)) manuscript_aggregate_table(inputs[[name]], name)
  tidy <- ALT_TIDY[[figure]](inputs)
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  unlink(c(manifest, list.files(out, "\\.csv$", full.names = TRUE)))
  for (name in names(tidy)) utils::write.csv(tidy[[name]], file.path(out, paste0(name, ".csv")), row.names = FALSE,
    fileEncoding = "UTF-8")
  metadata <- alt_export_manifest(figure, config)
  tables <- paste0(names(tidy), ".csv")
  # Written last: a folder without it was not finished.
  writeLines(jsonlite::toJSON(list(figure = figure, sources = files, tables = data.frame(file = tables,
    md5 = alt_md5(file.path(out, tables))), n_bootstrap = metadata$n_bootstrap, min_events = metadata$min_events,
    synthetic = isTRUE(metadata$synthetic)), pretty = TRUE, auto_unbox = TRUE, null = "null"), manifest)
  TRUE
}

alt_load_figure <- function(figure, config) {
  out <- alt_table_dir(figure, config); manifest_path <- file.path(out, "source.json")
  if (!file.exists(manifest_path)) return(NULL)
  manifest <- jsonlite::fromJSON(manifest_path)
  if (!identical(alt_md5(file.path(out, manifest$tables$file)), manifest$tables$md5))
    stop(figure, ": the prepared tables were edited; rerun alt_final_figure_data_prep.R")
  current <- alt_md5(manifest$sources$path); moved <- !is.na(current) & current != manifest$sources$md5
  if (any(moved)) stop(figure, ": the standard figure data changed since preparation; rerun alt_final_figure_data_prep.R")
  if (is.null(manifest$sources$snapshot) ||
      !identical(alt_md5(file.path(out, manifest$sources$snapshot)), manifest$sources$md5))
    stop(figure, ": missing or changed manuscript inputs; rerun alt_final_figure_data_prep.R")
  tables <- stats::setNames(lapply(file.path(out, manifest$tables$file), alt_read), sub("\\.csv$", "", manifest$tables$file))
  c(tables, list(manifest = manifest))
}

# Earlier file names of a figure in this set; names that start with S were in the supplement.
ALT_RETIRED <- list(S1 = "S1_cohort_overview",
  S2 = c("S2_cohort_sensitivity", "S2_llm_metastatic_vs_adt_intent", "S3_cohort_sensitivity"),
  S3 = c("S3_checklist_supplement_platinum", "S4_checklist_supplement_platinum"),
  S4 = c("S4_models_with_adjustment_terms", "S5_models_with_adjustment_terms"),
  S5 = c("S5_transfer_model_comparison", "S6_transfer_model_comparison"),
  S6 = c("S6_metastatic_transfer", "S7_metastatic_transfer"), S7 = c("S7_nepc_tier_specificity", "S8_nepc_tier_specificity"),
  S8 = c("S8_clinical_increment_alternate", "S9_clinical_increment_alternate"), S9 = c("S9_score_drivers", "S10_score_drivers"),
  figure2 = "02_llm_phenotyping", figure3 = "03_federated_lab_associations", figure4 = "04_federated_predictions",
  figure5 = c("05_federated_transfer_to_DFCI", "S11_transfer_follow_up_and_quartiles"), figure6 = "06_ihc_validation")
# Move those PDFs and their published data out of the active set, into <root>_data/retired. Nothing is deleted.
alt_retire <- function(figure, config) {
  archive <- file.path(config$data_root, "retired")
  for (name in ALT_RETIRED[[figure]]) {
    section <- if (startsWith(name, "S")) "supplement" else "main"
    old <- file.path(config$fig_root, c(section, file.path("manuscript_data", section)), paste0(name, c(".pdf", "")))
    for (path in old[file.exists(old)]) {
      dir.create(archive, recursive = TRUE, showWarnings = FALSE)
      mark <- alt_md5(if (dir.exists(path)) file.path(path, "manifest.csv") else path)
      to <- file.path(archive, paste0(mark, "_", basename(path)))
      if (dir.exists(to)) to <- tempfile(paste0(basename(to), "_"), archive)   # the same data, archived before
      if (!file.rename(path, to)) stop("Could not archive ", path)
    }
  }
}

# Publish the exact CSVs read by the renderer. Leave machine-specific paths in the cache.
alt_publish_manuscript <- function(figure, config, manifest) {
  spec <- ALT_FIGURES[[figure]]
  pdf <- file.path(spec$section, paste0(spec$file, ".pdf"))
  out <- alt_table_dir(figure, config)
  plots <- manifest$tables$file
  sources <- manifest$sources$snapshot
  files <- c(stats::setNames(file.path(out, plots), file.path("plot_data", plots)),
    stats::setNames(file.path(out, sources), sources), caption.txt = file.path(out, "caption.txt"))
  provenance <- list(figure_set = "alternative", figure_md5 = alt_md5(file.path(config$fig_root, pdf)),
    preparation_signature = alt_md5(file.path(out, "source.json")),
    sources = manifest$sources[c("snapshot", "origin", "md5")],
    n_bootstrap = manifest$n_bootstrap, min_events = manifest$min_events, synthetic = manifest$synthetic,
    source_note = manifest$source_note)
  manuscript_publish_package(list(fig_root = config$fig_root, alternative = TRUE), pdf, files, provenance)
}
