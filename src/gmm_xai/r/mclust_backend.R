#!/usr/bin/env Rscript

fail <- function(message, status = 1L) {
  message(message)
  quit(save = "no", status = status, runLast = FALSE)
}

if (!requireNamespace("mclust", quietly = TRUE)) {
  fail("The R package 'mclust' is required. Run renv::restore() first.")
}
suppressPackageStartupMessages(library(mclust))

args <- commandArgs(trailingOnly = TRUE)

if (length(args) == 1L && identical(args[[1]], "--check")) {
  cat(
    paste0(
      "R ", getRversion(), "; mclust ",
      as.character(utils::packageVersion("mclust")), "\n"
    )
  )
  quit(save = "no", status = 0L, runLast = FALSE)
}

if (length(args) != 8L) {
  fail(
    paste(
      "Usage: mclust_backend.R INPUT SAMPLES COMPONENTS MODELS",
      "SAMPLE_SIZE MAX_COMPONENTS SEED FIXED_COMPONENTS"
    )
  )
}

input_file <- args[[1]]
samples_file <- args[[2]]
components_file <- args[[3]]
models_file <- args[[4]]
sample_size <- suppressWarnings(as.integer(args[[5]]))
max_components <- suppressWarnings(as.integer(args[[6]]))
seed <- suppressWarnings(as.integer(args[[7]]))
fixed_components_arg <- args[[8]]
fixed_components <- if (identical(fixed_components_arg, "auto")) {
  NA_integer_
} else {
  suppressWarnings(as.integer(fixed_components_arg))
}

if (!file.exists(input_file)) fail(paste("Input file does not exist:", input_file))
if (is.na(sample_size) || sample_size < 10L) fail("SAMPLE_SIZE must be at least 10.")
if (is.na(max_components) || max_components < 1L) fail("MAX_COMPONENTS must be positive.")
if (is.na(seed)) fail("SEED must be an integer.")
if (!identical(fixed_components_arg, "auto") &&
    (is.na(fixed_components) || fixed_components < 1L)) {
  fail("FIXED_COMPONENTS must be 'auto' or a positive integer.")
}

data <- utils::read.csv(
  input_file,
  check.names = FALSE,
  stringsAsFactors = FALSE
)

if (!"class_id" %in% names(data)) fail("Input must contain a class_id column.")
if (tail(names(data), 1L) != "class_id") fail("class_id must be the final column.")

feature_names <- setdiff(names(data), "class_id")
if (length(feature_names) < 1L) fail("At least one feature is required.")
if (!all(vapply(data[feature_names], is.numeric, logical(1)))) {
  fail("All explanatory features must be numeric.")
}
if (any(!is.finite(as.matrix(data[feature_names])))) {
  fail("Explanatory features must not contain missing or infinite values.")
}

class_ids <- sort(unique(data$class_id))
all_samples <- list()
all_components <- list()
all_models <- list()

for (class_index in seq_along(class_ids)) {
  class_id <- class_ids[[class_index]]
  class_data <- data[data$class_id == class_id, feature_names, drop = FALSE]
  class_matrix <- as.matrix(class_data)

  if (nrow(class_matrix) < 3L) {
    fail(paste("Class", class_id, "has fewer than three observations."))
  }

  g_max <- min(max_components, nrow(class_matrix) - 1L)
  if (!is.na(fixed_components) && fixed_components > nrow(class_matrix) - 1L) {
    fail(
      paste(
        "FIXED_COMPONENTS exceeds the supported count for class",
        class_id
      )
    )
  }
  component_candidates <- if (is.na(fixed_components)) {
    seq_len(g_max)
  } else {
    fixed_components
  }
  fit_started <- proc.time()[["elapsed"]]
  fit <- tryCatch(
    mclust::Mclust(
      class_matrix,
      G = component_candidates,
      verbose = FALSE
    ),
    error = function(error) {
      fail(paste("mclust failed for class", class_id, ":", conditionMessage(error)))
    }
  )
  fit_seconds <- proc.time()[["elapsed"]] - fit_started

  if (is.null(fit) || is.null(fit$G) || is.null(fit$modelName)) {
    fail(paste("mclust did not select a model for class", class_id))
  }

  finite_bic <- fit$bic[is.finite(fit$bic)]
  if (length(finite_bic) == 0L) {
    fail(paste("No finite BIC value was produced for class", class_id))
  }
  selected_bic <- max(finite_bic)

  simulated <- mclust::sim(
    modelName = fit$modelName,
    parameters = fit$parameters,
    n = sample_size,
    seed = seed + class_index - 1L
  )
  simulated <- as.matrix(simulated)
  if (ncol(simulated) != length(feature_names) + 1L) {
    fail(paste("Unexpected simulated data shape for class", class_id))
  }

  sample_data <- as.data.frame(simulated[, -1L, drop = FALSE], check.names = FALSE)
  names(sample_data) <- feature_names
  sample_data$class_id <- class_id
  sample_data$component <- as.integer(simulated[, 1L])
  all_samples[[class_index]] <- sample_data

  means <- fit$parameters$mean
  if (is.null(dim(means))) means <- matrix(means, ncol = 1L)
  covariance <- fit$parameters$variance$sigma
  if (length(dim(covariance)) == 2L) {
    covariance <- array(covariance, dim = c(nrow(covariance), ncol(covariance), 1L))
  }

  component_rows <- list()
  row_index <- 1L
  for (component in seq_len(fit$G)) {
    for (feature_index in seq_along(feature_names)) {
      component_rows[[row_index]] <- data.frame(
        class_id = class_id,
        component = component,
        weight = fit$parameters$pro[[component]],
        feature = feature_names[[feature_index]],
        mean = means[feature_index, component],
        sd = sqrt(covariance[feature_index, feature_index, component]),
        stringsAsFactors = FALSE,
        check.names = FALSE
      )
      row_index <- row_index + 1L
    }
  }
  all_components[[class_index]] <- do.call(rbind, component_rows)

  all_models[[class_index]] <- data.frame(
    class_id = class_id,
    observations = nrow(class_matrix),
    features = ncol(class_matrix),
    selected_components = fit$G,
    component_mode = if (is.na(fixed_components)) "bic_selected" else "fixed",
    component_candidates = paste(component_candidates, collapse = ";"),
    covariance_model = fit$modelName,
    bic = selected_bic,
    sample_size = sample_size,
    seed = seed + class_index - 1L,
    fit_seconds = fit_seconds,
    r_version = as.character(getRversion()),
    mclust_version = as.character(utils::packageVersion("mclust")),
    stringsAsFactors = FALSE
  )

  cat(
    sprintf(
      "class_id=%s observations=%d components=%d model=%s bic=%.6f seconds=%.3f\n",
      class_id, nrow(class_matrix), fit$G, fit$modelName,
      selected_bic, fit_seconds
    )
  )
}

utils::write.csv(
  do.call(rbind, all_samples),
  samples_file,
  row.names = FALSE,
  quote = TRUE
)
utils::write.csv(
  do.call(rbind, all_components),
  components_file,
  row.names = FALSE,
  quote = TRUE
)
utils::write.csv(
  do.call(rbind, all_models),
  models_file,
  row.names = FALSE,
  quote = TRUE
)
