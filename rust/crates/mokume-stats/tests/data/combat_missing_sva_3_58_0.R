# Regenerate combat_missing_sva_3_58_0.json with Bioconductor sva 3.58.0:
#   Rscript combat_missing_sva_3_58_0.R combat_missing_sva_3_58_0.json
# sva estimates ComBat from the observed cells when the matrix has missing
# values. Every protein keeps at least two observations per batch, the range
# in which sva's missing-data path is defined.
suppressMessages({
  library(sva)
  library(jsonlite)
})
stopifnot(as.character(packageVersion("sva")) == "3.58.0")

simulate <- function(seed, sizes, n_features, missing_rate) {
  set.seed(seed)
  batch <- rep(seq_along(sizes) - 1L, sizes)
  n_batch <- length(sizes)
  base <- rnorm(n_features, 20, 2)
  shift <- matrix(rnorm(n_features * n_batch), n_features)
  scale <- matrix(exp(rnorm(n_features * n_batch, 0, 0.3)), n_features)
  data <- sapply(seq_along(batch), function(n) {
    k <- batch[n] + 1L
    base + shift[, k] + rnorm(n_features) * scale[, k]
  })
  for (g in seq_len(n_features)) {
    for (k in seq_len(n_batch)) {
      samples <- which(batch == k - 1L)
      if (length(samples) <= 2) next
      drop <- samples[runif(length(samples)) < missing_rate]
      data[g, head(drop, length(samples) - 2L)] <- NA
    }
  }
  list(data = data, batch = batch)
}

case <- function(name, sim, mean_only) {
  invisible(capture.output(
    expected <- suppressMessages(ComBat(sim$data, sim$batch, mean.only = mean_only))
  ))
  list(
    name = name, data = unname(sim$data), batch = sim$batch,
    mean_only = mean_only, expected = unname(expected)
  )
}

three <- simulate(1, c(4, 5, 6), 40, 0.25)
# A protein constant within a fully observed batch is returned unchanged.
three$data[1, three$batch == 0] <- 5
two <- simulate(2, c(3, 7), 30, 0.3)
singleton <- simulate(3, c(1, 4, 5), 25, 0.25)

cases <- list(
  case("three_batches", three, FALSE),
  case("three_batches_mean_only", three, TRUE),
  case("two_batches", two, FALSE),
  case("singleton_batch", singleton, FALSE)
)
args <- commandArgs(trailingOnly = TRUE)
write(
  toJSON(cases, auto_unbox = TRUE, digits = I(17), na = "null", matrix = "rowmajor", pretty = TRUE),
  args[[1]]
)
