# Regenerate the limma B-statistic (lods) oracle:
#   Rscript limma_lods_official.R limma_lods_official.json
# Each case fits lmFit + contrasts.fit + eBayes and records the moderated t
# and the B statistic of every contrast.
suppressMessages({
  library(limma)
  library(jsonlite)
})
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: Rscript limma_lods_official.R output.json")
if (getRversion() != "4.5.3") stop("The pinned reference is R 4.5.3")
if (packageVersion("limma") != "3.66.0") stop("The pinned reference is limma 3.66.0")

# Log2 intensities rounded to 4 decimals so the JSON input is exact.
simulate <- function(seed, design, n_proteins, effects) {
  set.seed(seed)
  base <- runif(n_proteins, 18, 26)
  sd <- runif(n_proteins, 0.1, 0.6)
  coef <- matrix(0, n_proteins, ncol(design))
  for (name in names(effects)) {
    hit <- sample.int(n_proteins, effects[[name]]$n)
    coef[hit, match(name, colnames(design))] <- effects[[name]]$size * sign(rnorm(effects[[name]]$n))
  }
  noise <- matrix(rnorm(n_proteins * nrow(design)), n_proteins) * sd
  round(base + coef %*% t(design) + noise, 4)
}

run_case <- function(name, y, design, contrasts, groups) {
  fit <- contrasts.fit(lmFit(y, design), contrasts)
  fit <- eBayes(fit)
  list(
    name = name,
    matrix = unname(y),
    design = unname(design),
    df_prior = fit$df.prior,
    contrasts = lapply(seq_len(ncol(contrasts)), function(j) list(
      weights = unname(contrasts[, j]),
      group_a = groups[[j]][[1]] - 1L,
      group_b = groups[[j]][[2]] - 1L,
      t = unname(fit$t[, j]),
      lods = unname(fit$lods[, j])
    ))
  )
}

two_groups <- function(n_a, n_b) {
  group <- factor(rep(c("A", "B"), c(n_a, n_b)))
  design <- model.matrix(~ 0 + group)
  list(design = design, contrast = makeContrasts(groupA - groupB, levels = design),
       groups = list(list(seq_len(n_a), n_a + seq_len(n_b))))
}

cases <- list()

# Two groups without missing values: equal residual df.
g <- two_groups(3, 3)
y <- simulate(5, g$design, 300, list(groupB = list(n = 30, size = 1.5)))
cases[[length(cases) + 1L]] <- run_case("two_group_complete", y, g$design, g$contrast, g$groups)

# Two groups with missing cells, at least two values left in each group:
# unequal residual df, so tmixture moves every t onto the largest df.
g <- two_groups(4, 4)
y <- simulate(7, g$design, 300, list(groupB = list(n = 30, size = 1.2)))
set.seed(8)
for (i in seq_len(nrow(y))) {
  for (cols in list(1:4, 5:8)) {
    drop <- sample(c(0L, 0L, 0L, 1L, 2L), 1L)
    if (drop > 0L) y[i, sample(cols, drop)] <- NA
  }
}
cases[[length(cases) + 1L]] <- run_case("two_group_missing", y, g$design, g$contrast, g$groups)

# Identical residuals in every protein: no spread of variances, an infinite
# prior df and limma's limiting B formula.
g <- two_groups(3, 3)
set.seed(9)
residual <- c(-0.3, 0.1, 0.2, 0.25, -0.15, -0.1)
effect <- ifelse(seq_len(200) <= 20, 2, 0)
y <- round(outer(runif(200, 18, 26), rep(1, 6)) + outer(effect, c(0, 0, 0, 1, 1, 1)) +
  outer(rep(1, 200), residual), 4)
cases[[length(cases) + 1L]] <- run_case("two_group_equal_variances", y, g$design, g$contrast, g$groups)

# Three conditions and an unbalanced batch, three contrasts.
condition <- factor(rep(c("A", "B", "C"), each = 4))
batch <- factor(c("b1", "b1", "b1", "b2", "b1", "b2", "b2", "b2", "b1", "b1", "b2", "b2"))
design <- model.matrix(~ 0 + condition + batch)
y <- simulate(11, design, 300, list(conditionB = list(n = 30, size = 1.5), batchb2 = list(n = 100, size = 0.8)))
cm <- makeContrasts(conditionA - conditionB, conditionA - conditionC, conditionB - conditionC, levels = design)
cases[[length(cases) + 1L]] <- run_case("batch_three_conditions", y, design, cm,
  list(list(1:4, 5:8), list(1:4, 9:12), list(5:8, 9:12)))

# Two conditions with a numeric covariate and missing cells.
condition <- factor(rep(c("A", "B"), each = 6))
age <- c(34, 51, 47, 29, 62, 40, 38, 55, 44, 31, 58, 49)
design <- model.matrix(~ 0 + condition + age)
y <- simulate(23, design, 300, list(conditionB = list(n = 30, size = 1.2), age = list(n = 60, size = 0.02)))
set.seed(24)
for (i in seq_len(nrow(y))) {
  drop <- sample(c(0L, 0L, 1L, 2L), 1L)
  if (drop > 0L) y[i, sample(1:12, drop)] <- NA
}
cm <- makeContrasts(conditionA - conditionB, levels = design)
cases[[length(cases) + 1L]] <- run_case("numeric_covariate_missing", y, design, cm,
  list(list(1:6, 7:12)))

write_json(
  list(upstream = "limma 3.66.0, R 4.5.3", cases = cases),
  args[[1]], digits = NA, auto_unbox = TRUE, na = "null"
)
