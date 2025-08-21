---
  title: "Code for sdmTMB on Vilhemsborg"
output: html_document
date: "2025-08-14"
---

```{r setup, include=FALSE}
knitr::opts_chunk$set(echo = TRUE,
                      message = FALSE,
                      warning = FALSE,
                      error = FALSE)
```

## Load packages

```{r loadpackages}
library(ggplot2)
library(dplyr)
library(sdmTMB)
library(sf)
library(ggeffects)
library(visreg)
library(FNN)      # nearest-neighbour distances
```

## Data

```{r loadDatasets}
# Field points with attributes
gpkg_file <- "test_raw_data/COMPLETE_OFF_AP_with_buffer_ID_freq.gpkg"
sf_object <- st_read(gpkg_file)

# Drop geometry for modeling data frame
my_data <- st_drop_geometry(sf_object)

# Prediction grid
grid_sf <- st_read("test_raw_data/OFF_grid_covariables_dist_elev_freq.gpkg")

grid <- as.data.frame(grid_sf) |>
  dplyr::filter(!is.na(x), !is.na(y))

# Basic hygiene
stopifnot(all(c("x","y","density","distance_to_forest","elevation_mean") %in% names(my_data)))
my_data <- my_data |>
  dplyr::filter(is.finite(density), is.finite(x), is.finite(y)) |>
  dplyr::mutate(density = pmax(density, 0))
```

## Prepare covariates

```{r scaling}
# Scale continuous covariates for numerical stability
my_data <- my_data |>
  dplyr::mutate(
    dist_sc = scale(distance_to_forest)[,1],
    elev_sc = scale(elevation_mean)[,1]
  )
```

## Controls & PC priors

```{r control_priors}
# Robust optimizer settings
ctrl_ok <- sdmTMBcontrol(
  eval.max = 10000L, iter.max = 2000L,
  nlminb_loops = 2L, newton_loops = 2L,
  multiphase = TRUE, get_joint_precision = TRUE,
  suppress_nlminb_warnings = TRUE
)

# Data-driven PC prior thresholds (UTM meters)
xy <- as.matrix(my_data[, c("x","y")])
med_nn <- FNN::knnx.dist(xy, xy, k = 2)[,2] |> median(na.rm = TRUE)  # median NN distance (m)

bb <- sf::st_bbox(sf_object)
domain_width <- max(as.numeric(bb$xmax - bb$xmin),
                    as.numeric(bb$ymax - bb$ymin))

R0 <- max(3 * med_nn, 0.05 * domain_width)  # discourage very short ranges (m)
S0 <- 2.0                                     # limit very large spatial SD on link scale

pri_ok <- sdmTMBpriors(
  matern_s = pc_matern(range_gt = R0, sigma_lt = S0)
)

R0; S0
```

## Mesh selection (includes 4 very simple meshes)

```{r mesh_helpers}
# Median NN helper
nn_median <- function(dat, x="x", y="y") {
  xy <- as.matrix(dat[, c(x,y)])
  d <- FNN::knnx.dist(xy, xy, k = 2)[,2]
  median(d, na.rm = TRUE)
}

# Data-driven candidates (moderate)
build_mesh_candidates <- function(dat, x="x", y="y",
                                  cut_mults = c(1.5, 2, 3, 4),
                                  inner_mults = c(3, 4, 6),
                                  outer_mult = 8) {
  med_nn <- nn_median(dat, x, y)
  cand <- expand.grid(
    cutoff = pmax(1e-6, med_nn * cut_mults),
    inner  = med_nn * cut_mults[1] * inner_mults
  )
  cand <- cand[order(cand$cutoff, cand$inner), ]
  cand$outer <- cand$inner * outer_mult
  cand$label <- sprintf("data_%g_%g", round(cand$cutoff,1), round(cand$inner,1))
  cand
}

# Four intentionally simple (coarse) meshes
simple_mesh_specs <- function(dat, x="x", y="y") {
  med_nn <- nn_median(dat, x, y)
  tibble::tibble(
    cutoff = med_nn * c(4, 6, 8, 10),
    inner  = med_nn * c(8, 12, 16, 20),
    outer  = med_nn * c(32, 48, 64, 80),
    label  = c("simple_A","simple_B","simple_C","simple_D")
  )
}

# CV folds
make_spatial_folds <- function(dat, k = 5, seed = 123) {
  set.seed(seed)
  cl <- stats::kmeans(scale(dat[,c("x","y")]), centers = k, nstart = 20)
  cl$cluster
}

make_block_folds <- function(block, k = 5, seed = 123) {
  set.seed(seed)
  u <- sample(unique(block))
  cut <- cut(seq_along(u), breaks = k, labels = FALSE)
  fid <- integer(length(block))
  for (i in seq_along(u)) fid[block == u[i]] <- cut[i]
  fid
}

# Scorer: mean held-out log-lik per obs
score_mesh <- function(mesh, dat, form, fam, use_block_folds = TRUE, kfolds = 5) {
  dat <- dat
  if (!is.null(dat$block) && use_block_folds) {
    dat$fold_id <- make_block_folds(dat$block, kfolds)
  } else {
    dat$fold_id <- make_spatial_folds(dat, kfolds)
  }
  res <- try(sdmTMB_cv(
    formula = form,
    data = dat, mesh = mesh, spatial = "on",
    family = fam, k_folds = kfolds, fold_ids = "fold_id",
    control = ctrl_ok
  ), silent = TRUE)
  if (inherits(res, "try-error") || is.null(res)) return(list(score = -Inf, ok = FALSE, err = as.character(res)))
  if (!is.null(res$sum_loglik))  return(list(score = as.numeric(res$sum_loglik) / nrow(dat), ok = TRUE, err = NULL))
  if (!is.null(res$mean_log_score)) return(list(score = as.numeric(res$mean_log_score), ok = TRUE, err = NULL))
  if (!is.null(res$fold_loglik)) return(list(score = mean(res$fold_loglik), ok = TRUE, err = NULL))
  list(score = -Inf, ok = FALSE, err = "Unknown CV score field")
}
```

```{r mesh_search}
# Family for mesh scoring: counts>0 when present, many true zeros
fam_mesh <- delta_truncated_nbinom2(link1 = "logit", link2 = "log")

# Scoring formula: include a key covariate + block effect
my_data$block <- factor(my_data$block)
score_formula <- density ~ s(distance_to_forest, k = 5) + (1 | block)

# Build candidate specs
cand1 <- build_mesh_candidates(my_data)
cand2 <- simple_mesh_specs(my_data)
mesh_specs <- dplyr::bind_rows(cand1, cand2)

# Evaluate candidates
mesh_specs$score <- NA_real_
mesh_specs$ok    <- FALSE
mesh_specs$error <- NA_character_
mesh_list <- vector("list", nrow(mesh_specs))

for (i in seq_len(nrow(mesh_specs))) {
  message("Scoring mesh ", i, "/", nrow(mesh_specs))
  mm <- make_mesh(my_data, c("x","y"),
                  cutoff = mesh_specs$cutoff[i],
                  max.edge = c(mesh_specs$inner[i], mesh_specs$outer[i]))
  mesh_list[[i]] <- mm
  sc <- score_mesh(mm, my_data, score_formula, fam = fam_mesh, use_block_folds = TRUE)
  mesh_specs$score[i] <- sc$score
  mesh_specs$ok[i]    <- sc$ok
  mesh_specs$error[i] <- sc$error
}

# Add vertex counts and rank
mesh_specs$n_vertices <- vapply(mesh_list, function(m) if (is.null(m)) NA_integer_ else m$mesh$n, integer(1))
mesh_specs <- mesh_specs |>
  dplyr::arrange(dplyr::desc(score), n_vertices)

knitr::kable(head(mesh_specs, 12), digits = 3)

# 1% rule: choose coarsest within 1% of best score
best_score <- mesh_specs$score[1]
close_idx  <- which(mesh_specs$score >= best_score - abs(best_score) * 0.01)
if (length(close_idx) > 1) {
  n_vertices <- mesh_specs$n_vertices[close_idx]
  best_i <- close_idx[ which.min(n_vertices) ]
} else {
  best_i <- close_idx[1]
}

best_mesh <- mesh_list[[best_i]]
message("Chosen mesh label: ", mesh_specs$label[best_i],
        "; vertices: ", best_mesh$mesh$n,
        "; score: ", round(mesh_specs$score[best_i], 4))
```

## Fit final model

```{r final_fit}
# Final family
fam_final <- delta_truncated_nbinom2(link1 = "logit", link2 = "log")

m1 <- sdmTMB(
  data = my_data,
  formula = density ~ s(dist_sc, k = 6) + s(elev_sc, k = 6) + (1 | block),
  mesh = best_mesh,
  family = fam_final,
  spatial = "on",
  anisotropy = FALSE,
  control = ctrl_ok,
  priors  = pri_ok
)

m1

# Convergence diagnostics
sanity(m1)

tidy(m1, conf.int = TRUE)

tidy(m1, effects = "ran_pars")
```

## Cross-validation of the final model (grouped by block)

```{r final_cv}
fold_id <- make_block_folds(my_data$block, k = 5)
res_cv <- sdmTMB_cv(
  density ~ s(dist_sc, k = 6) + s(elev_sc, k = 6) + (1 | block),
  data = my_data, mesh = best_mesh, spatial = "on",
  family = fam_final, k_folds = 5, fold_ids = fold_id,
  control = ctrl_ok
)

# Summarize predictive performance
if (!is.null(res_cv$sum_loglik)) {
  cv_score <- as.numeric(res_cv$sum_loglik) / nrow(my_data)
} else if (!is.null(res_cv$mean_log_score)) {
  cv_score <- as.numeric(res_cv$mean_log_score)
} else if (!is.null(res_cv$fold_loglik)) {
  cv_score <- mean(res_cv$fold_loglik)
} else cv_score <- NA_real_

cat("Mean held-out log predictive density:", round(cv_score, 4), "\n")
```

## Residual checks

```{r residuals}
my_data$resids <- residuals(m1)
qqnorm(my_data$resids); qqline(my_data$resids)

ggplot(my_data, aes(x = x, y = y, col = resids)) +
  scale_colour_gradient2() + geom_point(size = 1.2) + coord_fixed() +
  ggtitle("Randomized quantile residuals (spatial plot)")
```

## Predictions on grid

```{r predict}
# Predict delta mean (plug-in) on grid
pred <- predict(m1, newdata = grid, type = "response", se_fit = TRUE)

plot_map <- function(dat, col) {
  ggplot(dat, aes(x, y, fill = {{ col }})) + geom_raster() + coord_fixed()
}

print(plot_map(pred, est) + scale_fill_viridis_c() +
        ggtitle("Predicted sapling density (delta mean)"))

# Approximate 95% CI width (only meaningful if pdHess = TRUE)
pred$ci_width <- 1.96 * 2 * pred$est_se
print(plot_map(pred, ci_width) + scale_fill_viridis_c() +
        ggtitle("Approx. 95% CI width"))

# Spatial random fields if available
if ("omega_s1" %in% names(pred)) print(plot_map(pred, omega_s1) + scale_fill_gradient2() + ggtitle("Spatial field: encounter"))
if ("omega_s2" %in% names(pred)) print(plot_map(pred, omega_s2) + scale_fill_gradient2() + ggtitle("Spatial field: positive"))
```

## Notes

- Mesh chosen via **5-fold block CV** with a light, task-aware formula; selected the **coarsest within 1%** of the best log score.
- Family is `delta_truncated_nbinom2` because positives are **counts > 0** (zero-truncated) and zeros are structural; block included as `(1 | block)`.
- Only trust SEs/intervals/AIC if `sanity(m1)$pdHess` is `TRUE`. If not, simplify (lower `k`, coarser mesh) or strengthen priors (`S0` smaller, `R0` larger).
- If effort per point differs from 5 quadrats, include an offset like `offset(log(n_quadrats))` in the formula.
