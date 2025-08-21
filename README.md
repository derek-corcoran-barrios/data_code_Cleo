Code for sdmTMB on Vilhemsborg
================

# Overview

This notebook walks through a **full sdmTMB workflow** for sapling
counts with many zeros:

1.  Load & clean the data
2.  Create scaled covariates
3.  Set sensible optimization controls and **PC priors** for the spatial
    field
4.  Build and **evaluate multiple meshes** with 5-fold **block
    cross‑validation**
5.  Fit the final delta model (encounter + zero‑truncated NB2 for
    positives) with a **block random effect**
6.  Check convergence & diagnostics
7.  Validate with CV and make prediction maps

Throughout, we keep code chunks small and add explanations so you can
reuse pieces in other projects.

## 1) Load packages

We use `sdmTMB` for spatial GLMMs, `sf` for spatial data, `FNN` for fast
nearest-neighbour distances (used to size meshes), and a few tidyverse
tools.

``` r
library(ggplot2)
library(dplyr)
library(sdmTMB)
library(sf)
library(ggeffects)
library(visreg)
library(FNN)      # nearest-neighbour distances for mesh heuristics
```

## 2) Data: read, basic hygiene, and a prediction grid

- We read the survey points (`sf_object`) and drop geometry to get a
  modeling data frame (`my_data`).
- We also read a **grid** with x/y and covariates for predictions.
- Quick hygiene: ensure required columns exist, remove non‑finite
  values, and clip negatives to zero (saplings can’t be negative).

``` r
# Field points with attributes
gpkg_file <- "test_raw_data/COMPLETE_OFF_AP_with_buffer_ID_freq.gpkg"
sf_object <- st_read(gpkg_file)
```

    ## Reading layer `COMPLETE_OFF_AP_with_buffer_ID_freq' from data source 
    ##   `C:\Users\au687614\Documents\data_code_Cleo\test_raw_data\COMPLETE_OFF_AP_with_buffer_ID_freq.gpkg' 
    ##   using driver `GPKG'
    ## Simple feature collection with 1445 features and 25 fields
    ## Geometry type: POINT
    ## Dimension:     XYZ
    ## Bounding box:  xmin: 573166.1 ymin: 6214078 xmax: 574777.1 ymax: 6215000
    ## z_range:       zmin: 0 zmax: 91.92645
    ## Projected CRS: ETRS89 / UTM zone 32N

``` r
# Modeling data frame (no geometry)
my_data <- st_drop_geometry(sf_object)

# Prediction grid (where we will map predictions)
grid_sf <- st_read("test_raw_data/OFF_grid_covariables_dist_elev_freq.gpkg")
```

    ## Reading layer `couche_issue_de_la_jointure' from data source 
    ##   `C:\Users\au687614\Documents\data_code_Cleo\test_raw_data\OFF_grid_covariables_dist_elev_freq.gpkg' 
    ##   using driver `GPKG'
    ## Simple feature collection with 2396 features and 13 fields
    ## Geometry type: MULTIPOLYGON
    ## Dimension:     XY
    ## Bounding box:  xmin: 573058.1 ymin: 6214068 xmax: 574935.3 ymax: 6215078
    ## Projected CRS: ETRS89 / UTM zone 32N

``` r
grid <- as.data.frame(grid_sf) |>
  dplyr::filter(!is.na(x), !is.na(y))

# Basic hygiene
stopifnot(all(c("x","y","density","distance_to_forest","elevation_mean") %in% names(my_data)))
my_data <- my_data |>
  dplyr::filter(is.finite(density), is.finite(x), is.finite(y)) |>
  dplyr::mutate(density = pmax(density, 0))
```

> **Why clip to zero?** If a data logger writes tiny negative noise
> (e.g., −1e‑6), it can break delta models. We enforce non‑negativity.

## 2.1 transform UTMS to km

Convert coordinates to kilometres (do this right after loading data)

``` r
# Convert coordinates to km for both training and grid
you_have_xy <- all(c("x","y") %in% names(my_data)) && all(c("x","y") %in% names(grid))
stopifnot(you_have_xy)


my_data <- my_data |>
dplyr::mutate(x_km = x/1000, y_km = y/1000)


grid <- grid |>
dplyr::mutate(x_km = x/1000, y_km = y/1000)
```

## 3) Prepare covariates (scaling)

Scaling continuous covariates (mean 0, SD 1) makes estimation more
stable and interpretable.

``` r
my_data <- my_data |>
  dplyr::mutate(
    dist_sc = scale(distance_to_forest)[,1],
    elev_sc = scale(elevation_mean)[,1]
  )
```

## 4) Controls & PC priors

### 4.1 Optimizer controls

A few extra loops and higher iteration caps often help the Hessian
converge.

``` r
ctrl_ok <- sdmTMBcontrol(
  eval.max = 10000L, iter.max = 2000L,
  nlminb_loops = 2L, newton_loops = 2L,
  multiphase = TRUE, get_joint_precision = TRUE,
  suppress_nlminb_warnings = TRUE
)
```

### 4.2 PC priors for the spatial field

PC priors gently discourage **over‑wiggly** (too short range) or
**exploding** (too large SD) spatial fields. We set thresholds from the
data’s spacing and extent (UTM kms).

``` r
xy_km <- as.matrix(my_data[, c("x_km","y_km")])
```

we first calculate the median distance between points

``` r
med_nn_km <- FNN::knnx.dist(xy_km, xy_km, k = 2)[,2] |> median(na.rm = TRUE)
```

the median distance in km is 0.0047705

now we calculate the with of the domain in km, this is the max value
between the height and the width of the bbox in kms

``` r
# Domain width in **km** (bbox is in meters)
bb <- sf::st_bbox(sf_object)
domain_width_km <- max(as.numeric(bb$xmax - bb$xmin),
as.numeric(bb$ymax - bb$ymin)) / 1000
```

the domain in kms is 1.61

``` r
R0 <- max(3 * med_nn_km, 0.05 * domain_width_km) # km
S0 <- 2.0


pri_ok <- sdmTMBpriors(
matern_s = pc_matern(range_gt = R0, sigma_lt = S0)
)


R0; S0
```

    ## [1] 0.08054803

    ## [1] 2

> **Interpretation:** `range_gt = R0` says we rarely expect correlation
> to die out at distances **shorter** than ~R0. `sigma_lt = S0` says
> huge spatial SDs are unlikely.

## 5) Mesh selection

We evaluate several meshes and choose one that predicts well **and** is
not overly complex. We: 1) Build data‑driven candidates based on point
spacing 2) Add **four very simple (coarse)** meshes for contrast 3)
Score each via **5‑fold CV by block** using a light but task‑aware model
4) Pick the **coarsest within 1%** of the best score

### 5.1 Helpers to propose meshes

``` r
nn_median <- function(dat, x="x_km", y="y_km") {
xy <- as.matrix(dat[, c(x,y)])
d <- FNN::knnx.dist(xy, xy, k = 2)[,2]
median(d, na.rm = TRUE)
}


# Data-driven candidates (coarser defaults)
build_mesh_candidates <- function(dat, x="x_km", y="y_km",
cut_mults = c(2, 3, 4, 6),
inner_mults = c(4, 6, 8),
outer_mult = 8) {
med_nn <- nn_median(dat, x, y)
cand <- expand.grid(
cutoff = pmax(1e-6, med_nn * cut_mults),
inner = med_nn * cut_mults[1] * inner_mults
)
cand <- cand[order(cand$cutoff, cand$inner), ]
cand$outer <- cand$inner * outer_mult
cand$label <- sprintf("data_%g_%g", round(cand$cutoff,2), round(cand$inner,2))
cand
}


# Four simple meshes (km)
simple_mesh_specs <- function(dat, x="x_km", y="y_km") {
med_nn <- nn_median(dat, x, y)
tibble::tibble(
cutoff = med_nn * c(3, 4, 5, 6),
inner = med_nn * c(6, 8, 10, 12),
outer = med_nn * c(24, 32, 40, 48),
label = c("simple_A","simple_B","simple_C","simple_D")
)
}



# Folds (spatial uses km cols)
make_spatial_folds <- function(dat, k = 5, seed = 123) {
set.seed(seed)
cl <- stats::kmeans(scale(dat[,c("x_km","y_km")]), centers = k, nstart = 20)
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
```

### 5.2 Cross‑validation folds

We keep entire **blocks** in the same fold to prevent leakage.

``` r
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
```

### 5.3 Scoring function

We compute **mean held‑out log‑lik per observation** for each mesh.

``` r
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


out <- list(score = -Inf, ok = FALSE, error = NULL)
if (inherits(res, "try-error") || is.null(res)) {
out$error <- as.character(res)
return(out)
}


if (!is.null(res$sum_loglik)) { out$score <- as.numeric(res$sum_loglik) / nrow(dat); out$ok <- TRUE; return(out) }
if (!is.null(res$mean_log_score)) { out$score <- as.numeric(res$mean_log_score); out$ok <- TRUE; return(out) }
if (!is.null(res$fold_loglik)) { out$score <- mean(res$fold_loglik); out$ok <- TRUE; return(out) }


out$error <- "Unknown CV score field"
out
}
```

### 5.4 Run the mesh search and pick a winner

- **Family**: `delta_truncated_nbinom2(logit/log)` — because zeros are
  structural and positives are counts \> 0.
- **Scoring formula**: a light, task‑aware model with a key covariate
  and the block effect.
- **Selection rule**: coarsest mesh within 1% of best score.

``` r
# Family for mesh scoring
fam_mesh <- delta_truncated_nbinom2(link1 = "logit", link2 = "log")


# Scoring formula
my_data$block <- factor(my_data$block)
score_formula <- density ~ s(distance_to_forest, k = 5) + (1 | block)


# Candidates
cand1 <- build_mesh_candidates(my_data)
cand2 <- simple_mesh_specs(my_data)
mesh_specs <- dplyr::bind_rows(cand1, cand2)


# Evaluate candidates
mesh_specs$score <- NA_real_
mesh_specs$ok <- FALSE
mesh_specs$error <- NA_character_
mesh_list <- vector("list", nrow(mesh_specs))


for (i in seq_len(nrow(mesh_specs))) {
message("Scoring mesh ", i, "/", nrow(mesh_specs))
mm <- make_mesh(my_data, c("x_km","y_km"),
cutoff = mesh_specs$cutoff[i],
max.edge = c(mesh_specs$inner[i], mesh_specs$outer[i]))
mesh_list[[i]] <- mm
sc <- score_mesh(mm, my_data, score_formula, fam = fam_mesh, use_block_folds = TRUE)
mesh_specs$score[i] <- sc$score
mesh_specs$ok[i] <- sc$ok
mesh_specs$error[i] <- if (is.null(sc$error)) NA_character_ else sc$error
}


# Rank + count vertices
mesh_specs$n_vertices <- vapply(mesh_list, function(m) if (is.null(m)) NA_integer_ else m$mesh$n, integer(1))
mesh_specs <- mesh_specs |>
dplyr::arrange(dplyr::desc(score), n_vertices)


knitr::kable(head(mesh_specs, 12), digits = 3)
```

| cutoff | inner | outer | label | score | ok | error | n_vertices |
|---:|---:|---:|:---|---:|:---|:---|---:|
| 0.024 | 0.048 | 0.191 | simple_C | -0.565 | TRUE | NA | 429 |
| 0.019 | 0.038 | 0.305 | data_0.02_0.04 | -0.567 | TRUE | NA | 732 |
| 0.019 | 0.057 | 0.458 | data_0.02_0.06 | -0.567 | TRUE | NA | 732 |
| 0.019 | 0.076 | 0.611 | data_0.02_0.08 | -0.567 | TRUE | NA | 732 |
| 0.019 | 0.038 | 0.153 | simple_B | -0.567 | TRUE | NA | 732 |
| 0.014 | 0.038 | 0.305 | data_0.01_0.04 | -0.567 | TRUE | NA | 966 |
| 0.014 | 0.057 | 0.458 | data_0.01_0.06 | -0.567 | TRUE | NA | 966 |
| 0.014 | 0.076 | 0.611 | data_0.01_0.08 | -0.567 | TRUE | NA | 966 |
| 0.014 | 0.029 | 0.114 | simple_A | -0.567 | TRUE | NA | 966 |
| 0.029 | 0.038 | 0.305 | data_0.03_0.04 | -Inf | FALSE | Error in solve.default(h, g) : |  |
| system is computationally singular: reciprocal condition number = 3.96966e-18 | 285 |  |  |  |  |  |  |
| 0.029 | 0.057 | 0.458 | data_0.03_0.06 | -Inf | FALSE | Error in solve.default(h, g) : |  |
| system is computationally singular: reciprocal condition number = 3.96966e-18 | 285 |  |  |  |  |  |  |
| 0.029 | 0.076 | 0.611 | data_0.03_0.08 | -Inf | FALSE | Error in solve.default(h, g) : |  |
| system is computationally singular: reciprocal condition number = 3.96966e-18 | 285 |  |  |  |  |  |  |

We have already ranked the best meshes, now we look for the best 1% to
check which has the simpler mesh, in that case that will be

``` r
best_score <- mesh_specs$score[1]
close_idx  <- which(mesh_specs$score >= best_score - abs(best_score) * 0.01)
```

This are the the meshes that are candidates:

``` r
knitr::kable(mesh_specs[close_idx,])
```

|    cutoff |    inner |     outer | label          |      score | ok   | error | n_vertices |
|----------:|---------:|----------:|:---------------|-----------:|:-----|:------|-----------:|
| 0.0238525 | 0.047705 | 0.1908199 | simple_C       | -0.5646976 | TRUE | NA    |        429 |
| 0.0190820 | 0.038164 | 0.3053118 | data_0.02_0.04 | -0.5671620 | TRUE | NA    |        732 |
| 0.0190820 | 0.057246 | 0.4579677 | data_0.02_0.06 | -0.5671620 | TRUE | NA    |        732 |
| 0.0190820 | 0.076328 | 0.6106236 | data_0.02_0.08 | -0.5671620 | TRUE | NA    |        732 |
| 0.0190820 | 0.038164 | 0.1526559 | simple_B       | -0.5671620 | TRUE | NA    |        732 |
| 0.0143115 | 0.038164 | 0.3053118 | data_0.01_0.04 | -0.5674489 | TRUE | NA    |        966 |
| 0.0143115 | 0.057246 | 0.4579677 | data_0.01_0.06 | -0.5674489 | TRUE | NA    |        966 |
| 0.0143115 | 0.076328 | 0.6106236 | data_0.01_0.08 | -0.5674489 | TRUE | NA    |        966 |
| 0.0143115 | 0.028623 | 0.1144919 | simple_A       | -0.5674489 | TRUE | NA    |        966 |

and now we select the best mesh

``` r
# 1% rule selection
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

    ## Chosen mesh label: simple_C; vertices: 1144; score: -0.5647

## Fit the model

I checked before and the spline was fully penalized, that means that it
is linear, this simplifies the model and makes the hessian converge

``` r
# Final family
fam_final <- delta_truncated_nbinom2(link1 = "logit", link2 = "log")

m1 <- sdmTMB(
  data = my_data,
  formula = density ~ dist_sc + (1 | block),
  mesh = best_mesh,
  family = fam_final,
  spatial = "on",
  anisotropy = FALSE,
  control = ctrl_ok,
  priors  = pri_ok
)

m1
```

    ## Spatial model fit by ML ['sdmTMB']
    ## Formula: density ~ dist_sc + (1 | block)
    ## Mesh: best_mesh (isotropic covariance)
    ## Data: my_data
    ## Family: delta_truncated_nbinom2(link1 = 'logit', link2 = 'log')
    ## 
    ## Delta/hurdle model 1: -----------------------------------
    ## Family: binomial(link = 'logit') 
    ## Random intercepts and/or slopes:
    ## 
    ## Conditional model:
    ##      Groups        Name    Variance    Std.Dev. 
    ##       block (Intercept)        0.07        0.26 
    ## 
    ## Conditional model:
    ##             coef.est coef.se
    ## (Intercept)    -2.63    0.62
    ## dist_sc        -1.29    0.27
    ## 
    ## Matérn range: 0.37
    ## Spatial SD: 1.59
    ## 
    ## Delta/hurdle model 2: -----------------------------------
    ## Family: truncated_nbinom2(link = 'log') 
    ## Random intercepts and/or slopes:
    ## 
    ## Conditional model:
    ##      Groups        Name    Variance    Std.Dev. 
    ##       block (Intercept)        1.06        1.03 
    ## 
    ## Conditional model:
    ##             coef.est coef.se
    ## (Intercept)    -1.31    0.31
    ## dist_sc        -1.39    0.27
    ## 
    ## Dispersion parameter: 2.37
    ## Matérn range: 0.12
    ## Spatial SD: 0.00
    ## 
    ## ML criterion at convergence: 808.056
    ## 
    ## See ?tidy.sdmTMB to extract these values as a data frame.
    ## 
    ## **Possible issues detected! Check output of sanity().**

``` r
# Convergence diagnostics
sanity(m1)
```

    ## ✔ Non-linear minimizer suggests successful convergence

    ## ✔ Hessian matrix is positive definite

    ## ✔ No extreme or very small eigenvalues detected

    ## ✔ No gradients with respect to fixed effects are >= 0.001

    ## ✔ No fixed-effect standard errors are NA

    ## ✖ `ln_tau_O` standard error may be large

    ## ℹ `ln_tau_O` is an internal parameter affecting `sigma_O`

    ## ℹ `sigma_O` is the spatial standard deviation

    ## ℹ Try simplifying the model, adjusting the mesh, or adding priors

    ## ✖ `sigma_O` is smaller than 0.01

    ## ℹ Consider omitting this part of the model

    ## ✔ Range parameters don't look unreasonably large

``` r
tidy(m1, conf.int = TRUE)
```

    ## # A tibble: 2 × 5
    ##   term        estimate std.error conf.low conf.high
    ##   <chr>          <dbl>     <dbl>    <dbl>     <dbl>
    ## 1 (Intercept)    -2.63     0.617    -3.84    -1.42 
    ## 2 dist_sc        -1.29     0.266    -1.81    -0.772

``` r
tidy(m1, effects = "ran_pars")
```

    ## # A tibble: 3 × 7
    ##   model group_name term            estimate std.error conf.low conf.high
    ##   <dbl> <chr>      <chr>              <dbl>     <dbl>    <dbl>     <dbl>
    ## 1     1 <NA>       range              0.368     0.102   0.214      0.632
    ## 2     1 <NA>       sigma_O            1.59      0.257   1.16       2.18 
    ## 3     1 block      sd__(Intercept)    0.261    NA       0.0185     3.68

The optimizer converged and the Hessian is positive-definite, so
fixed-effect estimates and SEs are reliable. The two flags (ln_tau_O SE
large; sigma_O \< 0.01) indicate that the spatial variance in one model
component is effectively zero and not well identified. Because AIC
increased when the spatial term was removed, we retain the spatial
field: it improves fit (primarily via the encounter probability), even
if the positive count field shrinks toward zero. Consequences: maps of
that near-zero field shouldn’t be over-interpreted; inference should
focus on the fixed effects and predictive validation (CV/AIC). If
desired, one can tighten the PC prior on spatial SD (e.g., sigma_lt =
1.5) to stabilize that component, but it’s not required.

## Cross-validation of the final model (grouped by block)

``` r
fold_id <- make_block_folds(my_data$block, k = 5)
res_cv <- sdmTMB_cv(
  density ~ dist_sc  + (1 | block),
  data = my_data, mesh = best_mesh, spatial = "on",
  family = fam_final, k_folds = 5, fold_ids = fold_id,
  control = ctrl_ok
)
```

    ## Running fits sequentially.
    ## Install the future and future.apply packages,
    ## set a parallel `future::plan()`, and set `parallel = TRUE` to use parallel processing.

``` r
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

    ## Mean held-out log predictive density: -0.6111

## Residual checks

``` r
my_data$resids <- residuals(m1)
qqnorm(my_data$resids); qqline(my_data$resids)
```

![](README_files/figure-gfm/residuals-1.png)<!-- -->

``` r
ggplot(my_data, aes(x = x, y = y, col = resids)) +
  scale_colour_gradient2() + geom_point(size = 1.2) + coord_fixed() +
  ggtitle("Randomized quantile residuals (spatial plot)")
```

![](README_files/figure-gfm/residuals-2.png)<!-- -->

## Predictions on grid

``` r
dist_sc_obj <- scale(my_data$distance_to_forest)
my_data$dist_sc <- as.numeric(dist_sc_obj)
dist_mu <- attr(dist_sc_obj, "scaled:center")
dist_sd <- attr(dist_sc_obj, "scaled:scale")

 grid$dist_sc <- (grid$distance_to_forest - dist_mu) / dist_sd
 grid$x_km <- grid$x/1000
 grid$y_km <- grid$y/1000
blk_levels <- levels(my_data$block)
grid$block <- factor(blk_levels[1], levels = blk_levels)  # dummy factor to satisfy formula

# 1) Predict components on LINK scale; keep spatial field, drop block REs ----
pred_link <- predict(
  m1,
  newdata     = grid,
  type        = "link",
  re_form     = NULL,       # keep spatial fields (default)
  re_form_iid = 0           # drop (1|block)
)

# Transform to response scale and combine:
grid$encounter_prob <- plogis(pred_link$est1)   # Pr(Y>0 | x)
grid$positive_mean  <- exp(pred_link$est2)      # E[Y | Y>0, x]
grid$expected_count <- grid$encounter_prob * grid$positive_mean

# ---- 2) Try to get simulation-based CIs on the RESPONSE scale (best) ----
pred_sim <- try(predict(
  m1,
  newdata     = grid,
  type        = "response",
  re_form     = NULL,
  re_form_iid = 0,
  sims        = 400        # adjust (e.g., 200–1000). Fewer = faster
), silent = TRUE)

if (!inherits(pred_sim, "try-error")) {
  sims <- try(as.matrix(attr(pred_sim, "sims")), silent = TRUE)
  if (inherits(sims, "try-error") || is.null(sims)) {
    sims <- try(as.matrix(pred_sim$sims), silent = TRUE)
  }
  if (is.matrix(sims)) {
    grid$lo <- apply(sims, 1, quantile, 0.025, na.rm = TRUE)
    grid$hi <- apply(sims, 1, quantile, 0.975, na.rm = TRUE)
    grid$ci_width <- pmax(0, grid$hi - grid$lo)
  }
}

# ---- 3) Plot maps ----
plot_map <- function(dat, col) {
  ggplot(dat, aes(x, y, fill = {{ col }})) +
    geom_raster() +
    coord_fixed()
}

# Expected count (delta mean)
print(plot_map(grid, expected_count) +
        scale_fill_viridis_c() +
        ggtitle("Expected sapling count (delta mean)",
                subtitle = "Spatial field included; block RE excluded (population-average)"))
```

![](README_files/figure-gfm/predict-1.png)<!-- -->

``` r
# CI width if we have it
if (all(c("lo","hi","ci_width") %in% names(grid))) {
  print(plot_map(grid, ci_width) +
          scale_fill_viridis_c() +
          ggtitle("Approx. 95% CI width (simulation-based)"))
}
```

Finally the response

``` r
# Build the covariate curve (as you already do)
dist_mu <- mean(my_data$distance_to_forest, na.rm = TRUE)
dist_sd <- stats::sd(my_data$distance_to_forest, na.rm = TRUE)

curve_df <- data.frame(
    distance_to_forest = seq(
        min(my_data$distance_to_forest, na.rm = TRUE),
        max(my_data$distance_to_forest, na.rm = TRUE),
        length.out = 200
    )
)
curve_df$dist_sc <- (curve_df$distance_to_forest - dist_mu) / dist_sd
curve_df$x_km <- 0; curve_df$y_km <- 0
curve_df$block <- factor(levels(my_data$block)[1], levels = levels(my_data$block))

# 1) Get component predictions on the LINK scale (always reliable)
pred_link <- predict(
    m1, newdata = curve_df,
    type = "link",
    re_form = 0, re_form_iid = 0
)

# Transform to response scale:
p_enc <- plogis(pred_link$est1)  # Pr(Y>0 | x)
mu_pos <- exp(pred_link$est2)    # E[Y | Y>0, x]
curve_df$expected_count <- p_enc * mu_pos

# 2) (Best) Get simulation CIs on the response scale if available
pred_sim <- try(predict(
    m1, newdata = curve_df, type = "response",
    re_form = 0, re_form_iid = 0, sims = 1000
), silent = TRUE)

if (!inherits(pred_sim, "try-error")) {
    sims <- try(as.matrix(attr(pred_sim, "sims")), silent = TRUE)
    if (inherits(sims, "try-error") || is.null(sims)) {
        sims <- try(as.matrix(pred_sim$sims), silent = TRUE)
    }
    if (is.matrix(sims)) {
        curve_df$lo <- apply(sims, 1, quantile, 0.025)
        curve_df$hi <- apply(sims, 1, quantile, 0.975)
    }
}

# Plot
library(ggplot2)
gg <- ggplot(curve_df, aes(distance_to_forest, expected_count)) +
    geom_line(linewidth = 1)
if (all(c("lo","hi") %in% names(curve_df))) {
    gg <- gg + geom_ribbon(aes(ymin = pmax(0, lo), ymax = hi), alpha = 0.15)
}
gg +
    labs(x = "Distance to forest (m)",
         y = "Expected sapling count",
         title = "Expected sapling count vs. distance to forest",
         subtitle = if (all(c("lo","hi") %in% names(curve_df)))
             "Population-average (fixed effects only); 95% simulation CI"
         else
             "Population-average (fixed effects only)") +
    theme_minimal()
```

![](README_files/figure-gfm/effect_curve_dist-1.png)<!-- -->

## Notes

- Mesh chosen via **5-fold block CV** with a light, task-aware formula;
  selected the **coarsest within 1%** of the best log score.
- Family is `delta_truncated_nbinom2` because positives are **counts \>
  0** (zero-truncated) and zeros are structural; block included as
  `(1 | block)`.
- Only trust SEs/intervals/AIC if `sanity(m1)$pdHess` is `TRUE`. If not,
  simplify (lower `k`, coarser mesh) or strengthen priors (`S0` smaller,
  `R0` larger).
- If effort per point differs from 5 quadrats, include an offset like
  `offset(log(n_quadrats))` in the formula.
