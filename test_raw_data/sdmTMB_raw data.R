library(ggplot2)
library(dplyr)
library(sdmTMB)
library(sf)
library(ggeffects)
library(visreg)

#import all the data
gpkg_file <- "COMPLETE_OFF_AP_with_buffer_ID_freq.gpkg"
sf_object <- st_read(gpkg_file)

my_data <- st_drop_geometry(sf_object)
my_data

grid_sf <- st_read("OFF_grid_covariables_dist_elev_freq.gpkg")

grid <- as.data.frame(grid_sf)
grid <- grid %>%
  filter(!is.na(x), !is.na(y))

#print(grid)
#print(sapply(my_data, class))
#print(str(my_data))

#making the mesh
mesh <- make_mesh(my_data, c("x", "y"), cutoff = 5)
plot(mesh)


 ctrl <- sdmTMBcontrol(
   eval.max = 10000L,
   iter.max = 2000L,
   nlminb_loops = 2L,
   newton_loops = 2L,
   get_joint_precision = TRUE,
   multiphase = TRUE,
   suppress_nlminb_warnings = TRUE,
   trace = 1
 )

#make model with covariables
my_data$block <- factor(my_data$block)
m1 <- sdmTMB(
  data = my_data,
  formula = density ~ s(distance_to_forest) + (1 | block),
  mesh = mesh,
  family = delta_truncated_nbinom1(),
  spatial = "on",
   control = ctrl
)
m1

my_data$block <- factor(my_data$block)
m2 <- sdmTMB(
  data = my_data,
  formula = density ~ s(distance_to_forest) + s(Frequency) + (1 | block),
  mesh = mesh,
  family = delta_truncated_nbinom1(),
  spatial = "on",
  control = ctrl
)
m2

# my_data$block <- factor(my_data$block)
# m3 <- sdmTMB(
#   data = my_data,
#   formula = density ~ s(distance_to_forest) + s(elevation_mean) + (1 | block),
#   mesh = mesh,
#   family = delta_truncated_nbinom1(),
#   spatial = "on",
#   # control = ctrl
# )
# m3

#tools to help for the choice of the covariables
print(AIC(m1))
print(AIC(m2))
# print(AIC(m3))


#try to understand the relation between the variable and the covariables
#distance to the forest

effectsDF_dist <- data.frame(
  distance_to_forest = seq(
    from = min(my_data$distance_to_forest, na.rm = TRUE),
    to = max(my_data$distance_to_forest, na.rm = TRUE),
    length.out = 50
  ),
  elevation_mean = mean(my_data$elevation_mean, na.rm = TRUE),
  Frequency = mean(my_data$Frequency, na.rm = TRUE),
  block = factor(levels(my_data$block)[1], levels = levels(my_data$block))
)

# Neutralize the spatial effect using a central position in observed coordinates
effectsDF_dist$x <- mean(my_data$x, na.rm = TRUE)
effectsDF_dist$y <- mean(my_data$y, na.rm = TRUE)

# Do the prediction without spatial effect but conserving the block
predicted <- predict(
  m1,
  newdata = effectsDF_dist,
  type = "response",
  re_form = 0,      # supprime l'effet spatial
  se_fit = TRUE
)

# assure that NULL data are replaced by 0
predicted$est[predicted$est < 0] <- 0
predicted$est_se[predicted$est_se < 0] <- 0  # optionnel, pour les intervalles

# Visualize the relation
ggplot(predicted, aes(x = distance_to_forest, y = est)) +
  geom_line(color = "blue", linewidth = 1) +
  geom_ribbon(aes(ymin = est - 1.96 * est_se, ymax = est + 1.96 * est_se),
              alpha = 0.2, fill = "lightblue") +
  labs(
    x = "Distance to forest",
    y = "Predicted density",
    title = "Effect of the distance to the forest on the predicted density of tree"
  ) +
  theme_minimal()

# # some test of the model
# print(tidy(m, conf.int = TRUE))
# sanity(m)

#
# # randomized quantile residuals
my_data$resids <- residuals(m1)
qqnorm(my_data$resids)
qqline(my_data$resids)

#print(my_data$resids)

print(ggplot(my_data, aes(x = x, y = y, col = resids)) +
        scale_colour_gradient2() +
        geom_point() +
        coord_fixed()+
        ggtitle("Map of the residuals")
      )

#prediction
my_data$block <- factor(my_data$block)
grid$block <- factor(levels(my_data$block)[1], levels = levels(my_data$block))

predictions <- predict(m1, newdata = grid, type = "response", re_form = NA)


# the fixed effects
# predictions <- predictions %>%
#   mutate(
#     prob_presence = plogis(est1),
#     mean_cond = exp(est2),
#     density_pred = prob_presence * mean_cond
#   )

plot_map <- function(dat, column) {
  ggplot(dat, aes(x, y, fill = {{ column }})) +
    geom_raster() +
    coord_fixed()
}

print(plot_map(predictions, est) +
        scale_fill_viridis_c(
          #trans = "sqrt",
          #na.value = "yellow"
          #limits = c(0, quantile(predictions$density_pred, 0.995))
        ) +
        ggtitle("Prediction (fixed effects + all random effects)",
                subtitle = paste("maximum estimated tree density =", max(predictions$est, na.rm = TRUE))
        ))

# Uncertainty
uncertainty <- predict(m1, newdata = grid, type = "response", se_fit = TRUE)

print(plot_map(uncertainty, est_se) +
        scale_fill_viridis_c(option = "A") +
        ggtitle("Predictions Uncertainty"))


# # the spatial random effects
# print(plot_map(predictions, omega_s1) +
#         scale_fill_gradient2() +
#         ggtitle("Spatial effect - Part 1 (probability of occurrence)"))
#
# print(plot_map(predictions, omega_s2) +
#         scale_fill_gradient2() +
#         ggtitle("Spatial effect - Part 2 (conditional density)"))
#
#
#Trying to do cross validation
# my_data$fold_id <- with(my_data, paste(floor(x / 20), floor(y / 20)))

# cv_results_block <- sdmTMB_cv(
#   formula = density_mean_mean ~ s(distance_to_forest_mean_mean),
#   data = my_data,
#   mesh = mesh,
#   family = delta_truncated_nbinom1(),
#   spatial = "on",
#   k_folds = 5,
# #  fold_ids = "fold_id",
#   parallel = TRUE
# )
#
# print(cv_results_block)
# print(table(my_data$fold_id))


