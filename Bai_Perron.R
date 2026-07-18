# =========================================================
# Bai-Perron on representative features + regime diagnostics
# corrected extraction version
# =========================================================

library(strucchange)
library(zoo)

# -----------------------------
# 1. Read exported feature CSV
# -----------------------------
get_script_dir <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- "--file="
  script_path <- sub(file_arg, "", args[grep(file_arg, args)])
  
  if (length(script_path) > 0) {
    return(dirname(normalizePath(script_path)))
  }
  
  # fallback for interactive use
  return(getwd())
}

script_dir <- get_script_dir()
input_csv <- file.path(script_dir, "feature_series_for_r.csv")
output_csv <- file.path(script_dir, "chosen_regime_features.csv")

cat("Step 1: Reading feature CSV\n")
cat("Script directory:\n")
cat(script_dir, "\n")
cat("Input CSV:\n")
cat(input_csv, "\n")
cat("Output CSV:\n")
cat(output_csv, "\n")

df <- read.csv(input_csv)

date_col <- names(df)[1]
df[[date_col]] <- as.Date(df[[date_col]])

feature_cols <- c(
  "dist_norm",
  "atr_z",
  "vol_z",
  "slope_z",
  "z_dur_support",
  "z_dur_resistance"
)

df <- df[complete.cases(df[, c(date_col, feature_cols)]), ]

# -----------------------------
# 2. Rolling summaries
# -----------------------------
cat("Step 2: Building rolling summaries\n")
roll_window <- 126   # about 6 trading months

rolling_iqr <- function(x, width) {
  rollapply(
    x,
    width = width,
    FUN = function(z) IQR(z, na.rm = TRUE),
    by = 1,
    align = "right",
    fill = NA
  )
}

rolling_median <- function(x, width) {
  rollapply(
    x,
    width = width,
    FUN = function(z) median(z, na.rm = TRUE),
    by = 1,
    align = "right",
    fill = NA
  )
}

df$atr_roll_iqr <- rolling_iqr(df$atr_z, roll_window)
df$vol_roll_iqr <- rolling_iqr(df$vol_z, roll_window)
df$slope_roll_median <- rolling_median(df$slope_z, roll_window)

bp_df <- df[complete.cases(df[, c(date_col, "atr_roll_iqr", "vol_roll_iqr", "slope_roll_median")]), ]

cat("\n============================\n")
cat("Rows available after rolling summaries:\n")
cat("============================\n")
print(nrow(bp_df))

# -----------------------------
# 3. Fit full breakpoint paths
# -----------------------------
cat("Step 3: Running breakpoint analysis\n")
bp_atr <- breakpoints(atr_roll_iqr ~ 1, data = bp_df, h = 0.05)
bp_vol <- breakpoints(vol_roll_iqr ~ 1, data = bp_df, h = 0.05)
bp_slope <- breakpoints(slope_roll_median ~ 1, data = bp_df, h = 0.05)


# =========================================================
# Union-of-breaks regime selection across 3 representative features
# =========================================================

m_chosen <- 15
merge_tol_days <- 20   # merge break dates within 20 calendar days
min_obs_required <- 100
recent_cutoff <- as.Date("2020-01-01")

# -----------------------------
# 1. Extract m_chosen break dates from each representative feature
# -----------------------------
bp_atr_m <- breakpoints(bp_atr, breaks = m_chosen)
bp_vol_m <- breakpoints(bp_vol, breaks = m_chosen)
bp_slope_m <- breakpoints(bp_slope, breaks = m_chosen)

atr_break_dates <- as.Date(bp_df[[date_col]][bp_atr_m$breakpoints])
vol_break_dates <- as.Date(bp_df[[date_col]][bp_vol_m$breakpoints])
slope_break_dates <- as.Date(bp_df[[date_col]][bp_slope_m$breakpoints])

cat("\n============================\n")
cat("ATR break dates\n")
cat("============================\n")
print(atr_break_dates)

cat("\n============================\n")
cat("VOL break dates\n")
cat("============================\n")
print(vol_break_dates)

cat("\n============================\n")
cat("SLOPE break dates\n")
cat("============================\n")
print(slope_break_dates)

# -----------------------------
# 2. Pool break dates into one combined set
# -----------------------------
all_break_dates <- sort(unique(c(atr_break_dates, vol_break_dates, slope_break_dates)))

cat("\n============================\n")
cat("All pooled break dates (before merging)\n")
cat("============================\n")
print(all_break_dates)

# -----------------------------
# 3. Merge nearby break dates
#    If dates are within merge_tol_days, replace by their median date
# -----------------------------
merge_close_dates <- function(dates, tol_days = 20) {
  if (length(dates) <= 1) return(as.Date(dates))
  
  dates_num <- as.numeric(as.Date(dates))
  groups <- list()
  current_group <- c(dates_num[1])
  
  for (i in 2:length(dates_num)) {
    if ((dates_num[i] - tail(current_group, 1)) <= tol_days) {
      current_group <- c(current_group, dates_num[i])
    } else {
      groups[[length(groups) + 1]] <- current_group
      current_group <- c(dates_num[i])
    }
  }
  groups[[length(groups) + 1]] <- current_group
  
  merged <- sapply(groups, function(g) round(median(g)))
  as.Date(merged, origin = "1970-01-01")
}

merged_break_dates <- merge_close_dates(all_break_dates, tol_days = merge_tol_days)

cat("\n============================\n")
cat("Merged pooled break dates\n")
cat("============================\n")
print(merged_break_dates)

# -----------------------------
# 4. Build candidate common regions
# -----------------------------
bounds <- c(min(as.Date(bp_df[[date_col]])), merged_break_dates, max(as.Date(bp_df[[date_col]])))

region_table <- data.frame(
  region_id = 1:(length(bounds) - 1),
  start_date = bounds[1:(length(bounds) - 1)],
  end_date   = bounds[2:length(bounds)]
)

region_table$n_obs <- NA_integer_

region_table$atr_sd <- NA_real_
region_table$atr_iqr <- NA_real_
region_table$atr_trend_abs <- NA_real_

region_table$vol_sd <- NA_real_
region_table$vol_iqr <- NA_real_
region_table$vol_trend_abs <- NA_real_

region_table$slope_sd <- NA_real_
region_table$slope_iqr <- NA_real_
region_table$slope_trend_abs <- NA_real_

region_table$atr_instability <- NA_real_
region_table$vol_instability <- NA_real_
region_table$slope_instability <- NA_real_

region_table$rank_length <- NA_real_
region_table$rank_atr <- NA_real_
region_table$rank_vol <- NA_real_
region_table$rank_slope <- NA_real_

region_table$joint_score <- NA_real_

get_abs_trend <- function(y) {
  if (length(y) < 5) return(Inf)
  t_local <- 1:length(y)
  fit <- lm(y ~ t_local)
  abs(coef(fit)[2])
}

for (i in 1:nrow(region_table)) {
  s <- region_table$start_date[i]
  e <- region_table$end_date[i]
  
  # half-open intervals [start, end), last interval includes end
  if (i < nrow(region_table)) {
    idx <- bp_df[[date_col]] >= s & bp_df[[date_col]] < e
  } else {
    idx <- bp_df[[date_col]] >= s & bp_df[[date_col]] <= e
  }
  
  seg <- bp_df[idx, ]
  region_table$n_obs[i] <- nrow(seg)
  
  y_atr <- seg$atr_roll_iqr
  y_vol <- seg$vol_roll_iqr
  y_slope <- seg$slope_roll_median
  
  region_table$atr_sd[i] <- sd(y_atr, na.rm = TRUE)
  region_table$atr_iqr[i] <- IQR(y_atr, na.rm = TRUE)
  region_table$atr_trend_abs[i] <- get_abs_trend(y_atr)
  
  region_table$vol_sd[i] <- sd(y_vol, na.rm = TRUE)
  region_table$vol_iqr[i] <- IQR(y_vol, na.rm = TRUE)
  region_table$vol_trend_abs[i] <- get_abs_trend(y_vol)
  
  region_table$slope_sd[i] <- sd(y_slope, na.rm = TRUE)
  region_table$slope_iqr[i] <- IQR(y_slope, na.rm = TRUE)
  region_table$slope_trend_abs[i] <- get_abs_trend(y_slope)
}

# -----------------------------
# 4B. Additive instability measures
#     Trend is multiplied to put it on a visible scale
# -----------------------------
trend_mult <- 1000

region_table$atr_instability <-
  region_table$atr_sd +
  region_table$atr_iqr +
  trend_mult * region_table$atr_trend_abs

region_table$vol_instability <-
  region_table$vol_sd +
  region_table$vol_iqr +
  trend_mult * region_table$vol_trend_abs

region_table$slope_instability <-
  region_table$slope_sd +
  region_table$slope_iqr +
  trend_mult * region_table$slope_trend_abs

# -----------------------------
# 4C. Convert to ranks
#     lower instability = better
#     larger length = better
# -----------------------------
region_table$rank_length <- rank(-region_table$n_obs, ties.method = "average")
region_table$rank_atr <- rank(region_table$atr_instability, ties.method = "average")
region_table$rank_vol <- rank(region_table$vol_instability, ties.method = "average")
region_table$rank_slope <- rank(region_table$slope_instability, ties.method = "average")

# -----------------------------
# 4D. Weighted additive score
#     higher score = better
# -----------------------------
w_length <- 1
w_atr <- 3
w_vol <- 2
w_slope <- 1

region_table$joint_score <-
  w_length * region_table$rank_length -
  w_atr * region_table$rank_atr -
  w_vol * region_table$rank_vol -
  w_slope * region_table$rank_slope

cat("\n============================\n")
cat("Common candidate regions\n")
cat("============================\n")
print(region_table[, c(
  "region_id", "start_date", "end_date", "n_obs",
  "atr_instability", "vol_instability", "slope_instability",
  "rank_length", "rank_atr", "rank_vol", "rank_slope",
  "joint_score"
)])

# -----------------------------
# 5. Apply practical filters
# -----------------------------
region_candidates <- subset(
  region_table,
  n_obs >= min_obs_required & end_date >= recent_cutoff
)

cat("\n============================\n")
cat("Filtered common candidate regions\n")
cat("============================\n")
print(region_candidates)

if (nrow(region_candidates) == 0) {
  stop("No candidate regions satisfy the filters. Relax min_obs_required or recent_cutoff.")
}

# -----------------------------
# 6. Choose best region
# -----------------------------
best_region <- region_candidates[which.max(region_candidates$joint_score), ]

cat("\n============================\n")
cat("BEST REGION (joint, union-of-breaks approach)\n")
cat("============================\n")
print(best_region)

best_start <- best_region$start_date
best_end   <- best_region$end_date


# -----------------------------
# 7. Extract raw feature data for the best region
# -----------------------------
if (best_region$region_id < nrow(region_table)) {
  regime_df <- df[df[[date_col]] >= best_start & df[[date_col]] < best_end,
                  c(date_col, feature_cols)]
} else {
  regime_df <- df[df[[date_col]] >= best_start & df[[date_col]] <= best_end,
                  c(date_col, feature_cols)]
}

# -----------------------------
# 8. Save best regime for Python
# -----------------------------
write.csv(regime_df, output_csv, row.names = FALSE)

cat("\nSaved best regime to:\n")
cat(output_csv, "\n")