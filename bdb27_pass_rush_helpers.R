# Shared helpers for the BDB 2027 pass rush notebooks.
# Keep this file in the same folder as the .Rmd files. A `cfg` list containing
# `data_dir` must exist before this file is sourced.

suppressPackageStartupMessages({
  library(dplyr)
  library(knitr)
})

keys <- c("game_id", "play_id", "nfl_id")

#' Read part of a competition CSV; warns if a requested column is absent.
read_bdb <- function(file, cols = NULL) {
  path <- file.path(cfg$data_dir, file)
  available <- names(data.table::fread(path, nrows = 0))
  if (!is.null(cols)) {
    missing <- setdiff(cols, available)
    if (length(missing) > 0) {
      warning(file, ": missing columns: ", paste(missing, collapse = ", "))
    }
    cols <- intersect(cols, available)
  }
  df <- data.table::fread(path, select = cols,
                          na.strings = c("", "NA", "null"),
                          data.table = FALSE, showProgress = FALSE)
  # fread keeps quoted empty strings (""), so turn every blank into NA
  df[] <- lapply(df, function(x) if (is.character(x)) replace(x, x == "", NA) else x)
  df
}

#' kable that is safe for PDF output (strips non-ASCII characters).
show_table <- function(df, ...) {
  df <- df %>% mutate(across(where(is.character),
                             ~ iconv(.x, "UTF-8", "ASCII", sub = "")))
  kable(df, ...)
}

#' 3-frame centred average; the two end frames keep their original value.
smooth3 <- function(v) {
  out <- as.numeric(stats::filter(v, rep(1 / 3, 3), sides = 2))
  ifelse(is.na(out), v, out)
}

#' Wrapped angle differences in degrees, in (-180, 180].
angle_diff <- function(a) ((diff(a) + 180) %% 360) - 180

#' Add the play-level orientation fields. After flipping plays that move left,
#' the offense always moves toward larger x and the line of scrimmage is at
#' `los_x`. Needs play_direction, possession_team, yardline_side, yardline_number.
add_orientation <- function(info) {
  info %>%
    mutate(
      flip = play_direction == "left",
      yards_from_own_goal = case_when(
        is.na(yardline_side) & yardline_number == 50 ~ 50,
        yardline_side == possession_team ~ yardline_number,
        TRUE ~ 100 - yardline_number),
      los_x = 10 + yards_from_own_goal
    )
}

#' Put frames in the flipped field frame: x_o, y_o, and depth (yards upfield of
#' the line of scrimmage, positive toward the quarterback). `by` names the columns
#' that identify the play (add nfl_id for player-specific information).
orient_frames <- function(frames, info, by = keys) {
  frames %>%
    inner_join(distinct(select(info, all_of(by), flip, los_x)), by = by) %>%
    mutate(x_o = if_else(flip, 120 - x, x),
           y_o = if_else(flip, 53.33 - y, y),
           depth = los_x - x_o)
}
