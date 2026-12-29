# Paper

`paper.tex` builds `paper.pdf` (`latexmk -pdf paper.tex`). To rebuild the figures:

1. Save notebook results (run from a folder holding `bdb27_pass_rush_helpers.R`; step 6 needs its `data_dir` set):
   `Rscript run.R <notebook.Rmd> <out.rds> <objects>` for
   step 6 (`s6.rds`: `screens`), step 7 (`s7.rds`: `fits`) and step 8 (`s8.rds`: `reliability,links,linemen_data,attempts,drills`).
2. `Rscript make_figures.R <results folder> <data folder> figures <2026 inputs folder>` (macOS; writes PDF and PNG).
3. `game_repeatability.R <data folder>` gives Table 1. `rep_swaps.R` gives the rank-swap shares.
