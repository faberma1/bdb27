# Exploration scripts

One-off analyses behind the methodology report. The main pipeline is still the
numbered notebooks in the repo root. These are quick scripts, not polished code.
Data files and charts are not in git.

## Running them

Run everything from the **project folder**, the one that contains `bdb27/`,
`nfl-big-data-bowl-2027/` and `outputs/`:

    python bdb27/exploration/missed_sacks/ms5.py outputs/intermediate
    Rscript bdb27/exploration/movement/bend_2026.R outputs/intermediate

- Most scripts take a folder for intermediate files as their first argument.
  The extract scripts (`ms1.py`, both `run_extract.py`) also take a season.
  `game_traits.py` takes the folder and season too.
- Results are written to `outputs/<topic>/`. Create those folders first.
- The R scripts read the caches the notebooks save in
  `nfl-big-data-bowl-2027/cache_pass_rush/`. `hoop.R` needs the `lmerTest` package.

## Build the inputs first

    python bdb27/exploration/build_inputs.py outputs/intermediate

This downloads the public nflverse files and extracts the four-bag drill tracking that
the scripts below read. It needs `nflreadpy`. 2026 data stops at week 16, the last week
the analyses used. Files that already exist are kept unless you add `--refresh`.

## What each folder does

| Folder | Question | Scripts, in order |
|---|---|---|
| `missed_sacks/` | Which pressures were likely missed sacks, and do change-of-direction drills go with finishing? | `ms1` extracts rushes (per season), `ms2`-`ms5` define and count likely misses, `check_external` and `validate_external` compare with public charting, `redirect_step1*` test sharp turns, `bag1a`, `bag2`, `bag2a` time the four-bag turn, `bag3.R` compares it with get-off, `drill_to_finish` links it to sacks |
| `missed_sacks/` | Same idea on run plays | `run_extract` (per season), `missed_tackles` |
| `missed_sacks/` | 40 and 10-yard split vs in-game speed, and hoop time vs bend | `gap.R`, `gap2.R`, `gap3.R` (true edges only), `hoop.R` |
| `getting_there/` | Does getting to the backfield repeat, and is it the player or the team? | `run_extract` (per season), `getting_there`, `player_or_team`, `extract_drills`, `step3_moments` |
| `linebackers/` | Do Combine results go with missed tackle rate? | `lb_missed_tackles`, `lb_tier_model`, `charts`, `stop_time_check`, `braking_pooled`, `braking_2026` |
| `reliability/` | Do drill numbers repeat between attempts, and do reliable ones match games better? | `reliability`, `checks`, `game_traits` (per season), `pass_rush_drill`, `trust`, `braking_vs_missed` |
| `movement/` | Does in-game movement go with pressure, including 2026? | `movement_pressure`, `bend_2026.R` |

## Known gaps

- `outputs/missed_sacks/rush_events.parquet` is a copy of `ms_r2.parquet`, which
  `ms4.py` writes. Copy it by hand.
- Public 2026 pressure counts are missing or incomplete for some games. Scripts that
  compute 2026 pressure per snap use only games with at least 15 defenders listed.
  Before December 28 those games were wrongly counted as zero pressure.
- `game_traits.py` output (`gt<season>.parquet`) belongs in `outputs/reliability/`.
- Use `reliability_fixed.csv` (from `checks.py`), not `reliability.csv`
  (from `reliability.py`), which it replaced.
- `film_list.py` only builds a list of plays to review. No result depends on it.
- `gap.R`, `gap2.R`, `bag3.R` and `hoop.R` were first run on the older 42-player sample.
  With the current step 5 they use the 37 true edge rushers, so some numbers differ.
- The drill reliability and weight results now live in the step 8 notebook. The scripts in
  `reliability/` are the original versions and give the same numbers.
