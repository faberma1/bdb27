"""Build the input files the exploration scripts need.

Run from the project folder (the one holding bdb27/ and nfl-big-data-bowl-2027/):
    python bdb27/exploration/build_inputs.py outputs/intermediate

Existing files are kept. Add --refresh to download and rebuild them.
The public files come from nflverse, through nflreadpy.
"""
import os
import sys

import nflreadpy as nfl
import pandas as pd

DATA = "nfl-big-data-bowl-2027/"
LAST_WEEK_2026 = 16  # the analyses were run with 2026 data through week 16

args = [a for a in sys.argv[1:] if not a.startswith("--")]
refresh = "--refresh" in sys.argv
if len(args) != 1:
    sys.exit(__doc__)
out = args[0]
os.makedirs(out, exist_ok=True)


def pfr_defense(seasons):
    return nfl.load_pfr_advstats(seasons, stat_type="def", summary_level="week").to_pandas()


def through_last_week(d):
    return d[d.week <= LAST_WEEK_2026].reset_index(drop=True)


def four_bag_edge():
    """Tracking for the four-bag agility drill, edge players only."""
    c = pd.read_csv(DATA + "combine_tracking.csv")
    c = c[(c.drill_name == "FOUR_BAG_AGILITY_DRILL") & (c.entity_type == "PLAYER")]
    pos = pd.read_csv(DATA + "players.csv").set_index("nfl_id").nfl_position
    c = c[c.nfl_id.map(pos).isin(["DE", "OLB"])].copy()
    c["time"] = pd.to_datetime(c.time, format="ISO8601")
    return c.sort_values(["event_id", "time"])


past = list(range(2018, 2026))
jobs = {
    "bag": four_bag_edge,
    "lb_combine": lambda: nfl.load_combine().to_pandas(),
    "lb_pfr18": lambda: pfr_defense(past),
    "lb_snap18": lambda: nfl.load_snap_counts(past).to_pandas(),
    "pfr26": lambda: through_last_week(pfr_defense([2026])),
    "snap26": lambda: through_last_week(nfl.load_snap_counts([2026]).to_pandas()),
    "ext_players": lambda: nfl.load_players().to_pandas(),
}
for name, build in jobs.items():
    path = f"{out}/{name}.parquet"
    if refresh or not os.path.exists(path):
        build().to_parquet(path)
        print("built", name)
    else:
        print("kept ", name)

# movement/bend_2026.R reads CSV copies of these three
for name in ("ext_players", "pfr26", "snap26"):
    if refresh or not os.path.exists(f"{out}/{name}.csv"):
        pd.read_parquet(f"{out}/{name}.parquet").to_csv(f"{out}/{name}.csv", index=False)
