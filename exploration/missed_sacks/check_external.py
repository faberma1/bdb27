import nflreadpy as nfl,pandas as pd,sys,os
from concurrent.futures import ThreadPoolExecutor as T
S=sys.argv[1]; Y=[2023,2024,2025]
jobs={"ftn":lambda:nfl.load_ftn_charting(Y),"pfr":lambda:nfl.load_pfr_advstats(Y,stat_type="def",summary_level="week"),"sched":lambda:nfl.load_schedules(Y),"players":lambda:nfl.load_players()}
def go(k):
    f=f"{S}/ext_{k}.parquet"
    try:
        if not os.path.exists(f): jobs[k]().write_parquet(f)
        d=pd.read_parquet(f); return k,d.shape,list(d.columns)
    except Exception as e: return k,"FAILED",repr(e)[:300]
with T(4) as x:
    for r in x.map(go,jobs): print(*r,"\n")
for k in ("ftn","pfr"):
    f=f"{S}/ext_{k}.parquet"
    if os.path.exists(f):
        d=pd.read_parquet(f); print(k,d.groupby("season").size().to_dict()); print(d.head(2).T.to_string())
p=pd.read_parquet(f"{S}/ext_players.parquet"); r=pd.read_parquet("outputs/missed_sacks/rush_events.parquet").reset_index()
if "nfl_id" in p: print("id match",pd.Series(r.nfl_id.unique()).astype(str).isin(p.nfl_id.astype(str)).mean())
s=pd.read_parquet(f"{S}/ext_sched.parquet"); print("game match",pd.Series(r.game_id.unique()).astype(str).isin(s.old_game_id.astype(str)).mean())
