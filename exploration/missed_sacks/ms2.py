import pandas as pd,sys
S=sys.argv[1];K=["game_id","play_id","nfl_id"];Y=(2023,2024,2025)
p=pd.concat(pd.read_parquet(f"{S}/ms_p{y}.parquet") for y in Y);t=pd.concat(pd.read_parquet(f"{S}/ms_t{y}.parquet") for y in Y)
e=t.dropna(subset=["event"]).merge(p[K+["pass_result"]],on=K).drop_duplicates(K+["event"]); print(pd.crosstab(e.event,e.pass_result).to_string()); print(p.pass_result.value_counts().to_dict())
p["own_sack"]=p.sack.fillna(0)>0; print(pd.crosstab(p.pass_result,[p.time_to_pressure.notna(),p.own_sack]))
print(p.groupby("pass_result").dropback_duration.describe().round(2)[["count","50%","max"]])
for r in ("R","S","I"): print(r,p[p.pass_result==r].drop_duplicates(["game_id","play_id"]).play_description.head(4).tolist())
m=p.play_description.str.contains("scrambl",case=False); print("desc scramble by result",pd.crosstab(p.pass_result,m).to_dict())
