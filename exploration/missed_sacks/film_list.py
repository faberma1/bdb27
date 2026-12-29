import pandas as pd,numpy as np,sys
S,O=sys.argv[1:3];D="nfl-big-data-bowl-2027/";K=["game_id","play_id","nfl_id"]
r=pd.read_parquet(O+"/rush_events.parquet").reset_index(); g=pd.read_csv(D+"games.csv"); P=pd.read_csv(D+"players.csv").set_index("nfl_id")
ub=r.unblocked_pressure.fillna(0)==1; m=r[r.press&~ub&~r.own&((r.turn90_10==1)|(r.back2==1))].copy(); print("misses",len(m))
m=m.drop_duplicates(["game_id","play_id"]) if False else m
a=[]
for pos,n in (("EDGE",20),("INTERIOR_LINE",10)):
    x=m[m.lined_up_position==pos].sample(frac=1,random_state=2027).drop_duplicates(["game_id","play_id"]); a.append(x.groupby("nfl_id").head(2).head(n))
m=pd.concat(a); pp=pd.read_csv(D+"player_play.csv",usecols=K+["quarter","game_clock","team_abbr","possession_team","down","yards_to_go"],low_memory=False); m=m.merge(pp,on=K).merge(g,on="game_id",suffixes=("","_g"))
t=pd.concat(pd.read_parquet(f"{S}/ms_t{y}.parquet") for y in (2023,2024,2025)).merge(m[K+["end"]],on=K); t=t[t.t<=t.end+.01]; i=t.loc[t.groupby(K).depth.idxmax()].set_index(K).t.rename("deepest_sec"); m=m.join(i,on=K)
print(list(m.columns)); m.to_pickle(S+"/film.pkl")
wk=next(c for c in m if c.startswith("week")); m["player"]=m.nfl_id.map(P.display_name)
f=pd.DataFrame(dict(season=m.season,week=m[wk],rusher_team=m.team_abbr,offense=m.possession_team,quarter=m.quarter,play=m.play_description,rusher=m.player,lined_up=m.lined_up_position.map({"EDGE":"edge","INTERIOR_LINE":"interior"}),result=m.kind.map({"pass":"throw","other sack":"teammate sack","scramble":"scramble"}),pressure_sec=m.time_to_pressure.round(1),deepest_point_sec=m.deepest_sec.round(1),play_end_sec=m.end.round(1),beat_his_man="",real_sack_chance="",qb_evaded_him="",notes="",game_id=m.game_id,play_id=m.play_id,nfl_id=m.nfl_id))
f=f.sort_values(["season","week","game_id","play_id"]).reset_index(drop=True); f.insert(0,"n",f.index+1); f.to_csv(O+"/film_review_30.csv",index=False)
print(f.iloc[:,:13].to_string(index=False,max_colwidth=70))
