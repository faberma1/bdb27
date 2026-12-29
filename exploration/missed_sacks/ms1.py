import pandas as pd,numpy as np,pyarrow.csv as pc,sys
S,yr=sys.argv[1],int(sys.argv[2]);D="nfl-big-data-bowl-2027/";K=["game_id","play_id","nfl_id"]
P=pd.read_csv(D+"players.csv");g=pd.read_csv(D+"games.csv");g=g[(g.season_type=="REG")&(g.season==yr)]
pp=pd.read_csv(D+"player_play.csv",low_memory=False,usecols=K+["lined_up_position","play_description","quarter","down","yards_to_go","possession_team","yardline_side","yardline_number","play_direction","pass_result","play_nullified_by_penalty","dropback_duration","unblocked_pressure","player_get_off","sack","tackle","assist","time_to_pressure","time_to_qb_hurry","coverage_assignment_at_snap","yards_gained"])
pp=pp[pp.game_id.isin(g.game_id)&pp.nfl_id.isin(P[P.nfl_position.isin(["DE","OLB","DT","NT"])].nfl_id)&pp.player_get_off.notna()&pp.pass_result.isin(["C","I","S","IN","R"])&pp.lined_up_position.isin(["EDGE","INTERIOR_LINE"])&(pp.coverage_assignment_at_snap.isna()|pp.coverage_assignment_at_snap.isin(["NO_ASSIGNMENT",""]))&(pp.play_nullified_by_penalty!="Y")]
t=pc.read_csv(f"{D}game_tracking_{yr}.csv",convert_options=pc.ConvertOptions(include_columns=K+["time","x","y","s","dir","event"],column_types={"time":"string"},null_values=["","NA"],strings_can_be_null=True)).to_pandas()
t=t.merge(pp[K],on=K); t["time"]=pd.to_datetime(t.time,format="ISO8601"); t=t.sort_values(K+["time"])
b=t[t.event=="ball_snap"].groupby(K).time.first().rename("t0"); t=t.join(b,on=K).dropna(subset=["t0"]); t["t"]=(t.time-t.t0).dt.total_seconds(); t=t[t.t>=-.05]
yn=pd.to_numeric(pp.yardline_number); own=np.where(pp.yardline_side==pp.possession_team,yn,100-yn); own=np.where(yn==50,50,own); pp["los"]=10+own; pp["flip"]=pp.play_direction=="left"
t=t.merge(pp[K+["los","flip"]],on=K); t["depth"]=t.los-np.where(t.flip,120-t.x,t.x); t["lat"]=np.where(t.flip,53.33-t.y,t.y)-26.665
t[K+["t","depth","lat","s","dir","event"]].to_parquet(f"{S}/ms_t{yr}.parquet"); pp["season"]=yr; pp.to_parquet(f"{S}/ms_p{yr}.parquet"); print(yr,len(pp),t[K].drop_duplicates().shape[0])
