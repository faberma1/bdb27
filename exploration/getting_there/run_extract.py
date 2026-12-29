import pandas as pd,numpy as np,pyarrow.csv as pc,sys
S,y=sys.argv[1],int(sys.argv[2]);D="nfl-big-data-bowl-2027/";K=["game_id","play_id","nfl_id"]
P=pd.read_csv(D+"players.csv").set_index("nfl_id");g=pd.read_csv(D+"games.csv");g=g[(g.season_type=="REG")&(g.season==y)]
p=pd.read_csv(D+"player_play.csv",low_memory=False,usecols=K+["lined_up_position","play_description","down","yards_to_go","possession_team","yardline_side","yardline_number","play_direction","pass_result","play_nullified_by_penalty","yards_gained","tackle","assist","tackle_for_loss"])
p=p[p.game_id.isin(g.game_id)&p.pass_result.isna()&p.nfl_id.map(P.nfl_position).isin(["DE","OLB","DT","NT"])&(p.play_nullified_by_penalty!="Y")&p.play_description.str.contains("left end|right end|left tackle|right tackle|left guard|right guard|up the middle",na=False)&~p.play_description.str.contains("scrambles|kneel|pass |punt|field goal",na=False)&p.lined_up_position.isin(["EDGE","INTERIOR_LINE"])]
t=pc.read_csv(f"{D}game_tracking_{y}.csv",convert_options=pc.ConvertOptions(include_columns=K+["time","x","y","event"],column_types={"time":"string"},null_values=["","NA"],strings_can_be_null=True)).to_pandas().merge(p[K],on=K)
t["time"]=pd.to_datetime(t.time,format="ISO8601"); f=lambda e:t[t.event.isin(e)].groupby(K).time.min()
t=t.join(f(["ball_snap"]).rename("t0"),on=K).join(f(["first_contact","tackle","out_of_bounds","touchdown","fumble"]).rename("te"),on=K).dropna(subset=["t0","te"])
yn=pd.to_numeric(p.yardline_number);own=np.where(yn==50,50,np.where(p.yardline_side==p.possession_team,yn,100-yn));p["los"]=10+own
t=t.merge(p[K+["los","play_direction"]],on=K);t["depth"]=t.los-np.where(t.play_direction=="left",120-t.x,t.x);t["s"]=(t.time-t.t0).dt.total_seconds()
t["lat"]=np.where(t.play_direction=="left",53.33-t.y,t.y)-26.665;z0=t[t.s>=0].sort_values(K+["s"]).groupby(K).agg(depth0=("depth","first"),lat0=("lat","first")).reset_index();p=p.merge(z0,on=K);w=t[(t.s>=0)&(t.time<=t.te)&(t.s<=3)]; p=p.merge(w.groupby(K).agg(maxd=("depth","max"),endd=("depth","last"),dur=("s","max")).reset_index(),on=K); p["season"]=y; p.to_parquet(f"{S}/runB{y}.parquet"); print(y,len(p),"median time to contact",p.dur.median())
