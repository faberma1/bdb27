import pandas as pd,numpy as np,sys
S=sys.argv[1];rng=np.random.default_rng(1);K=["game_id","play_id","nfl_id"];Y=(2023,2024,2025);P=pd.read_csv("nfl-big-data-bowl-2027/players.csv").set_index("nfl_id")
r=pd.read_parquet("outputs/missed_sacks/rush_events.parquet").reset_index();sh=r.groupby("nfl_id").lined_up_position.agg(lambda s:(s=="EDGE").mean());true=sh[sh>=.7].index
m=pd.concat(pd.read_parquet(f"{S}/ms_p{y}.parquet",columns=K+["down","yards_to_go","season","possession_team"]) for y in Y);t0=pd.concat(pd.read_parquet(f"{S}/ms_t{y}.parquet",columns=K+["t","depth","lat"]) for y in Y).sort_values(K+["t"]).groupby(K).agg(depth0=("depth","first"),lat0=("lat","first")).reset_index()
tm=pd.concat(pd.read_csv("nfl-big-data-bowl-2027/player_play.csv",usecols=K+["team_abbr"],chunksize=200000));p=r[r.nfl_id.isin(true)&(r.lined_up_position=="EDGE")].merge(m,on=K).merge(t0,on=K).merge(tm,on=K);p=p[~(p.press&(p.unblocked_pressure.fillna(0)==1))];p["y"]=p.press*1.;p["fast"]=(p.press&(p.time_to_pressure<=3))*1.
u=pd.concat(pd.read_parquet(f"{S}/runB{y}.parquet") for y in Y).merge(tm,on=K);u=u[u.nfl_id.isin(true)&(u.lined_up_position=="EDGE")];u["y"]=(u.maxd>=2)*1.;u["fast"]=(u.maxd>=1)*1.
def dm(d,team,own=False):
    q=pd.get_dummies(pd.DataFrame(dict(dn=d.down.astype(str),se=d.season.astype(str),**({"tm":d.team_abbr} if team else {}))),drop_first=True).astype(float);x=d.lat0.abs();q["w"]=x;q["w2"]=x**2;q["d0"]=d.depth0;q["yt"]=d.yards_to_go.clip(upper=20);q["sd"]=(d.lat0>0)*1.;return np.c_[np.ones(len(d)),q.fillna(q.mean())]
def res(d,y,team):X=dm(d,team);return d[y].to_numpy()-X@np.linalg.lstsq(X,d[y].to_numpy(),rcond=None)[0]
def split(d,v,mn=40):
    g=d.assign(v=v).groupby(["nfl_id","game_id"]).v.agg(["sum","size"]).reset_index();R=[]
    for _ in range(400):
        h=g.assign(u=rng.random(len(g))).groupby("nfl_id").u.rank().astype(int)%2;a=g.assign(h=h).groupby(["nfl_id","h"])[["sum","size"]].sum().unstack();a=a[(a["size"].min(axis=1)>=mn)&a["size"].notna().all(axis=1)];R.append(np.corrcoef(a["sum"][0]/a["size"][0],a["sum"][1]/a["size"][1])[0,1])
    return f"{np.median(R):.2f} [{np.quantile(R,.05):.2f}, {np.quantile(R,.95):.2f}] n={len(a)}"

ids=pd.read_parquet(S+"/ext_players.parquet").dropna(subset=["nfl_id","pfr_id"]);ids=dict(zip(ids.nfl_id.astype(float).astype(int),ids.pfr_id))
a=pd.read_parquet(S+"/lb_pfr18.parquet");a=a[(a.game_type=="REG")&(a.season>=2023)][["game_id","pfr_player_id","def_pressures"]].drop_duplicates(["game_id","pfr_player_id"])
n=pd.read_parquet(S+"/lb_snap18.parquet");n=n[(n.game_type=="REG")&(n.season>=2023)&(n.defense_snaps>0)&n.position.isin(["DE","DT","NT","DL","LB","OLB","ILB"])].merge(a,on=["game_id","pfr_player_id"],how="left").fillna({"def_pressures":0})
g=n.groupby(["season","team","pfr_player_id"])[["def_pressures","defense_snaps"]].sum().reset_index();T=g.groupby(["season","team"])[["def_pressures","defense_snaps"]].transform("sum");g["mate"]=(T.def_pressures-g.def_pressures)/(T.defense_snaps-g.defense_snaps);g=g.sort_values("defense_snaps").drop_duplicates(["season","pfr_player_id"],keep="last")
p["pfr"]=p.nfl_id.map(ids);p=p.merge(g[["season","pfr_player_id","mate"]].rename(columns={"pfr_player_id":"pfr"}),on=["season","pfr"],how="left");print("teammate rate found",round(p.mate.notna().mean(),3));p=p[p.mate.notna()].reset_index(drop=True)
A=res(p,"y",False);print("PASS adjusted",split(p,A));x=p.mate-p.mate.mean();b=(x*A).sum()/(x*x).sum();print("PASS adjusted + teammates' pressure rate",split(p,A-b*x),"slope",round(b,2))
t=n.groupby("pfr_player_id").team.nunique();mv=[i for i in true if t.get(ids.get(i),0)>1];print("true edges with 2+ teams",len(mv))
def sim(d,sdp,sdt,reps=60):
    X0,X1=dm(d,False),dm(d,True);Q0,Q1=np.linalg.pinv(X0),np.linalg.pinv(X1);base=np.full(len(d),d.y.mean());pi,pc=pd.factorize(d.nfl_id);ti,tc=pd.factorize(d.team_abbr);R=[[],[]]
    for _ in range(reps):
        y=(rng.random(len(d))<np.clip(base+rng.normal(0,sdp,len(pc))[pi]+rng.normal(0,sdt,len(tc))[ti],.005,.95))*1.
        for k,(X,Q) in enumerate(((X0,Q0),(X1,Q1))):
            v=y-X@(Q@y);g=pd.DataFrame(dict(i=pi,g=d.game_id.to_numpy(),v=v)).groupby(["i","g"]).v.agg(["sum","size"]).reset_index();h=g.assign(u=rng.random(len(g))).groupby("i").u.rank().astype(int)%2;a=g.assign(h=h).groupby(["i","h"])[["sum","size"]].sum().unstack();a=a[(a["size"].min(axis=1)>=40)&a["size"].notna().all(axis=1)];R[k].append(np.corrcoef(a["sum"][0]/a["size"][0],a["sum"][1]/a["size"][1])[0,1])
    return [f"{np.median(q):.2f} ({np.quantile(q,.05):.2f} to {np.quantile(q,.95):.2f})" for q in R]
u=u.reset_index(drop=True)
print("SIMULATION: split-half before / after team removal");print(" pass, all PLAYER skill",sim(p,.03,0));print(" pass, all TEAM",sim(p,0,.03));print(" run, all PLAYER skill",sim(u,.09,0));print(" run, all TEAM",sim(u,0,.09))
