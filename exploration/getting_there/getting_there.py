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
print("true edges",len(true));out={}
for l,d in (("PASS pressure (blocked)",p),("RUN 2+ yd into backfield",u)):
    print(f"\n{l}: snaps {len(d)} players {d.nfl_id.nunique()} rate {d.y.mean():.1%}; tracked players per team {d.groupby('team_abbr').nfl_id.nunique().mean():.1f}");print("  raw           ",split(d,d.y.to_numpy()));a=res(d,"y",False);b=res(d,"y",True);print("  alignment/situation adjusted",split(d,a));print("  + team removed",split(d,b));print("  looser/faster version, adjusted",split(d,res(d,"fast",False)));print("  odd: year to next year ",end="")
    q=d.assign(a=a).groupby(["nfl_id","season"]).a.agg(["mean","size"]).reset_index();q=q[q["size"]>=60];j=q.merge(q.assign(season=q.season-1),on=["nfl_id","season"]);print(round(j.mean_x.corr(j.mean_y),2),"pairs",len(j))
    k=d.assign(a=a,b=b).groupby("nfl_id").agg(n=("a","size"),rate=("y","mean"),adj=("a","mean"),adj_team=("b","mean"));k["name"]=k.index.map(P.display_name);out[l[:4].strip()]=k;print(k[k.n>=100].sort_values("adj",ascending=False).iloc[np.r_[:5,-4:0]].round(3).to_string(index=False))
j=out["PASS"].join(out["RUN"],lsuffix="_pass",rsuffix="_run",how="inner");j=j[(j.n_pass>=60)&(j.n_run>=60)];print("\nplayers with both",len(j),"pass vs run r",round(j.adj_pass.corr(j.adj_run),2));j.to_csv("outputs/getting_there/player_getting_there.csv")
g=u.assign(a=res(u,"y",False));stop=((u.tackle.fillna(0)>0)|(u.assist.fillna(0)>0))&(u.yards_gained<=0);print("run stop rate in vs not in backfield",round(stop[u.y==1].mean(),3),round(stop[u.y==0].mean(),3))
