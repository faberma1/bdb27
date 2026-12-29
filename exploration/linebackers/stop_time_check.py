import pandas as pd,numpy as np,sys
S=sys.argv[1];rng=np.random.default_rng(2);D="nfl-big-data-bowl-2027/";P=pd.read_csv(D+"players.csv").set_index("nfl_id");c=pd.read_csv(D+"combine_results.csv").drop_duplicates("nfl_id").set_index("nfl_id")
b=pd.read_csv("outputs/missed_sacks/four_bag_turn.csv");i=pd.read_parquet(S+"/ext_players.parquet").dropna(subset=["nfl_id","pfr_id"]);b["pfr_id"]=b.nfl_id.map(dict(zip(i.nfl_id.astype(float).astype(int),i.pfr_id)))
f=pd.read_parquet(S+"/lb_pfr18.parquet");f=f[f.game_type=="REG"].groupby("pfr_player_id")[["def_missed_tackles","def_tackles_combined"]].sum();b["m"]=b.pfr_id.map(f.def_missed_tackles);b["att"]=b.m+b.pfr_id.map(f.def_tackles_combined)
b["pos"]=b.nfl_id.map(P.nfl_position);b["wt"]=b.nfl_id.map(c.combine_weight);b["y24"]=(b.draft_year==2024)*1.;b["y25"]=(b.draft_year==2025)*1.;b["olb"]=(b.pos=="OLB")*1.;b["raw"]=b.m/b.att;b=b[b.att>=5]
def pc(d,ctl):
    w=np.sqrt(d.att.to_numpy(float));A=np.c_[np.ones(len(d)),d[ctl]]*w[:,None];r=lambda v:v*w-A@np.linalg.lstsq(A,v*w,rcond=None)[0];x,y=r(d.stop_time.to_numpy()),r(d.raw.to_numpy());o=np.corrcoef(x,y)[0,1];p=(1+sum(abs(np.corrcoef(rng.permutation(x),y)[0,1])>=abs(o) for _ in range(5000)))/5001;return o,p
E=b[b.pos.isin(["OLB","DE"])];I=b[b.pos.isin(["DT","NT"])];F=["wt","y24","y25","olb"]
for n,d,ctl in (("edge 10+ no controls",E[E.att>=10],[]),("edge 10+ weight/year/pos",E[E.att>=10],F),("edge 5+",E,F),("edge 20+",E[E.att>=20],F),("edge 30+",E[E.att>=30],F),("OLB only 10+",E[(E.att>=10)&(E.olb==1)],[]),("DE only 10+",E[(E.att>=10)&(E.olb==0)],[]),("+approach speed",E[E.att>=10],F+["approach"]),("INTERIOR 10+ (fresh group)",I[I.att>=10],["wt","y24","y25"])):print(f"{n:28s} n={len(d):2d} r={pc(d,ctl)[0]:+.2f} p={pc(d,ctl)[1]:.3f}")
d=E[E.att>=10];L=[pc(d.drop(k),F)[0] for k in d.index];print("drop-one range",round(min(L),2),round(max(L),2))
