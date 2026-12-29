import nflreadpy as nfl,pandas as pd,numpy as np,sys,os
S=sys.argv[1]; O="outputs/missed_sacks/"; f=S+"/ext_pbp.parquet"
if not os.path.exists(f): nfl.load_pbp([2023,2024,2025]).select(["old_game_id","game_id","play_id","qb_scramble","qb_hit","qb_hit_1_player_id","qb_hit_2_player_id"]).write_parquet(f)
r=pd.read_parquet(O+"rush_events.parquet").reset_index(); n0=len(r)
b=pd.read_parquet(f).rename(columns={"game_id":"nv"}); b["game_id"]=b.old_game_id.astype(int); b["play_id"]=b.play_id.astype(int)
r=r.merge(b.drop(columns="old_game_id"),on=["game_id","play_id"],how="left")
c=pd.read_parquet(S+"/ext_ftn.parquet")[["nflverse_game_id","nflverse_play_id","is_qb_out_of_pocket","is_throw_away"]].rename(columns={"nflverse_game_id":"nv","nflverse_play_id":"play_id"}).drop_duplicates(["nv","play_id"]); c["play_id"]=c.play_id.astype(int)
r=r.merge(c,on=["nv","play_id"],how="left"); assert len(r)==n0
P=pd.read_parquet(S+"/ext_players.parquet")[["nfl_id","gsis_id","pfr_id"]].dropna(subset=["nfl_id"]); P["nfl_id"]=P.nfl_id.astype(float).astype(int); r=r.merge(P.drop_duplicates("nfl_id"),on="nfl_id",how="left"); assert len(r)==n0
print("matched pbp",r.nv.notna().mean().round(3),"charting",r.is_qb_out_of_pocket.notna().mean().round(3))
r["oop"]=r.is_qb_out_of_pocket.astype("float"); r["hit"]=(r.gsis_id.notna()&((r.gsis_id==r.qb_hit_1_player_id)|(r.gsis_id==r.qb_hit_2_player_id))).astype(int)
r["ub"]=r.unblocked_pressure.fillna(0)==1; r["miss"]=(r.press&~r.ub&~r.own&((r.turn90_10==1)|(r.back2==1))).astype(int); r["opr"]=(r.press&~r.ub&~r.own&(r.miss==0)).astype(int)
q=r[r.press&~r.ub&~r.own&r.oop.notna()].copy(); q["bin"]=pd.cut(q.end,[0,3,3.5,4,4.5,5,6,7,30]); w=q[q.miss==1].bin.value_counts(normalize=True)
def adj(d,v): g=d.groupby("bin",observed=False)[v].mean(); return round(100*(g*w).sum()/w[g.notna()].sum(),1)
rng=np.random.default_rng(1); gi,G=pd.factorize(q.game_id); bi=q.bin.cat.codes.to_numpy(); nb=len(q.bin.cat.categories); W=w.reindex(q.bin.cat.categories).to_numpy()
def cell(val):  # game x flagged x length-bin totals, so each resample is a weighted sum
    a=np.zeros((len(G),2,nb)); np.add.at(a,(gi,q.miss.to_numpy(),bi),val); return a
N=cell(np.ones(len(q)))
for v in ("oop","hit"):
    V=cell(q[v].to_numpy(float)); x=[]
    for _ in range(4000):
        k=np.bincount(rng.integers(len(G),size=len(G)),minlength=len(G)); n=np.tensordot(k,N,1); y=np.tensordot(k,V,1)
        with np.errstate(all="ignore"): m_=y/n
        ok=n>0; x.append(100*((np.where(ok[1],m_[1],0)*W).sum()/(W*ok[1]).sum()-(np.where(ok[0],m_[0],0)*W).sum()/(W*ok[0]).sum()))
    print(v,"raw flagged/other",(100*q.groupby("miss")[v].mean()).round(1).to_dict(),"length-matched: flagged",adj(q[q.miss==1],v),"other",adj(q[q.miss==0],v),"diff 95%",np.percentile(x,[2.5,97.5]).round(1))
m=q[q.miss==1]; print("flagged n",len(m)); print(m.groupby(["turn90_10","back2"]).agg(n=("oop","size"),oop=("oop","mean"),hit=("hit","mean")).round(2))
m=m.assign(tier=np.select([m.hit==1,m.oop==1],["hit QB","QB left pocket, not hit"],"QB stayed in pocket")); print(pd.crosstab(m.tier,[m.lined_up_position],margins=True)); print(pd.crosstab(m.tier,m.kind)); m.drop(columns="bin").to_parquet(O+"flagged_checked.parquet")
# player-game missed tackles
a=pd.read_parquet(S+"/ext_pfr.parquet")[["game_id","pfr_player_id","def_missed_tackles","def_tackles_combined"]].rename(columns={"game_id":"nv","pfr_player_id":"pfr_id"}).drop_duplicates(["nv","pfr_id"])
r["fescape"]=((r.miss==1)&(r.hit==0)&(r.oop==1)).astype(int); r["fother"]=r.miss-r.fescape
g=r.groupby(["nfl_id","pfr_id","nv"]).agg(miss=("miss","sum"),opr=("opr","sum"),own=("own","sum"),fescape=("fescape","sum"),fother=("fother","sum"),rush=("miss","size")).reset_index().merge(a,on=["nv","pfr_id"],how="inner"); print("player-games",len(g),"of",r.groupby(["nfl_id","nv"]).ngroups,"mean missed tackles",g.def_missed_tackles.mean().round(2)); print(g.groupby(g.miss.clip(upper=2)).def_missed_tackles.agg(["size","mean"]).round(2))
def fe(X):
    d=g[["nfl_id","def_missed_tackles"]+X].astype(float); z=d[["def_missed_tackles"]+X]-d.groupby("nfl_id")[["def_missed_tackles"]+X].transform("mean"); A=z[X].to_numpy(); y=z.def_missed_tackles.to_numpy(); I=np.linalg.inv(A.T@A); B=I@A.T@y; e=y-A@B; M=sum(np.outer(s,s) for s in [A[i].T@e[i] for i in g.groupby("nfl_id").indices.values()]); V=I@M@I
    for n,bb,s in zip(X,B,np.sqrt(np.diag(V))): print(f"   {n:22s} {bb:+.3f} se {s:.3f} t {bb/s:.1f}")
    return B,V
print("extra missed tackles per event, same player"); 
B,V=fe(["miss","opr","own","rush","def_tackles_combined"]); print("   miss minus other pressure",round(B[0]-B[1],3),"t",round((B[0]-B[1])/np.sqrt(V[0,0]+V[1,1]-2*V[0,1]),1)); fe(["fescape","fother","opr","own","rush","def_tackles_combined"])
print("\n--- unmatched player-games")
al=r.groupby(["nfl_id","nv"]).agg(miss=("miss","sum"),opr=("opr","sum"),own=("own","sum"),fescape=("fescape","sum"),fother=("fother","sum"),rush=("miss","size"),pfr_id=("pfr_id","first")).reset_index()
print("no pfr id: player-games",al.pfr_id.isna().sum(),"players",al[al.pfr_id.isna()].nfl_id.nunique(),"of",al.nfl_id.nunique()); print("game absent from pfr",(~al.nv.isin(a.nv)).sum())
z=al.merge(a,on=["nv","pfr_id"],how="left"); u=z[z.pfr_id.notna()]; print("has id, no row:",u.def_missed_tackles.isna().sum(),"| own sacks in those",u[u.def_missed_tackles.isna()].own.sum(),"pressures",u[u.def_missed_tackles.isna()].opr.sum(),"flagged",u[u.def_missed_tackles.isna()].miss.sum())
print("pfr ids never seen in pfr data:",u[~u.pfr_id.isin(a.pfr_id)].nfl_id.nunique()); N=pd.read_csv("nfl-big-data-bowl-2027/players.csv").set_index("nfl_id").display_name
print("examples no id:",N.reindex(al[al.pfr_id.isna()].nfl_id.unique()[:8]).tolist())
raw=pd.read_parquet(S+"/ext_pfr.parquet"); nm=lambda s:s.str.lower().str.replace(r"[^a-z ]","",regex=True).str.replace(r" (jr|sr|ii|iii|iv)$","",regex=True).str.strip()
raw["k"]=nm(raw.pfr_player_name); raw=raw.rename(columns={"game_id":"nv"}).drop_duplicates(["nv","k"]); al["k"]=nm(al.nfl_id.map(N)); g=al.merge(raw[["nv","k","def_missed_tackles","def_tackles_combined"]],on=["nv","k"],how="left"); print("matched by name+game",g.def_missed_tackles.notna().mean().round(3))
full=g; seen=full.k.isin(raw.k)
for lab,d in (("name matched only",full[full.def_missed_tackles.notna()]),("no row counted as zero",full[seen].fillna({"def_missed_tackles":0,"def_tackles_combined":0}))):
    g=d.reset_index(drop=True); print(lab,len(g),"mean by flagged 0/1/2+",g.groupby(g.miss.clip(upper=2)).def_missed_tackles.mean().round(3).tolist()); B,V=fe(["miss","opr","own","rush"]); print("   miss minus other pressure",round(B[0]-B[1],3),"t",round((B[0]-B[1])/np.sqrt(V[0,0]+V[1,1]-2*V[0,1]),1)); fe(["fescape","fother","opr","own","rush"])
