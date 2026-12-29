import pandas as pd,numpy as np,nflreadpy as nfl,sys,os
S=sys.argv[1];rng=np.random.default_rng(1)
f=S+"/lb_stats.parquet"
if not os.path.exists(f): nfl.load_player_stats(list(range(2018,2026)),summary_level="week").write_parquet(f)
st=pd.read_parquet(f);tc=[x for x in st if "tackles_for_loss" in x or x=="def_sacks"];print("cols",tc)
ids=pd.read_parquet(S+"/ext_players.parquet")[["gsis_id","pfr_id"]].dropna().drop_duplicates("pfr_id")
co=pd.read_parquet(S+"/lb_combine.parquet").dropna(subset=["pfr_id"]).drop_duplicates("pfr_id")
a=pd.read_parquet(S+"/lb_pfr18.parquet");a=a[a.game_type=="REG"].drop_duplicates(["game_id","pfr_player_id"]).rename(columns={"pfr_player_id":"pfr_id"})
sn=pd.read_parquet(S+"/lb_snap18.parquet");sn=sn[(sn.game_type=="REG")&(sn.defense_snaps>0)].rename(columns={"pfr_player_id":"pfr_id"}).drop_duplicates(["game_id","pfr_id"])
z=sn[["game_id","season","week","pfr_id","player","position","defense_snaps"]].merge(a[["game_id","pfr_id","def_missed_tackles","def_tackles_combined","def_targets","def_pressures"]],on=["game_id","pfr_id"],how="left").fillna({k:0 for k in ("def_missed_tackles","def_tackles_combined","def_targets","def_pressures")})
z=z.merge(ids,on="pfr_id",how="left");st=st[st.season_type=="REG"].rename(columns={"player_id":"gsis_id"})
z=z.merge(st[["gsis_id","season","week"]+tc].drop_duplicates(["gsis_id","season","week"]),on=["gsis_id","season","week"],how="left").fillna({k:0 for k in tc})
z["sn"]=z.defense_snaps;z["m"]=z.def_missed_tackles;z["att"]=z.m+z.def_tackles_combined;z["tfl"]=np.maximum(z.def_tackles_for_loss-z.def_sacks,0)
d=z.groupby("pfr_id").agg(player=("player","last"),pos=("position",lambda s:s.mode()[0]),sn=("defense_snaps","sum"),m=("m","sum"),att=("att","sum"),tg=("def_targets","sum"),pr=("def_pressures","sum"),tfl=("tfl","sum"),y0=("season","mean")).reset_index().merge(co[["pfr_id","pos","season","wt","forty","vertical","cone","shuttle"]].rename(columns={"pos":"cpos","season":"dy"}),on="pfr_id")
lb=d[d.cpos.isin(["ILB","LB","OLB"])&d.pos.isin(["LB","ILB","OLB","MLB"])&(d.tg>d.pr)&(d.att>=50)];s=d[d.pos.isin(["S","FS","SS"])&(d.att>=50)];cb=d[d.pos.eq("CB")&(d.att>=50)]
def fit(X,s,n):
    X=(X-X.mean(0))/X.std(0);A=np.c_[np.ones(len(X)),X];B=np.zeros(A.shape[1]);B[0]=np.log(s.sum()/(n.sum()-s.sum()))
    for _ in range(30):
        p=1/(1+np.exp(-A@B));H=(A*(n*p*(1-p))[:,None]).T@A;q=np.linalg.solve(H,A.T@(s-n*p));B+=q
        if abs(q).max()<1e-8:break
    I=np.linalg.inv(H);e=A*(s-n*p)[:,None];return B[1],np.sqrt((I@(e.T@e)@I)[1,1]*len(s)/(len(s)-1))
def rep(lab,d,x,s,n):
    d=d.dropna(subset=[x,"wt"]);X=d[[x,"wt","y0","dy"]].to_numpy(float);a,b=d[s].to_numpy(float),d[n].to_numpy(float);B,e=fit(X,a,b);k=0
    r=X[:,1:];W=np.c_[np.ones(len(r)),r];h=W@np.linalg.lstsq(W,X[:,0],rcond=None)[0];res=X[:,0]-h
    for _ in range(1000):Z=X.copy();Z[:,0]=h+rng.permutation(res);k+=abs(fit(Z,a,b)[0])>=abs(B)
    print(f"   {lab:10s} players={len(d):3d} OR/SD slower {np.exp(B):.3f} [{np.exp(B-1.96*e):.3f}, {np.exp(B+1.96*e):.3f}] shuffle p={(k+1)/1001:.3f} (SD {d[x].std():.2f})")
def reli(z,d,s,n,mn):
    u=z[z.pfr_id.isin(d.pfr_id)];R=[]
    for _ in range(200):
        h=u.assign(r=rng.random(len(u))).groupby("pfr_id").r.rank().astype(int)%2;a=u.assign(h=h).groupby(["pfr_id","h"])[[s,n]].sum().unstack();a=a[a[n].min(axis=1)>=mn];R.append(np.corrcoef(a[s][0]/a[n][0],a[s][1]/a[n][1])[0,1])
    q=d[s].sum()/d[n].sum();g=lambda v:((v-d[n]*q)**2/(d[n]*q*(1-q))).mean();o=g(d[s]);w=np.array([g(rng.binomial(d[n].astype(int),q)) for _ in range(2000)]);print(f"   rate {q:.3f}; split-half r={np.median(R):.2f} [{np.quantile(R,.05):.2f}, {np.quantile(R,.95):.2f}] n={len(a)}; spread {o:.2f} vs luck 1.00 p={(w>=o).mean():.4f}")
for lab,g in (("OFF-BALL LB",lb),("SAFETY",s),("CORNER",cb)):
    print(f"\n{lab} players {len(g)} missed {int(g.m.sum())} of {int(g.att.sum())}; e.g. {g.sort_values('sn',ascending=False).player.head(8).tolist()}")
    for nm,x,n,mn in (("missed-tackle rate","m","att",25),("tackles for loss per snap","tfl","sn",200)):
        print("  ",nm.upper());reli(z,g,x,n,mn)
        for v in ("shuttle","cone","forty"):rep(v,g,v,x,n)
d.to_csv("outputs/linebackers/player_table.csv",index=False)
print("\nYEAR TO YEAR missed-tackle rate (25+ attempts both seasons), rates centred by season")
for lab,g in (("LB",lb),("S",s),("CB",cb)):
    y=z[z.pfr_id.isin(g.pfr_id)].groupby(["pfr_id","season"])[["m","att"]].sum().reset_index();y=y[y.att>=25];y["r"]=y.m/y.att;y["r"]-=y.groupby("season").m.transform("sum")/y.groupby("season").att.transform("sum")
    p=y.merge(y.assign(season=y.season-1),on=["pfr_id","season"],suffixes=("","_n"));i=p.pfr_id.unique();ix={k:v.index.to_numpy() for k,v in p.groupby("pfr_id")};b=[np.corrcoef(*p.loc[np.concatenate([ix[k] for k in rng.choice(i,len(i))]),["r","r_n"]].to_numpy().T)[0,1] for _ in range(400)]
    print(f"   {lab}: r={p.r.corr(p.r_n):.2f} [{np.quantile(b,.025):.2f}, {np.quantile(b,.975):.2f}] pairs={len(p)} players={len(i)}; corr with weight {(g.m/g.att).corr(g.wt):.2f}")
print("LB joining check: classified LB with no PFR rows",(lb.att==0).sum(),"| shuttle ran vs skipped, mean missed rate",[(round(k.m.sum()/k.att.sum(),3),len(k)) for k in (lb[lb.shuttle.notna()],lb[lb.shuttle.isna()])])
P=pd.read_csv("nfl-big-data-bowl-2027/players.csv");i=pd.read_parquet(S+"/ext_players.parquet")[["nfl_id","pfr_id"]].dropna();i=i[i.nfl_id.astype(float).astype(int).isin(P.nfl_id)].pfr_id
print("tracked in competition data: S",s.pfr_id.isin(i).sum(),"CB",cb.pfr_id.isin(i).sum(),"LB",lb.pfr_id.isin(i).sum())
