import pandas as pd,numpy as np,sys
S=sys.argv[1];rng=np.random.default_rng(4);D="nfl-big-data-bowl-2027/";P=pd.read_csv(D+"players.csv").set_index("nfl_id");c=pd.read_csv(D+"combine_results.csv").drop_duplicates("nfl_id").set_index("nfl_id")
a=pd.read_parquet("outputs/reliability/attempts.parquet");a["p"]=a.nfl_id.map(P.nfl_position).map({"DE":"EDGE","OLB":"EDGE","DT":"IDL","NT":"IDL","CB":"CB","SS":"S","FS":"S","DB":"S","ILB":"S","MLB":"S"})
a=a[a.p.notna()&a.drill.isin(["SHORT_SHUTTLE","THREE_CONE_DRILL"])];lo=a.drill.map({"SHORT_SHUTTLE":39,"THREE_CONE_DRILL":63});print("attempts",len(a),"full",(a.frames>=lo).sum());a=a[a.frames>=lo]
M=["peak_brake","peak_turn","top_speed"];k=a.groupby(["drill","nfl_id"])[M].mean().reset_index()
for m in M:k[m]=k.groupby("drill")[m].transform(lambda v:(v-v.mean())/v.std())
w=k.pivot(index="nfl_id",columns="drill",values="peak_brake");print("shuttle vs cone braking r",round(w.corr().iloc[0,1],2),"n",len(w.dropna()))
d=k.groupby("nfl_id")[M].mean();d["cone_b"]=w.THREE_CONE_DRILL;d["shut_b"]=w.SHORT_SHUTTLE
for n,q in (("cone_t","three_cone"),("shut_t","short_shuttle")):d[n]=-pd.Series(d.index.map(c[q]),d.index)
z=lambda v:(v-v.mean())/v.std();d["official"]=pd.concat([z(d.cone_t),z(d.shut_t)],axis=1).mean(axis=1);d["wt"]=d.index.map(c.combine_weight);d["pos"]=d.index.map(a.drop_duplicates("nfl_id").set_index("nfl_id").p);y=d.index.map(P.draft_year);d["y24"]=(y==2024)*1.;d["y25"]=(y==2025)*1.
for q in ("EDGE","CB","S"):d["is"+q]=(d.pos==q)*1.
i=pd.read_parquet(S+"/ext_players.parquet").dropna(subset=["nfl_id","pfr_id"]);d["pfr"]=d.index.map(dict(zip(i.nfl_id.astype(float).astype(int),i.pfr_id)))
h=pd.read_parquet(S+"/lb_pfr18.parquet");h=h[h.season>=2023];f=pd.read_parquet(S+"/pfr26.parquet");t=pd.concat([h,f]);t=t[t.game_type=="REG"]
def use(t,mn=10):
    g=t.groupby("pfr_player_id")[["def_missed_tackles","def_tackles_combined"]].sum();e=d.copy();e["m"]=e.pfr.map(g.def_missed_tackles);e["att"]=e.m+e.pfr.map(g.def_tackles_combined);return e[e.att>=mn]
def fit(X,s,n):
    X=(X-X.mean(0))/np.where(X.std(0)>0,X.std(0),1);A=np.c_[np.ones(len(X)),X[:,X.std(0)>0]];B=np.zeros(A.shape[1]);B[0]=np.log(s.sum()/(n.sum()-s.sum()))
    for _ in range(40):
        p=1/(1+np.exp(-A@B));H=(A*(n*p*(1-p))[:,None]).T@A;q=np.linalg.solve(H,A.T@(s-n*p));B+=q
        if abs(q).max()<1e-8:break
    I=np.linalg.inv(H);e=A*(s-n*p)[:,None];return B[1],np.sqrt((I@(e.T@e)@I)[1,1]*len(s)/(len(s)-1))
F=["wt","y24","y25","isEDGE","isCB","isS"]
def rep(l,e,x="peak_brake",ctl=F,perm=2000):
    e=e.dropna(subset=[x]+ctl);keep=[]
    for q in ctl:
        if np.linalg.matrix_rank(np.c_[np.ones(len(e)),e[keep+[q]]])==len(keep)+2:keep.append(q)
    ctl=keep
    if len(e)<len(ctl)+10:print(f"{l:38s} n={len(e)} too few");return
    X=e[[x]+ctl].to_numpy(float);s,n=e.m.to_numpy(float),e.att.to_numpy(float);B,se=fit(X,s,n);W=np.c_[np.ones(len(X)),X[:,1:]];hh=W@np.linalg.lstsq(W,X[:,0],rcond=None)[0];r=X[:,0]-hh;v=[]
    for _ in range(perm):Z=X.copy();Z[:,0]=hh+rng.permutation(r);v.append(fit(Z,s,n)[0])
    print(f"{l:38s} n={len(e):2d} missed {int(s.sum())}/{int(n.sum())} OR/SD better {np.exp(B):.2f} [{np.exp(B-1.96*se):.2f}, {np.exp(B+1.96*se):.2f}] p={(1+(abs(np.array(v))>=abs(B)).sum())/(perm+1):.3f}")
e=use(t);print(e.pos.value_counts().to_dict());rep("MAIN braking, all defenders 2023-26",e)
for q in (["EDGE","IDL"],["CB","S"]):rep("  "+"+".join(q),e[e.pos.isin(q)])
rep("  3-cone braking only",e,"cone_b");rep("  shuttle braking only",e,"shut_b");rep("  20+ attempts",use(t,20));rep("  2023-25",use(h[h.game_type=="REG"]));rep("  2026 only",use(f[f.game_type=="REG"],5))
s=e.dropna(subset=["official"]);print("with official time",len(s),"corr braking vs official",round(s.peak_brake.corr(s.official),2));rep("  official cone/shuttle time",s,"official");rep("  braking, same players",s);rep("  braking with official time fixed",s,ctl=F+["official"])
rep("  sharpest turning",e,"peak_turn");rep("  drill top speed",e,"top_speed")
for q,g in e.groupby(pd.qcut(e.peak_brake,3,labels=["softest","middle","hardest"]),observed=True):print("   ",q,len(g),f"{g.m.sum()/g.att.sum():.1%}")
x=z(e.peak_brake);p0=e.m.sum()/e.att.sum()
for o in (1.15,1.3):
    k=0
    for _ in range(300):
        m=rng.binomial(e.att.astype(int),np.clip(p0*np.exp(-np.log(o)*x),0,.9)).astype(float);ctl=[q for q in F if e[q].std()>0];B,se=fit(e[["peak_brake"]+ctl].to_numpy(float),m,e.att.to_numpy(float));k+=abs(B/se)>1.96
    print(f"chance of detecting OR {1/o:.2f}: {k/300:.0%}")
