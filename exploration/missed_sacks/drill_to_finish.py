import pandas as pd,numpy as np,sys
S=sys.argv[1];O="outputs/missed_sacks/"; rng=np.random.default_rng(1)
P=pd.read_csv("nfl-big-data-bowl-2027/players.csv").set_index("nfl_id")
b=pd.read_csv(S+"/bag_turn_all.csv"); bad=b.turn_total.isna()|(b.approach<2)|(b.ymin>-1)|(b.turn_total<.8); print("unusable drill reads dropped:",[(P.display_name[i],P.nfl_position[i]) for i in b[bad].nfl_id]); b=b[~bad]; b.to_csv(O+"four_bag_turn.csv",index=False)
c=pd.read_csv("nfl-big-data-bowl-2027/combine_results.csv").drop_duplicates("nfl_id").set_index("nfl_id")
r=pd.read_parquet(O+"rush_events.parquet").reset_index(); r=r[r.press&(r.unblocked_pressure.fillna(0)!=1)]
f=pd.read_parquet(O+"flagged_checked.parquet"); f=f[f.tier=="QB left pocket, not hit"]; key=set(zip(f.game_id,f.play_id,f.nfl_id)); r["evaded"]=[int(k in key) for k in zip(r.game_id,r.play_id,r.nfl_id)]
r["sacked"]=r.own.astype(int); r["inter"]=(r.lined_up_position!="EDGE").astype(int)
r["bag"]=r.nfl_id.map(b.set_index("nfl_id").turn_total); r["yr"]=r.nfl_id.map(P.draft_year); r["y24"]=(r.yr==2024)*1; r["y25"]=(r.yr==2025)*1
for k in ("three_cone","short_shuttle","ten_yd_split","forty"): r[k]=r.nfl_id.map(c[k])
r["weight"]=r.nfl_id.map(c.combine_weight); r["ttp"]=r.time_to_pressure; print("pressures",len(r),"sacks",r.sacked.sum(),"evaded",r.evaded.sum(),"players",r.nfl_id.nunique(),"weight missing",r.weight.isna().sum())
def fit(X,Y,cl=None):
    X=(X-X.mean(0))/np.where(X.std(0)>0,X.std(0),1); X=X[:,X.std(0)>0]; A=np.c_[np.ones(len(X)),X]; B=np.zeros(A.shape[1])
    for _ in range(40):
        p=1/(1+np.exp(-A@B)); H=(A*(p*(1-p))[:,None]).T@A; s=np.linalg.solve(H,A.T@(Y-p)); B+=s
        if abs(s).max()<1e-8: break
    if cl is None: return B[1]
    I=np.linalg.inv(H); g=pd.DataFrame(A*(Y-p)[:,None]).groupby(cl).sum().to_numpy(); G=len(g); return B[1],np.sqrt((I@(g.T@g)@I)[1,1]*G/(G-1))
C=["weight","ttp","inter","y24","y25"]
def rep(lab,d,x,y="sacked",ctl=C,perm=1000):
    d=d.dropna(subset=[x]+ctl); Y=d[y].to_numpy(float); n=d.nfl_id.nunique()
    if n<12: print(f"{lab:42s} players={n} too few"); return
    B,s=fit(d[[x]+ctl].to_numpy(float),Y,d.nfl_id.to_numpy())
    pl=d.groupby("nfl_id").agg(v=(x,"first"),i=("inter","mean")); pl["g"]=pl.i>.5; cnt=0; code=pl.index.get_indexer(d.nfl_id); M=d[[x]+ctl].to_numpy(float)
    for _ in range(perm):
        v=pl.v.to_numpy().copy()
        for g in (True,False): ix=np.where(pl.g==g)[0]; v[ix]=v[rng.permutation(ix)]
        M[:,0]=v[code]; cnt+=abs(fit(M,Y))>=abs(B)
    print(f"{lab:42s} players={n:2d} pressures={len(d):4d} events={int(Y.sum()):3d} OR/SD {np.exp(B):.2f} [{np.exp(B-1.96*s):.2f}, {np.exp(B+1.96*s):.2f}] shuffle p={(cnt+1)/(perm+1):.3f}")
print("\nSACK given pressure (slower time should give OR below 1)")
rep("MAIN four-bag turn",r,"bag")
for g,l in ((0,"edge"),(1,"interior")): rep("  four-bag turn, "+l,r[r.inter==g],"bag")
for x in ("three_cone","short_shuttle"):
    rep(x,r,x)
    for g,l in ((0,"edge"),(1,"interior")): rep(f"  {x}, "+l,r[r.inter==g],x)
print("\nQB EVADED HIM given pressure (slower should give OR above 1)")
for x in ("bag","three_cone","short_shuttle"): rep(x,r,x,"evaded")
print("\nSACK vs EVADED only"); q=r[(r.sacked==1)|(r.evaded==1)]
for x in ("bag","three_cone","short_shuttle"): rep(x,q,x)
print("\nComparison: straight-line"); rep("ten_yd_split",r,"ten_yd_split"); rep("forty",r,"forty")
n=r.groupby("nfl_id").agg(n=("sacked","size"),s=("sacked","sum"),e=("evaded","sum")); 
A=np.c_[np.ones(len(r)),r[["ttp","inter"]]].astype(float); B=np.zeros(3); Y=r.sacked.to_numpy(float)
for _ in range(30): p=1/(1+np.exp(-A@B)); B+=np.linalg.solve((A*(p*(1-p))[:,None]).T@A,A.T@(Y-p))
def chi(y): d=pd.DataFrame(dict(i=r.nfl_id.to_numpy(),o=y,p=p,v=p*(1-p))).groupby("i").sum(); return ((d.o-d.p)**2/d.v).sum()/len(d)
o=chi(Y); sim=np.array([chi((rng.random(len(p))<p)*1.) for _ in range(2000)]); print("\nDo players differ in finishing beyond luck? spread ratio",round(o,2),"luck alone",round(sim.mean(),2),"p",round((sim>=o).mean(),3))
