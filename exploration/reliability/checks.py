import pandas as pd,numpy as np,sys,matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
S=sys.argv[1];rng=np.random.default_rng(2);D="nfl-big-data-bowl-2027/";a=pd.read_parquet("outputs/reliability/attempts.parquet").sort_values("start");M=["top_speed","peak_accel","peak_brake","peak_turn","burst_time"]
a["o"]=a.groupby(["drill","nfl_id"]).cumcount();a["dur"]=a.frames/10
w=a[a.o<2].copy();w=w[w.groupby(["drill","nfl_id"]).o.transform("size")==2];n=w.groupby("drill").nfl_id.nunique();w=w[w.drill.isin(n[n>=20].index)]
print("median duration gap between a player's two attempts (s)");q=w.pivot(index=["drill","nfl_id"],columns="o",values="dur");print((q[1]-q[0]).abs().groupby("drill").describe()[["50%","75%","max"]].round(1).join(q.groupby("drill").median().round(1)).to_string())
def pr(d,m):  # attempt 1 vs 2 correlation; position means with shrinkage, year and attempt order removed by regression across all players
    p=d.pivot(index="nfl_id",columns="o",values=m).dropna();i=d.drop_duplicates("nfl_id").set_index("nfl_id").loc[p.index];X=np.c_[np.ones(len(p)),pd.get_dummies(i[["pos","yr"]].astype(str),drop_first=True).astype(float)]
    r=[p[k]-X@np.linalg.lstsq(X,p[k],rcond=None)[0] for k in(0,1)];df=len(p)-np.linalg.matrix_rank(X);r=[v.clip(*v.quantile([.005,.995])) for v in r];f=lambda i:np.corrcoef(r[0].to_numpy()[i],r[1].to_numpy()[i])[0,1];o=f(np.arange(len(p)));B=[f(rng.integers(len(p),size=len(p))) for _ in range(500)];return o,*np.quantile(B,[.025,.975]),len(p)
rows=[(dn,m,*pr(d,m)) for dn,d in w.groupby("drill") for m in M];r=pd.DataFrame(rows,columns="drill measure r lo hi n".split());r.to_csv("outputs/reliability/reliability_fixed.csv",index=False)
r["s"]=[f"{x.r:.2f} [{x.lo:.2f},{x.hi:.2f}]" for x in r.itertuples()];print(r.pivot(index="drill",columns="measure",values="s")[M].join(r.groupby("drill").n.max()).to_string())
# full runs only for shuttle / cone
for dn,lo,hi in (("SHORT_SHUTTLE",3.9,7),("THREE_CONE_DRILL",6.3,10)):
    d=w[(w.drill==dn)];g=d.groupby("nfl_id").dur;d=d[(g.transform("min")>=lo)&(g.transform("max")-g.transform("min")<=1)];print(dn,"similar-length full runs:",{m:tuple(round(float(v),2) for v in pr(d,m)) for m in M} if d.nfl_id.nunique()>=12 else d.nfl_id.nunique())
c=pd.read_csv(D+"combine_tracking.csv");c=c[(c.entity_type=="PLAYER")&(c.drill_name=="FORTY_YARD_DASH")];c["time"]=pd.to_datetime(c.time,format="ISO8601");c=c.sort_values(["event_id","nfl_id","time"]);P=pd.read_csv(D+"players.csv").set_index("nfl_id");F=[]
fig,ax=plt.subplots(2,6,figsize=(22,7));ks=list(c.groupby(["nfl_id"]).groups);show=ks[::len(ks)//12][:12]
for i,(k,d) in enumerate((k,c[c.nfl_id==k]) for k in show):
    b=ax.ravel()[i]
    for e,q in d.groupby("event_id"):q=q.sort_values("time");dist=np.hypot(q.x-q.x.iloc[0],q.y-q.y.iloc[0]);b.plot(dist,q.s)
    b.axvline(40,color="r",lw=.6);b.set_title(f"{P.display_name[k]} {P.nfl_position[k]}",fontsize=9)
plt.tight_layout();plt.savefig(S+"/forty.png",dpi=60)
for (e,k),q in c.groupby(["event_id","nfl_id"]):
    t=(q.time-q.time.iloc[0]).dt.total_seconds().to_numpy();s=q.s.to_numpy();dist=np.hypot(q.x-q.x.iloc[0],q.y-q.y.iloc[0]).to_numpy();j=int(np.argmax(s));al=np.gradient(pd.Series(s).rolling(3,center=True,min_periods=1).mean().to_numpy(),t);b=j+int(np.argmin(al[j:-1])) if j<len(s)-3 else j;F.append((k,e,q.time.iloc[0],s.max(),dist[-1],s[-1],dist[j],-al[b],dist[b],len(s)-1-b))
F=pd.DataFrame(F,columns="nfl_id event start top endd ends dtop brake dbrake left".split());print(F.describe().round(2).loc[["count","min","25%","50%","75%","max"]].drop(columns=["nfl_id"]).to_string());print("brake peak in last 2 frames of recording:",(F.left<=2).mean().round(2),"| corr brake vs end distance",F.brake.corr(F.endd).round(2),"vs top speed",F.brake.corr(F.top).round(2),"vs end speed",F.brake.corr(F.ends).round(2));F.to_csv("outputs/reliability/forty_brake.csv",index=False)
F=F.sort_values("start");F["o"]=F.groupby("nfl_id").cumcount();F=F.merge(a[a.drill=="FORTY_YARD_DASH"].drop_duplicates("nfl_id")[["nfl_id","pos","yr"]],on="nfl_id");F2=F[F.o<2];F2=F2[F2.groupby("nfl_id").o.transform("size")==2];print("brake r",[round(float(v),2) for v in pr(F2,"brake")])
F2=F2.copy();X=np.c_[np.ones(len(F2)),F2[["top","endd"]]];F2["b_adj"]=F2.brake-X@np.linalg.lstsq(X,F2.brake,rcond=None)[0];print("brake beyond top speed and recording length r",[round(float(v),2) for v in pr(F2,"b_adj")])
