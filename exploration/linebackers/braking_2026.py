import pandas as pd,numpy as np,nflreadpy as nfl,sys,os
S=sys.argv[1];rng=np.random.default_rng(3);D="nfl-big-data-bowl-2027/";f=S+"/pfr26.parquet"
if not os.path.exists(f):nfl.load_pfr_advstats([2026],stat_type="def",summary_level="week").write_parquet(f)
a=pd.read_parquet(f);a=a[a.game_type=="REG"];print("2026 weeks",a.week.min(),a.week.max(),"rows",len(a))
P=pd.read_csv(D+"players.csv").set_index("nfl_id");c=pd.read_csv(D+"combine_results.csv").drop_duplicates("nfl_id").set_index("nfl_id")
i=pd.read_parquet(S+"/ext_players.parquet").dropna(subset=["nfl_id","pfr_id"]);b=pd.read_csv("outputs/missed_sacks/four_bag_turn.csv");b["pfr_id"]=b.nfl_id.map(dict(zip(i.nfl_id.astype(float).astype(int),i.pfr_id)))
g=a.groupby("pfr_player_id")[["def_missed_tackles","def_tackles_combined"]].sum();b["m"]=b.pfr_id.map(g.def_missed_tackles);b["att"]=b.m+b.pfr_id.map(g.def_tackles_combined);b["wt"]=b.nfl_id.map(c.combine_weight);b["pos"]=b.nfl_id.map(P.nfl_position);b["inter"]=b.pos.isin(["DT","NT"])*1.;b["y24"]=(b.draft_year==2024)*1.;b["y25"]=(b.draft_year==2025)*1.
def fit(X,s,n):
    X=(X-X.mean(0))/np.where(X.std(0)>0,X.std(0),1);A=np.c_[np.ones(len(X)),X[:,X.std(0)>0]];B=np.zeros(A.shape[1]);B[0]=np.log(s.sum()/(n.sum()-s.sum()))
    for _ in range(40):
        p=1/(1+np.exp(-A@B));H=(A*(n*p*(1-p))[:,None]).T@A;q=np.linalg.solve(H,A.T@(s-n*p));B+=q
        if abs(q).max()<1e-8:break
    I=np.linalg.inv(H);e=A*(s-n*p)[:,None];return B[1],np.sqrt((I@(e.T@e)@I)[1,1]*len(s)/(len(s)-1)),A,B
F=["wt","y24","y25","inter"]
def rep(l,d,x="stop_time",ctl=F):
    X=d[[x]+ctl].to_numpy(float);s,n=d.m.to_numpy(float),d.att.to_numpy(float);B,e,_,_=fit(X,s,n);W=np.c_[np.ones(len(X)),X[:,1:]];h=W@np.linalg.lstsq(W,X[:,0],rcond=None)[0];r=X[:,0]-h;v=[]
    for _ in range(3000):Z=X.copy();Z[:,0]=h+rng.permutation(r);v.append(fit(Z,s,n)[0])
    v=np.array(v);print(f"{l:34s} n={len(d):2d} missed {int(s.sum())}/{int(n.sum())} OR/SD slower {np.exp(B):.2f} [{np.exp(B-1.96*e):.2f}, {np.exp(B+1.96*e):.2f}] p two-sided {(1+(abs(v)>=abs(B)).sum())/3001:.3f} predicted direction {(1+(v>=B).sum())/3001:.3f}")
d=b[b.att>=5].copy();rep("MAIN 2026, 5+ attempts",d);rep("  edge",d[d.inter==0],ctl=F[:3]);rep("  interior",d[d.inter==1],ctl=F[:3]);rep("  no controls",d,ctl=[]);rep("  10+ attempts",b[b.att>=10]);rep("  restart time",d,"go_time");rep("  whole turn",d,"turn_total")
x=(d.stop_time-d.stop_time.mean())/d.stop_time.std();q=d.m.sum()/d.att.sum()
for t in (1.15,1.3,1.5):
    w=0
    for _ in range(400):
        p=q*np.exp(np.log(t)*x);dd=d.assign(m=rng.binomial(d.att.astype(int),np.clip(p,0,.9)));B,e,_,_=fit(dd[["stop_time"]+F].to_numpy(float),dd.m.to_numpy(float),dd.att.to_numpy(float));w+=B/e>1.645
    print(f"  chance of detecting a true ratio of {t}: {w/400:.0%}")
