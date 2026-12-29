import pandas as pd,numpy as np,nflreadpy as nfl,sys,os
S=sys.argv[1];rng=np.random.default_rng(5);D="nfl-big-data-bowl-2027/";P=pd.read_csv(D+"players.csv").set_index("nfl_id");cr=pd.read_csv(D+"combine_results.csv").drop_duplicates("nfl_id").set_index("nfl_id")
c=pd.read_parquet(S+"/mom.parquet");H=[];B=[]
for (dn,e,i),d in c.groupby(["drill_name","event_id","nfl_id"]):
    t=(d.time-d.time.iloc[0]).dt.total_seconds().to_numpy();s=d.s.to_numpy();r=np.hypot(d.x-d.x.iloc[0],d.y-d.y.iloc[0]).to_numpy()
    if dn[0]=="R":
        lim=t<=t[-1]-1.0;k=int(np.argmax(np.where(lim,r,-1)));w=abs(t-t[k])<=.75;H.append((i,s[w].mean(),r[k],t[k]))
    else:
        k=np.where(s>=3)[0]
        if len(k) and k[0]>0:
            j=k[0];u=np.where(s[:j]<1)[0]
            if len(u):u=u[-1];cross=lambda a,v:t[a]+(v-s[a])/(s[a+1]-s[a])*(t[a+1]-t[a]);B.append((i,cross(j-1,3.)-cross(u,1.)))
H=pd.DataFrame(H,columns=["nfl_id","hoop","far","tfar"]);B=pd.DataFrame(B,columns=["nfl_id","burst"])
print("hoop far-end distance/time ranges",H.far.quantile([0,.05,.5,.95,1]).round(1).tolist(),H.tfar.quantile([0,.5,1]).round(1).tolist());H=H[(H.far>6.5)&(H.far<12)];print("burst attempts",len(B),B.burst.describe().round(2).to_dict())
q=B.groupby("nfl_id").burst.agg(list);q=q[q.map(len)>=2];x=np.array([v[:2] for v in q]);print("burst attempt 1 vs 2 r",np.corrcoef(x.T)[0,1].round(2),"n",len(x));h2=H.groupby("nfl_id").hoop.agg(list);h2=h2[h2.map(len)>=2];print("hoop repeat",len(h2),np.corrcoef(np.array([v[:2] for v in h2]).T)[0,1].round(2) if len(h2)>4 else "")
m=pd.DataFrame({"hoop":H.groupby("nfl_id").hoop.mean(),"burst":-B.groupby("nfl_id").burst.mean()});b=pd.read_csv("outputs/missed_sacks/four_bag_turn.csv").set_index("nfl_id");m=m.join((-b.stop_time).rename("brake"),how="outer")
for a,k,sg in (("weight","combine_weight",1),("forty","forty",-1),("split","ten_yd_split",-1),("vertical","vertical",1)):m[a]=sg*m.index.map(cr[k])
y=m.index.map(P.draft_year);m["y24"]=(y==2024)*1.;m["y25"]=(y==2025)*1.
g=pd.read_csv("outputs/getting_there/player_getting_there.csv")   # only players with both; recompute full pass table below
src=open("outputs/getting_there/getting_there.py").read();ns={"__name__":"x"};old=sys.argv;exec(src[:src.index('print("true edges"')],ns);p,true=ns["p"],ns["true"]
p["a"]=ns["res"](p,"y",False);A=p.groupby("nfl_id").agg(y=("a","mean"),n=("a","size"));A["y"]*=100;A["v"]=100**2*.0985/A.n
# 2026
f=S+"/snap26.parquet"
if not os.path.exists(f):nfl.load_snap_counts([2026]).write_parquet(f)
sn=pd.read_parquet(f);sn=sn[(sn.game_type=="REG")&(sn.defense_snaps>0)].drop_duplicates(["game_id","pfr_player_id"]);z=pd.read_parquet(S+"/pfr26.parquet").drop_duplicates(["game_id","pfr_player_id"]);full=z.groupby("game_id").size();sn=sn[sn.game_id.isin(full[full>=15].index)]  # games with no or partial pressure stats are dropped, not counted as zero pressure
sn=sn.merge(z[["game_id","pfr_player_id","def_pressures"]],on=["game_id","pfr_player_id"],how="left").fillna({"def_pressures":0}).groupby("pfr_player_id")[["def_pressures","defense_snaps"]].sum();ids=pd.read_parquet(S+"/ext_players.parquet").dropna(subset=["nfl_id","pfr_id"]);ids=dict(zip(ids.nfl_id.astype(float).astype(int),ids.pfr_id))
C=pd.DataFrame(index=true);C["n"]=C.index.map(ids).map(sn.defense_snaps);C["y"]=100*C.index.map(ids).map(sn.def_pressures)/C.n;C=C[C.n>=150];C["v"]=100**2*.06/C.n
j=A.join(C,rsuffix="26",how="inner");print("old vs 2026 pressure rate r",round(j.y.corr(j.y26),2),"n",len(j))
def wls(X,y,w):W=np.sqrt(w)[:,None];return np.linalg.lstsq(X*W,y*W[:,0],rcond=None)[0]
def prep(T,cols):
    d=T.join(m,how="inner").dropna(subset=cols);tau=max(d.y.var()-d.v.mean(),.5);return d,1/(tau+d.v.to_numpy())
def test(T,x,ctl):
    d,w=prep(T,[x]+ctl);R=np.c_[np.ones(len(d)),d[ctl]];h=wls(R,d[x].to_numpy(),w);e=d[x].to_numpy()-R@h;Y=d.y.to_numpy();ey=Y-R@wls(R,Y,w);r=lambda a,b:(w*a*b).sum()/np.sqrt((w*a*a).sum()*(w*b*b).sum());o=r(e,ey);pv=(1+sum(abs(r(rng.permutation(e),ey))>=abs(o) for _ in range(5000)))/5001;n=len(d);k=len(ctl);ci=np.tanh(np.arctanh(o)+np.array([-1.96,1.96])/np.sqrt(n-k-3));return n,o,*ci,pv,(w*e*ey).sum()/(w*e*e).sum()*d[x].std()
def loo(T,base,x):
    d,w=prep(T,base+x);Y=d.y.to_numpy();out=[]
    for f in ([],base,base+x):
        X=np.c_[np.ones(len(d)),(d[f]-d[f].mean())/d[f].std()] if f else np.ones((len(d),1));P_=np.array([X[i]@wls(np.delete(X,i,0),np.delete(Y,i),np.delete(w,i)) for i in range(len(d))]);out.append((w*(Y-P_)**2).sum())
    return len(d),1-out[1]/out[0],1-out[2]/out[0]
YR=["y24","y25"]
for l,T in (("2023-25 blocked pressure rate (main)",A[A.n>=40]),("2026 charted pressure rate (fresh)",C)):
    print("\n"+l,"players",len(T));
    for x in ("brake","hoop","burst"):
        r=test(T,x,["weight"]+YR);n,b0,b1=loo(T,["weight","forty","split"],[x]);print(f"  {x:9s} n={r[0]} r={r[1]:+.2f} [{r[2]:+.2f}, {r[3]:+.2f}] p={r[4]:.3f} pts per SD {r[5]:+.2f} | held-out R2 n={n} base {b0:+.2f} with {b1:+.2f}")
    for x,ct in (("split",["weight"]+YR),("forty",["weight"]+YR),("vertical",["weight"]+YR),("weight",YR)):r=test(T,x,ct);print(f"   compare {x:9s} n={r[0]} r={r[1]:+.2f} [{r[2]:+.2f}, {r[3]:+.2f}] p={r[4]:.3f}")
print("\nbetween drills",m[["brake","hoop","burst","split","weight"]].corr().round(2).to_string());m.to_csv("outputs/getting_there/drill_moments.csv")
