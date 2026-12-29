import pandas as pd,numpy as np,sys,warnings;warnings.filterwarnings("ignore")
from sklearn.pipeline import make_pipeline as mp;from sklearn.impute import SimpleImputer as SI;from sklearn.preprocessing import StandardScaler as SS;from sklearn.linear_model import RidgeCV;from sklearn.ensemble import RandomForestRegressor as RF;from sklearn.model_selection import KFold;from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr,beta
S=sys.argv[1];rng=np.random.default_rng(1)
co=pd.read_parquet(S+"/lb_combine.parquet");co["ht_in"]=co.ht.str.split("-").map(lambda v:int(v[0])*12+int(v[1]) if isinstance(v,list) else np.nan)
EV=["forty","vertical","broad_jump","bench","cone","shuttle"];FAST=["forty","cone","shuttle"]
ref=co[co.pos.isin(["ILB","LB","OLB"])].copy();z=pd.DataFrame(index=ref.index)
for e in EV:   # each drill relative to Combine linebackers of the same weight, higher = better
    k=ref[e].notna()&ref.wt.notna();b=np.polyfit(ref.wt[k],ref[e][k],1);r=ref[e]-np.polyval(b,ref.wt);z[e]=(r/r.std())*(-1 if e in FAST else 1)
ref["ath"]=z.mean(axis=1).where(z.notna().sum(axis=1)>=3)
t=pd.read_csv("outputs/linebackers/player_table.csv");d=t[t.cpos.isin(["ILB","LB","OLB"])&t.pos.isin(["LB","ILB","OLB","MLB"])&(t.tg>t.pr)&(t.att>=50)][["pfr_id","player","m","att","sn"]].merge(ref.drop_duplicates("pfr_id").drop(columns=["pos"]),on="pfr_id")
a=pd.read_parquet(S+"/lb_pfr18.parquet");a=a[(a.game_type=="REG")&a.pfr_player_id.isin(d.pfr_id)].drop_duplicates(["game_id","pfr_player_id"]).rename(columns={"pfr_player_id":"pfr_id"});a["m"]=a.def_missed_tackles.fillna(0);a["att"]=a.m+a.def_tackles_combined.fillna(0)
lg=a.groupby("season")[["m","att"]].sum();print("LB missed rate by season",(lg.m/lg.att).round(3).to_dict());R0=a.m.sum()/a.att.sum()
a["ex"]=a.att*a.season.map(lg.m/lg.att);g=a.groupby("pfr_id")[["m","att","ex"]].sum();d=d.drop(columns=["m","att"]).merge(g,on="pfr_id")
d["raw"]=d.m/d.att;d["adj"]=d.m/d.ex*R0   # season-adjusted rate
v=np.average((d.adj-R0)**2,weights=d.att)-(R0*(1-R0)*len(d)/d.att.sum());K=R0*(1-R0)/v-1;d["rate"]=(d.adj*d.att+K*R0)/(d.att+K);A_=d.adj*d.att+K*R0;d["lo"]=beta.ppf(.05,A_,d.att+K-A_);d["hi"]=beta.ppf(.95,A_,d.att+K-A_)
d["tier"]=pd.qcut(d.rate,3,labels=[0,1,2]).astype(int);d["pick"]=np.log(d.draft_ovr.fillna(262));print("players",len(d),"shrink weight K",round(K,1));print(d.groupby("tier").agg(n=("m","size"),m=("m","sum"),att=("att","sum")).assign(rate=lambda x:(x.m/x.att).round(3)));print("have drill",d[EV+["ath"]].notna().sum().to_dict())
BASE=["wt","ht_in",*EV,"ath"];sets={"Combine only":BASE,"Combine + draft pick":BASE+["pick"],"Weight + 40 + athletic score":["wt","forty","ath"]}
rid=lambda:mp(SI(strategy="median",add_indicator=True),SS(),RidgeCV(np.logspace(0,4,13)));rf=lambda:mp(SI(strategy="median",add_indicator=True),RF(200,min_samples_leaf=8,max_features=.4,n_jobs=4,random_state=0))
y=d.rate.to_numpy();T=d.tier.to_numpy()
def cv(X,y,mk,reps,seed=0):
    P=np.zeros((reps,len(y)));M=np.zeros_like(P)
    for r in range(reps):
        for tr,te in KFold(5,shuffle=True,random_state=seed+r).split(X):P[r,te]=mk().fit(X[tr],y[tr]).predict(X[te]);M[r,te]=y[tr].mean()
    return P,M
ptier=lambda p:pd.qcut(pd.Series(p).rank(method="first"),3,labels=False).to_numpy()
def score(P,M,y,T):
    e=T!=1;return np.mean([(1-((y-p)**2).sum()/((y-m)**2).sum(),spearmanr(p,y)[0],(ptier(p)==T).mean(),roc_auc_score(T[e]==2,p[e])) for p,m in zip(P,M)],axis=0)
best=None
for nm,f in sets.items():
    for mn,mk,reps in (("ridge",rid,20),("forest",rf,5)):
        P,M=cv(d[f].to_numpy(float),y,mk,reps);s=score(P,M,y,T);print(f"{nm:30s}{mn:7s} held-out R2 {s[0]:+.3f} rank corr {s[1]:+.2f} tier acc {s[2]:.0%} best-vs-worst AUC {s[3]:.2f}")
        if nm=="Combine + draft pick" and mn=="ridge":best=(P,M,s)
X=d[sets["Combine + draft pick"]].to_numpy(float);N=[]
for i in range(150):q=rng.permutation(len(y));N.append(score(*cv(X,y[q],rid,2,seed=i),y[q],T[q]))
N=np.array(N);P,M,s=best;print("shuffle: tier acc chance",N[:,2].mean().round(3),"p",((N[:,2]>=s[2]).sum()+1)/151,"| AUC p",((N[:,3]>=s[3]).sum()+1)/151)
C=np.mean([pd.crosstab(T,ptier(p),normalize="index").to_numpy() for p in P],axis=0);print("rows actual tier, cols predicted\n",C.round(2));np.save(S+"/lb_conf.npy",C)
o=d.season<=2018;m=rid().fit(X[o],y[o]);p=m.predict(X[~o]);e=T[~o]!=1;print("older drafts -> newer: train",o.sum(),"test",(~o).sum(),"rank corr",round(spearmanr(p,y[~o])[0],2),"AUC",round(roc_auc_score(T[~o][e]==2,p[e]),2))
B=[];h0=a.groupby("pfr_id")
for _ in range(200):
    h=a.assign(r=rng.random(len(a))).groupby("pfr_id").r.rank().astype(int)%2;w=a.assign(h=h).groupby(["pfr_id","h"])[["m","ex"]].sum().unstack();r0=(w.m[0]/w.ex[0]);r1=(w.m[1]/w.ex[1]);t0,t1=ptier(r0),ptier(r1);e=t1!=1;B.append(((t0==t1).mean(),roc_auc_score(t1[e]==2,r0[e])))
print("yardstick: half his games -> tier in other half: acc, AUC",np.mean(B,axis=0).round(2))
print("\nEach event vs missed rate (attempt-weighted r; + means bigger number, more misses)")
from numpy import average as av
rows=[]
def wr(x,y,w):x=x-av(x,weights=w);y=y-av(y,weights=w);return (w*x*y).sum()/np.sqrt((w*x*x).sum()*(w*y*y).sum())
for e in BASE+["pick"]:
    q=d.dropna(subset=[e]);x,yy,w=q[e].to_numpy(float),q.adj.to_numpy(),q.att.to_numpy();r=wr(x,yy,w);n=len(q);bs=[wr(x[i],yy[i],w[i]) for i in (rng.integers(n,size=n) for _ in range(1000))];pv=(1+sum(abs(wr(rng.permutation(x),yy,w))>=abs(r) for _ in range(2000)))/2001
    sd=q[e].std();b0,b2=q[q.tier==0][e],q[q.tier==2][e];df=(b0.mean()-b2.mean())/sd;se=np.sqrt(b0.var()/len(b0)+b2.var()/len(b2))/sd;rows.append((e,n,r,*np.quantile(bs,[.025,.975]),pv,b0.mean(),b2.mean(),df,df-1.96*se,df+1.96*se))
ev=pd.DataFrame(rows,columns="event n r lo hi p best_avg worst_avg diff_sd dlo dhi".split());o=ev.p.rank();q=(ev.p*len(ev)/o);ev["q"]=[q[ev.p>=x].min() for x in ev.p];print(ev.round(3).to_string(index=False));ev.to_csv("outputs/linebackers/event_correlations.csv",index=False)
d["pred"]=P.mean(axis=0);d["pred_tier"]=ptier(d.pred);d.to_csv("outputs/linebackers/lb_tiers.csv",index=False)
c=d.sort_values("rate");print(c[["player","m","att","raw","rate"]].iloc[np.r_[:10,-10:0]].round(3).to_string(index=False))
# tracked moment, edge players
b=pd.read_csv("outputs/missed_sacks/four_bag_turn.csv").merge(pd.read_parquet(S+"/ext_players.parquet").dropna(subset=["nfl_id","pfr_id"]).assign(nfl_id=lambda x:x.nfl_id.astype(float).astype(int))[["nfl_id","pfr_id"]],on="nfl_id")
PP=pd.read_csv("nfl-big-data-bowl-2027/players.csv").set_index("nfl_id");b=b[b.nfl_id.map(PP.nfl_position).isin(["OLB","DE"])]
f=pd.read_parquet(S+"/lb_pfr18.parquet");f=f[f.game_type=="REG"].groupby("pfr_player_id")[["def_missed_tackles","def_tackles_combined"]].sum();b["m"]=b.pfr_id.map(f.def_missed_tackles);b["att"]=b.m+b.pfr_id.map(f.def_tackles_combined);b=b[b.att>=10];b["raw"]=b.m/b.att;b["player"]=b.nfl_id.map(PP.display_name);b["pos"]=b.nfl_id.map(PP.nfl_position);print("\nedge moment n",len(b),b.pos.value_counts().to_dict())
for k in ("approach","stop_time","go_time","turn_total"):
    x,yy,w=b[k].to_numpy(),b.raw.to_numpy(),b.att.to_numpy();r=wr(x,yy,w);print("  ",k,"r",round(r,2),"p",round((1+sum(abs(wr(rng.permutation(x),yy,w))>=abs(r) for _ in range(4000)))/4001,3))
b.to_csv("outputs/linebackers/edge_four_bag_moment.csv",index=False)
