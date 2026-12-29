import pandas as pd,numpy as np,sys
S=sys.argv[1];rng=np.random.default_rng(1);D="nfl-big-data-bowl-2027/"
P=pd.read_csv(D+"players.csv").set_index("nfl_id");c=pd.read_csv(D+"combine_results.csv").drop_duplicates("nfl_id").set_index("nfl_id");bag=pd.read_csv("outputs/missed_sacks/four_bag_turn.csv").set_index("nfl_id").turn_total
def feats(d):
    d["bag"]=d.nfl_id.map(bag)
    for k in ("three_cone","short_shuttle","ten_yd_split"): d[k]=d.nfl_id.map(c[k])
    d["weight"]=d.nfl_id.map(c.combine_weight);y=d.nfl_id.map(P.draft_year);d["y24"]=(y==2024)*1.;d["y25"]=(y==2025)*1.;return d
def fit(X,s,n):
    X=(X-X.mean(0))/np.where(X.std(0)>0,X.std(0),1);A=np.c_[np.ones(len(X)),X[:,X.std(0)>0]];B=np.zeros(A.shape[1]);B[0]=np.log(s.sum()/(n.sum()-s.sum()))
    for _ in range(40):
        p=1/(1+np.exp(-A@B));H=(A*(n*p*(1-p))[:,None]).T@A;d=np.linalg.solve(H,A.T@(s-n*p));B+=d
        if abs(d).max()<1e-8:break
    I=np.linalg.inv(H);e=A*(s-n*p)[:,None];return B[1],np.sqrt((I@(e.T@e)@I)[1,1]*len(s)/(len(s)-1))
def rep(lab,d,x,s,n,ctl=("weight","inter","y24","y25")):
    d=d.dropna(subset=[x,*ctl]);
    if len(d)<12:print(lab,"too few");return
    X=d[[x,*ctl]].to_numpy(float);a,b=d[s].to_numpy(float),d[n].to_numpy(float);B,e=fit(X,a,b);g=d.inter.to_numpy()>.5;k=0
    for _ in range(2000):
        Z=X.copy()
        for h in (g,~g):i=np.where(h)[0];Z[i,0]=X[rng.permutation(i),0]
        k+=abs(fit(Z,a,b)[0])>=abs(B)
    print(f"  {lab:28s} players={len(d):3d} events={int(a.sum()):4d}/{int(b.sum())} OR/SD {np.exp(B):.2f} [{np.exp(B-1.96*e):.2f}, {np.exp(B+1.96*e):.2f}] shuffle p={(k+1)/2001:.3f}")
def luck(d,s,n,lab):
    f=lambda a:(((a-d[n]*q)**2)/(d[n]*q*(1-q))).mean()
    q=d.groupby(d.inter>.5)[s].transform("sum")/d.groupby(d.inter>.5)[n].transform("sum");o=f(d[s]);z=np.array([f(rng.binomial(d[n].astype(int),q)) for _ in range(3000)]);print(f"  {lab}: spread {o:.2f} vs luck {z.mean():.2f}, p={(z>=o).mean():.4f}")
def split(u,s,n,mn,lab):
    R=[];N=[]
    for _ in range(400):
        h=u.assign(r=rng.random(len(u))).groupby("nfl_id").r.rank().astype(int)%2;a=u.assign(h=h).groupby(["nfl_id","h"])[[s,n]].sum().unstack();a=a[(a[n].min(axis=1)>=mn)&a[n].notna().all(axis=1)];R.append(np.corrcoef(a[s][0]/a[n][0],a[s][1]/a[n][1])[0,1]);N.append(len(a))
    print(f"  {lab}: split-half r={np.median(R):.2f} [{np.quantile(R,.05):.2f}, {np.quantile(R,.95):.2f}] players~{int(np.median(N))}")
def suite(d,s,n):
    d=feats(d);rep("MAIN four-bag turn",d,"bag",s,n);rep("  edge",d[d.inter<=.5],"bag",s,n,("weight","y24","y25"));rep("  interior",d[d.inter>.5],"bag",s,n,("weight","y24","y25"))
    for x in ("three_cone","short_shuttle","ten_yd_split"):rep(x,d,x,s,n)
r=pd.concat(pd.read_parquet(f"{S}/run{y}.parquet") for y in (2023,2024,2025));r["int"]=(r.lined_up_position!="EDGE")*1.;inter=r.groupby("nfl_id").int.mean()
i=pd.read_parquet(S+"/ext_players.parquet")[["nfl_id","pfr_id"]].dropna();i["nfl_id"]=i.nfl_id.astype(float).astype(int)
a=pd.read_parquet(S+"/ext_pfr.parquet");a=a[a.game_type=="REG"].drop_duplicates(["game_id","pfr_player_id"]).merge(i,left_on="pfr_player_id",right_on="pfr_id");a=a[a.nfl_id.isin(r.nfl_id)];a["m"]=a.def_missed_tackles.fillna(0);a["att"]=a.m+a.def_tackles_combined.fillna(0)
d=a.groupby("nfl_id")[["m","att"]].sum().reset_index();d["inter"]=d.nfl_id.map(inter);d=d[d.att>=10]
print("1. CHARTED MISSED TACKLES players",len(d),"missed",int(d.m.sum()),"of",int(d.att.sum()),round(d.m.sum()/d.att.sum(),3),"(slower drill -> hypothesis says OR>1)");luck(d,"m","att","differ beyond luck");split(a[a.nfl_id.isin(d.nfl_id)],"m","att",10,"missed rate");suite(d,"m","att")
r["tk"]=((r.tackle.fillna(0)>0)|(r.assist.fillna(0)>0));r["stop"]=(r.tk&(r.yards_gained<=0))*1.;r["one"]=1.
print("\n2. RUN SNAPS",len(r),"plays",r.drop_duplicates(["game_id","play_id"]).shape[0],"tackles",r.tk.sum(),"stops at/behind line",int(r.stop.sum()));print(r.maxd.describe().round(2).to_dict())
for th in (1,2,3):q=r[r.maxd>=th];print(f"  in backfield {th}+ yd before contact: {len(q)} ({len(q)/len(r):.1%}) own stop {q.stop.mean():.1%} | not in: {r[r.maxd<th].stop.mean():.1%}; run gained 1+ {(q.yards_gained>0).mean():.0%} vs {(r[r.maxd<th].yards_gained>0).mean():.0%}")
r["pen"]=(r.maxd>=2)*1.;n=r.groupby("nfl_id").agg(pen=("pen","sum"),one=("one","sum"),inter=("int","mean")).reset_index();n=n[n.one>=50];luck(n,"pen","one","getting in backfield differs beyond luck");split(r[r.nfl_id.isin(n.nfl_id)],"pen","one",40,"getting in backfield (2+ yd)")
q=r[r.pen==1];n=q.groupby("nfl_id").agg(stop=("stop","sum"),one=("one","sum"),inter=("int","mean")).reset_index();print("STOP once in backfield (slower -> hypothesis says OR<1)");luck(n,"stop","one","finishing differs beyond luck");split(q,"stop","one",10,"finishing");suite(n,"stop","one")
