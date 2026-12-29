import pandas as pd,numpy as np,sys,warnings
S=sys.argv[1];MINA=float(sys.argv[2]);O="outputs/missed_sacks/";K=["game_id","play_id","nfl_id"]
r=pd.read_parquet(O+"rush_events.parquet"); t=pd.concat(pd.read_parquet(f"{S}/ms_t{y}.parquet",columns=K+["t","depth","lat"]) for y in (2023,2024,2025))
t=t.join(r[["end"]],on=K,how="inner"); t=t[t.t<=t.end+.01]
rows=[]
for k,d in t.groupby(K,sort=False):
    Z=d[["depth","lat"]].to_numpy(); T=d.t.to_numpy(); n=len(Z)-1
    if n<15: continue
    c=np.arange(4,n-9); a=Z[c]-Z[c-4]; b=Z[c+10]-Z[c+6]; na=np.hypot(*a.T); nb=np.hypot(*b.T)
    an=np.degrees(np.arccos(np.clip((a*b).sum(1)/np.maximum(na*nb,1e-9),-1,1))); ok=(Z[c,0]>=4)&(na>=1.2)&(nb>=.4)&(an>=MINA)
    if not ok.any(): continue
    j=int(np.argmax(np.where(ok,an,-1))); i=c[j]; st=np.hypot(*np.diff(Z[i:i+11],axis=0).T)/.1; sm=np.convolve(st,np.ones(3)/3,"valid")
    rows.append((*k,T[i],T[i+10],na[j]/.4,an[j],Z[i,0],abs(Z[i,1]),st.mean(),sm.min(),nb[j]/.4))
q=pd.DataFrame(rows,columns=K+["t0","t1","v_in","angle","depth","lat","carry","vmin","v_out"]).merge(r[["end","own","press","time_to_pressure","unblocked_pressure","lined_up_position","kind"]].reset_index(),on=K)
c=pd.read_parquet(S+"/ext_ftn.parquet"); b=pd.read_parquet(S+"/ext_pbp.parquet"); b["gid"]=b.old_game_id.astype(int); m=dict(zip(b.gid,b.game_id)); q["nv"]=q.game_id.map(m)
c=c[["nflverse_game_id","nflverse_play_id","is_qb_out_of_pocket"]].drop_duplicates(["nflverse_game_id","nflverse_play_id"]); q=q.merge(c,left_on=["nv","play_id"],right_on=["nflverse_game_id","nflverse_play_id"],how="left"); q["oop"]=q.is_qb_out_of_pocket.astype(float)
q=q[~(q.press&(q.unblocked_pressure.fillna(0)==1))]; q["y"]=q.own.astype(int); q["inter"]=(q.lined_up_position!="EDGE").astype(int); q["anysack"]=q.kind.isin(["own sack","other sack"]).astype(int); q.to_parquet(O+"redirects_sharpest%d.parquet"%MINA+"")
main=q[q.press&(q.time_to_pressure<=q.t1)]
def logit(d,x,ctl,y="y",show=True):
    X=d[[x]+ctl].astype(float); X=(X-X.mean())/X.std(); X=X.loc[:,X.std()>0]; A=np.c_[np.ones(len(X)),X]; Y=d[y].to_numpy(float); B=np.zeros(A.shape[1])
    for _ in range(50):
        p=1/(1+np.exp(-A@B)); H=(A*(p*(1-p))[:,None]).T@A; s=np.linalg.solve(H,A.T@(Y-p)); B+=s
        if abs(s).max()<1e-8: break
    I=np.linalg.inv(H); sc=pd.DataFrame(A*(Y-p)[:,None]).groupby(d.nfl_id.to_numpy()).sum().to_numpy(); G=len(sc); V=I@(sc.T@sc)@I*G/(G-1); return B[1],np.sqrt(V[1,1])
C=["v_in","angle","depth","lat","t0"]; rng=np.random.default_rng(1)
def rep(lab,d,x,ctl=C,y="y"):
    b,s=logit(d,x,ctl,y); print(f"{lab:46s} n={len(d):4d} sacks={int(d[y].sum()):3d} OR per SD {np.exp(b):.2f} [{np.exp(b-1.96*s):.2f}, {np.exp(b+1.96*s):.2f}] z={b/s:.2f}")
print("turns",len(q),"pressured by end of window",len(main),"players",main.nfl_id.nunique()); print(main[["t0","v_in","angle","depth","carry","vmin","v_out"]].describe().round(2).loc[["mean","std","min","max"]])
W=["inter"]
rep("MAIN speed carried",main,"carry",C+W); rep("  edge",main[main.inter==0],"carry"); rep("  interior",main[main.inter==1],"carry")
rep("  lowest speed",main,"vmin",C+W); rep("  speed coming out",main,"v_out",C+W)
rep("  0.5+ s left after window",main[main.end-main.t1>=.5],"carry",C+W); rep("  QB out of pocket fixed",main,"carry",C+W+["oop"]); rep("  only QB out of pocket",main[main.oop==1],"carry",C+W); rep("  all pressures (any time)",q[q.press],"carry",C+W); rep("  all turns",q,"carry",C+W); rep("  any teammate or own sack",main,"carry",C+W,"anysack"); rep("  turns 90+",main[main.angle>=90],"carry",C+W)
X=np.c_[np.ones(len(main)),main[C+W]]; e=main.carry-X@np.linalg.lstsq(X,main.carry,rcond=None)[0]; g=pd.qcut(e,3,labels=["lost most","middle","kept most"]); print(main.groupby(g,observed=True).agg(n=("y","size"),sack=("y","mean"),carry=("carry","mean")).round(3))
b0=logit(main,"carry",C+W)[0]; Mx=main.copy(); cnt=0
for _ in range(1000): Mx["carry"]=X@np.linalg.lstsq(X,main.carry,rcond=None)[0]+rng.permutation(e.to_numpy()); cnt+=abs(logit(Mx,"carry",C+W)[0])>=abs(b0)
print("shuffle p",round((cnt+1)/1001,3))
# repeatability over all turns
X=np.c_[np.ones(len(q)),q[C+W]]; q["adj"]=q.carry-X@np.linalg.lstsq(X,q.carry,rcond=None)[0]; gg=q.groupby(["nfl_id","game_id"]).adj.agg(["sum","size"]).reset_index()
for mn in (5,8):
    R=[];N=[]
    for _ in range(500):
        h=gg.assign(u=rng.random(len(gg))).groupby("nfl_id").u.rank().astype(int)%2; a=gg.assign(h=h).groupby(["nfl_id","h"])[["sum","size"]].sum().unstack(); ok=(a["size"].min(axis=1)>=mn)&a["size"].notna().all(axis=1); a=a[ok]; R.append(np.corrcoef(a["sum"][0]/a["size"][0],a["sum"][1]/a["size"][1])[0,1]); N.append(len(a))
    print(f"split-half, {mn}+ turns per half: r={np.median(R):.2f} [{np.quantile(R,.05):.2f}, {np.quantile(R,.95):.2f}] players~{int(np.median(N))}")
