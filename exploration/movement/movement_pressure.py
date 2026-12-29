import pandas as pd,numpy as np,sys
S=sys.argv[1];rng=np.random.default_rng(8);D="nfl-big-data-bowl-2027/";K=["game_id","play_id","nfl_id"];P=pd.read_csv(D+"players.csv").set_index("nfl_id");C=pd.read_csv(D+"combine_results.csv").drop_duplicates("nfl_id").set_index("nfl_id");M=["top_speed","peak_accel","peak_brake","peak_turn"]
g=pd.concat(pd.read_parquet(f"outputs/reliability/gt{y}.parquet") for y in(2023,2024,2025));g=g[g.nfl_id.map(P.nfl_position).isin(["DE","OLB","DT","NT"])]
pp=pd.read_csv(D+"player_play.csv",usecols=K+["pass_result","down","yards_to_go"],low_memory=False);g=g.merge(pp,on=K);g["pas"]=g.pass_result.notna();b=pd.qcut(g.n,12,labels=False,duplicates="drop")
for m in M:v=g[m]-g.groupby([g.pas,b])[m].transform("mean");g[m]=(v/v.std()).clip(-4,4)
r=pd.read_parquet("outputs/missed_sacks/rush_events.parquet").reset_index();r=r[~(r.press&(r.unblocked_pressure.fillna(0)==1))].merge(pp[K+["down","yards_to_go"]],on=K);t0=pd.concat(pd.read_parquet(f"{S}/ms_t{y}.parquet",columns=K+["t","depth","lat"]) for y in(2023,2024,2025)).sort_values(K+["t"]).groupby(K).agg(d0=("depth","first"),l0=("lat","first")).reset_index();r=r.merge(t0,on=K);r["a"]=0.
for _,i in r.groupby("lined_up_position").groups.items():
    d=r.loc[i];w=d.l0.abs();X=np.c_[np.ones(len(d)),w,w**2,d.d0,d.yards_to_go.clip(upper=20),pd.get_dummies(d.down.astype(str),drop_first=True).astype(float)];yv=d.press.to_numpy(float);r.loc[i,"a"]=100*(yv-X@np.linalg.lstsq(X,yv,rcond=None)[0])
sh=(r.lined_up_position=="EDGE").groupby(r.nfl_id).mean();nr=r.groupby("nfl_id").size();ng=g.groupby("nfl_id").size();ids=[i for i in nr.index if nr[i]>=80 and ng.get(i,0)>=100 and (sh[i]>=.7 or sh[i]<=.3)]
F=pd.DataFrame(index=ids);F["edge"]=(sh.reindex(ids)>=.7)*1.;y=P.draft_year.reindex(ids);F["y24"]=(y==2024)*1.;F["y25"]=(y==2025)*1.;F["wt"]=C.combine_weight.reindex(ids);F["wtE"]=F.wt*F.edge;F["forty"]=C.forty.reindex(ids);F["split"]=C.ten_yd_split.reindex(ids);print("players",len(ids),"edge",int(F.edge.sum()),"weight missing",F.wt.isna().sum())
g=g[g.nfl_id.isin(ids)];r=r[r.nfl_id.isin(ids)];ga=pd.concat([g[["nfl_id","game_id"]],r[["nfl_id","game_id"]]]).drop_duplicates()
GG=g.groupby(["nfl_id","game_id"])[M].agg("sum");GG["n"]=g.groupby(["nfl_id","game_id"]).size();RR=r.groupby(["nfl_id","game_id"]).a.agg(["sum","size"]);J=ga.set_index(["nfl_id","game_id"]).join(GG).join(RR).fillna(0).reset_index();pi=pd.Index(ids).get_indexer(J.nfl_id)
A=J[M+["n","sum","size"]].to_numpy()
def halves(k):
    out=[]
    for _ in range(k):
        h=J.assign(u=rng.random(len(J))).groupby("nfl_id").u.rank(method="first").to_numpy().astype(int)%2
        z=[np.zeros((len(ids),A.shape[1])) for _ in(0,1)]
        for s in(0,1):np.add.at(z[s],pi[h==s],A[h==s])
        out.append(z)
    return out
H=halves(150)
def run(sel,ctl,l,cols=range(4),perm=2000):
    sel=np.array(sel)&F[ctl].notna().all(axis=1).to_numpy();X=np.c_[np.ones(sel.sum()),F.loc[sel,ctl]].astype(float);Q,_s,_=np.linalg.svd(X,full_matrices=False);Q=Q[:,_s>1e-9*_s[0]];rs=lambda v:v-Q@(Q.T@v)
    mv=[];pr=[]
    for z in H:
        for a,b_ in((0,1),(1,0)):m=z[a][sel];q=z[b_][sel];m=(m[:,:4]/m[:,4:5]);m=((m-m.mean(0))/m.std(0))[:,list(cols)].mean(1);mv.append(rs(m));pr.append(rs(q[:,5]/np.maximum(q[:,6],1)))
    mv,pr=np.array(mv),np.array(pr);mv/=np.linalg.norm(mv,axis=1,keepdims=True);pr/=np.linalg.norm(pr,axis=1,keepdims=True);o=(mv*pr).sum(1).mean();e=F.edge.to_numpy()[sel];c=0;n=sel.sum()
    for _ in range(perm):
        s=np.arange(n)
        for v in np.unique(e):j=np.where(e==v)[0];s[j]=rng.permutation(j)
        c+=abs((mv*pr[:,s]).sum(1).mean())>=abs(o)
    B=[]
    for _ in range(500):i=rng.integers(n,size=n);u,v=mv[:60][:,i],pr[:60][:,i];u=u-u.mean(1,keepdims=True);v=v-v.mean(1,keepdims=True);B.append(((u*v).sum(1)/np.sqrt((u*u).sum(1)*(v*v).sum(1))).mean())
    print(f"{l:46s} n={n:2d} r={o:+.2f} [{np.quantile(B,.025):+.2f}, {np.quantile(B,.975):+.2f}] p={(c+1)/(perm+1):.3f}");return o
al=np.ones(len(ids),bool);E=F.edge.to_numpy()==1;W=["edge","y24","y25","wt","wtE"]
mr=[];pr2=[]
for z in H:
    v=[];q=[]
    for s in(0,1):m=z[s][:,:4]/z[s][:,4:5];m=((m-m.mean(0))/m.std(0)).mean(1);X=np.c_[np.ones(len(ids)),F[W]];v.append(m-X@np.linalg.lstsq(X,m,rcond=None)[0]);p_=z[s][:,5]/z[s][:,6];q.append(p_-X@np.linalg.lstsq(X,p_,rcond=None)[0])
    mr.append(np.corrcoef(*v)[0,1]);pr2.append(np.corrcoef(*q)[0,1])
print("movement beyond weight, repeats across halves",round(np.median(mr),2),"| pressure rate repeats",round(np.median(pr2),2))
print("\nMOVEMENT in some games -> PRESSURE in others");run(al,W,"MAIN movement beyond weight, all");run(E,["y24","y25","wt"],"  edge");run(~E,["y24","y25","wt"],"  interior")
for i,m in enumerate(M):run(al,W,"  "+m+" only",[i])
run(al,["edge","y24","y25"],"  not adjusting for weight");run(al,W+["forty","split"],"  beyond weight + 40 + 10-yd split")
# 2026
full=np.zeros((len(ids),A.shape[1]));np.add.at(full,pi,A);m=full[:,:4]/full[:,4:5];F["move"]=((m-m.mean(0))/m.std(0)).mean(1);F["past"]=full[:,5]/full[:,6]
q=pd.read_parquet(S+"/ext_players.parquet").dropna(subset=["nfl_id","pfr_id"]);q=dict(zip(q.nfl_id.astype(float).astype(int),q.pfr_id));sn=pd.read_parquet(S+"/snap26.parquet");sn=sn[(sn.game_type=="REG")&(sn.defense_snaps>0)].drop_duplicates(["game_id","pfr_player_id"]);z=pd.read_parquet(S+"/pfr26.parquet").drop_duplicates(["game_id","pfr_player_id"]);full=z.groupby("game_id").size();sn=sn[sn.game_id.isin(full[full>=15].index)]  # games with no or partial pressure stats are dropped, not counted as zero pressure
sn=sn.merge(z[["game_id","pfr_player_id","def_pressures"]],on=["game_id","pfr_player_id"],how="left").fillna({"def_pressures":0}).groupby("pfr_player_id")[["def_pressures","defense_snaps"]].sum()
F["n26"]=pd.Series(F.index.map(q),F.index).map(sn.defense_snaps);F["p26"]=100*pd.Series(F.index.map(q),F.index).map(sn.def_pressures)/F.n26;f=F[F.n26>=150]
def pc(x,ctl,d,l):
    d=d.dropna(subset=[x,"p26"]+ctl);w=np.sqrt(1/(2+600/d.n26.to_numpy()));X=np.c_[np.ones(len(d)),d[ctl]].astype(float)*w[:,None];rs=lambda v:v*w-X@np.linalg.lstsq(X,v*w,rcond=None)[0];a,b=rs(d[x].to_numpy()),rs(d.p26.to_numpy());c=lambda u:(u*b).sum()/np.sqrt((u*u).sum()*(b*b).sum());o=c(a);p=(1+sum(abs(c(rng.permutation(a)))>=abs(o) for _ in range(4000)))/4001;ci=np.tanh(np.arctanh(o)+np.array([-1.96,1.96])/np.sqrt(len(d)-len(ctl)-3));print(f"{l:46s} n={len(d)} r={o:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] p={p:.3f}")
print("\n2023-25 -> 2026 pressure per snap");pc("move",W,f,"movement beyond weight");pc("move",W+["past"],f,"  also beyond past pressure rate");pc("past",W,f,"past pressure rate");pc("move",["y24","y25","wt"],f[f.edge==1],"  edge");pc("move",["y24","y25","wt"],f[f.edge==0],"  interior");pc("wt",["edge","y24","y25"],f,"weight alone")
X=np.c_[np.ones(len(F)),F[W]];F["move_resid"]=F.move-X@np.linalg.lstsq(X,F.move,rcond=None)[0];F["name"]=F.index.map(P.display_name);F.to_csv("outputs/movement/players.csv");k=F.sort_values("move_resid",ascending=False)[["name","edge","wt","move_resid","past","p26"]].round(2);print(k.iloc[np.r_[:8,-8:0]].to_string(index=False))
