import pandas as pd,numpy as np,sys
S=sys.argv[1];rng=np.random.default_rng(7);P=pd.read_csv("nfl-big-data-bowl-2027/players.csv").set_index("nfl_id");C=pd.read_csv("nfl-big-data-bowl-2027/combine_results.csv").drop_duplicates("nfl_id").set_index("nfl_id");M=["top_speed","peak_accel","peak_brake","peak_turn"]
g=pd.concat(pd.read_parquet(f"{S}/gt{y}.parquet") for y in(2023,2024,2025));g=g[g.nfl_id.map(P.nfl_position).isin(["DE","OLB","DT","NT"])];n=g.groupby("nfl_id").size();g=g[g.nfl_id.isin(n[n>=100].index)]
G=pd.DataFrame({"top_speed":g.groupby("nfl_id").top_speed.quantile(.9),**{m:g.groupby("nfl_id")[m].median() for m in M[1:]}})
a=pd.read_parquet("outputs/reliability/attempts.parquet").sort_values("start");a=a[a.nfl_id.isin(G.index)];A=a.groupby(["drill","nfl_id"])[M].mean()
B=pd.DataFrame(index=G.index);B["pos"]=B.index.map(P.nfl_position).map({"DE":"DE","OLB":"OLB","DT":"IDL","NT":"IDL"});y=B.index.map(P.draft_year);B["y24"]=(y==2024)*1.;B["y25"]=(y==2025)*1.;B["DE"]=(B.pos=="DE")*1.;B["OLB"]=(B.pos=="OLB")*1.;B["wt"]=B.index.map(C.combine_weight);B["forty"]=B.index.map(C.forty)
z=lambda d:(d-d.mean())/d.std()
def pc(x,yv,ctl,perm=2000):
    d=pd.concat([x.rename("x"),yv.rename("y"),B[ctl]],axis=1).dropna();X=np.c_[np.ones(len(d)),d[ctl]];r=[d[k]-X@np.linalg.lstsq(X,d[k].to_numpy(),rcond=None)[0] for k in("x","y")];r=[v.to_numpy() for v in r];o=np.corrcoef(*r)[0,1];p=(1+sum(abs(np.corrcoef(rng.permutation(r[0]),r[1])[0,1])>=abs(o) for _ in range(perm)))/(perm+1);return len(d),o,p
F=["y24","y25","DE","OLB"];print("DL/edge players",len(G));print("composite = average of the four drill measures vs average of the four game measures");Y=z(G).mean(axis=1)
for dn in A.index.get_level_values(0).unique():
    x=A.loc[dn]
    if len(x)<40:continue
    comp=z(x).mean(axis=1);r=pc(comp,Y,F);w=pc(comp,Y,F+["wt"]);own=[round(pc(x[m],G[m],F+["wt"],1)[1],2) for m in M];print(f"  {dn[:44]:44s} n={r[0]:3d} pos/yr r={r[1]:+.2f} p={r[2]:.3f} | +weight r={w[1]:+.2f} p={w[2]:.3f} | each vs own (weight fixed) {own}")
x=A.loc["PASS_RUSH_DRILL"];comp=z(x).mean(axis=1);print("\npass rush drill + weight + 40",[round(float(v),3) for v in pc(comp,Y,F+["wt","forty"])]);q=B[["wt","forty"]].copy()
print("weight alone",[round(float(v),3) for v in pc(B.wt,Y,F)],"40 alone, weight fixed",[round(float(v),3) for v in pc(-B.forty,Y,F+["wt"])])
for l,k in (("edge",["DE","OLB"]),("interior",["IDL"])):i=B.index[B.pos.isin(k)];print(l,[round(float(v),3) for v in pc(comp[comp.index.isin(i)],Y,(F if l=="edge" else F[:2])[:3]+["wt"])])
def loo(b,ex):
    d=pd.concat([comp.rename("comp"),Y.rename("y"),B],axis=1).dropna(subset=["comp","y"]+b);o=[]
    for f in(F,F+b,F+b+["comp"]):X=np.c_[np.ones(len(d)),d[f]].astype(float);v=d.y.to_numpy();o.append(sum((v[i]-X[i]@np.linalg.lstsq(np.delete(X,i,0),np.delete(v,i),rcond=None)[0])**2 for i in range(len(d))))
    return len(d),round(1-o[1]/o[0],3),round(1-o[2]/o[0],3)
print("held-out gain over position/year: base weight, then + drill",loo(["wt"],0)," base weight+40, then + drill",loo(["wt","forty"],0))
