import pandas as pd,numpy as np,sys
S=sys.argv[1];rng=np.random.default_rng(6);P=pd.read_csv("nfl-big-data-bowl-2027/players.csv").set_index("nfl_id");M=["top_speed","peak_accel","peak_brake","peak_turn"]
g=pd.concat(pd.read_parquet(f"{S}/gt{y}.parquet") for y in (2023,2024,2025));N=g.groupby("nfl_id").size();g=g[g.nfl_id.isin(N[N>=100].index)]
agg=lambda d:pd.DataFrame({"top_speed":d.groupby("nfl_id").top_speed.quantile(.9),**{m:d.groupby("nfl_id")[m].median() for m in M[1:]}})
G=agg(g);pos=lambda i:pd.DataFrame({"p":P.nfl_position.reindex(i).replace({"FS":"S","SS":"S","DB":"S","ILB":"S","MLB":"S","NT":"DT","RB":"WR","FB":"TE"}).to_numpy(),"y":P.draft_year.reindex(i).astype(str).to_numpy()},index=i)
def rs(v):
    v=v.dropna();q=pd.get_dummies(pos(v.index),drop_first=True).astype(float);X=np.c_[np.ones(len(v)),q];r=v-X@np.linalg.lstsq(X,v.to_numpy(),rcond=None)[0];return r.clip(*r.quantile([.005,.995]))
R=[]
for _ in range(20):
    k=g[["nfl_id","game_id"]].drop_duplicates();k["h"]=k.assign(u=rng.random(len(k))).groupby("nfl_id").u.rank().astype(int)%2;q=g.merge(k,on=["nfl_id","game_id"]);a,b=agg(q[q.h==0]),agg(q[q.h==1]);R.append([rs(a[m]).corr(rs(b[m])) for m in M])
print("players",len(G),"in-game repeatability",dict(zip(M,np.median(R,axis=0).round(2))))
r=pd.read_csv("outputs/reliability/reliability_fixed.csv").rename(columns={"r":"rel"});a=pd.read_parquet("outputs/reliability/attempts.parquet").sort_values("start");f=a.drop_duplicates(["drill","nfl_id"]);Z={m:rs(G[m]) for m in M};rows=[];pair={}
for x in r.itertuples():
    if x.measure=="burst_time":tg,sg="peak_accel",-1
    else:tg,sg=x.measure,1
    v=sg*f[f.drill==x.drill].set_index("nfl_id")[x.measure];v=v[v.index.isin(G.index)].dropna()
    if len(v)<40:continue
    e=rs(v);own=pd.concat([e,Z[tg]],axis=1,join="inner").to_numpy();sp=pd.concat([e,Z["top_speed"]],axis=1,join="inner").to_numpy();pair[(x.drill,x.measure)]=(e,tg);c=lambda w:np.corrcoef(w.T)[0,1];B=[c(own[rng.integers(len(own),size=len(own))]) for _ in range(400)];rows.append((x.drill,x.measure,x.rel,x.lo,x.hi,x.n,len(own),c(own),*np.quantile(B,[.025,.975]),c(sp)))
t=pd.DataFrame(rows,columns="drill measure rel rel_lo rel_hi n_rep n_game match m_lo m_hi speed".split());sb=lambda q,k:np.ceil(k/(1-k)*(1-q)/q) if q>.02 else np.inf;t["reps70"]=[sb(q,.7) for q in t.rel];t["reps80"]=[sb(q,.8) for q in t.rel];t["reps70_worst"]=[sb(q,.7) for q in t.rel_lo];t["reps70_best"]=[sb(q,.7) for q in t.rel_hi];t.to_csv("outputs/reliability/trust_table.csv",index=False);pd.set_option("display.width",250);print(t.sort_values("rel",ascending=False).round(2).to_string(index=False))
def meta(d,col):
    o=d.rel.corr(d[col],method="spearman");return round(o,2)
print("\nREPEATS vs MATCHES GAMES, spearman across drill numbers");no=t[~((t.drill=="FORTY_YARD_DASH")&(t.measure=="peak_brake"))]
for l,d in (("all valid",no),("without the 40",no[no.drill!="FORTY_YARD_DASH"]),("without top speed",no[no.measure!="top_speed"]),("top speed only",no[no.measure=="top_speed"])):print("  ",l,len(d),"own trait",meta(d,"match"),"game speed",meta(d,"speed"))
# null: shuffle players' game traits, keeping drill numbers and overlaps intact
obs=no.rel.corr(no.match,method="spearman");V=[]
for _ in range(1000):
    pm={};
    ix=G.index.to_numpy();s=ix.copy();pp=pos(G.index).p.to_numpy()
    for q in np.unique(pp):j=np.where(pp==q)[0];s[j]=ix[rng.permutation(j)]
    mp=dict(zip(ix,s));v=[np.corrcoef(pair[(x.drill,x.measure)][0].to_numpy(),Z[pair[(x.drill,x.measure)][1]].reindex([mp[i] for i in pair[(x.drill,x.measure)][0].index]).fillna(0).to_numpy())[0,1] for x in no.itertuples()];V.append(pd.Series(v).corr(pd.Series(no.rel.to_numpy()),method="spearman"))
print("shuffle p",(1+sum(np.array(V)>=obs))/1001)
dr=no.drill.unique();B=[]
for _ in range(2000):
    q=pd.concat([no[no.drill==d] for d in rng.choice(dr,len(dr))]);B.append(q.rel.corr(q.match,method="spearman"))
print("resampling drills 95%",np.quantile(B,[.025,.975]).round(2))
E9=[i for i in Z["top_speed"].index if P.nfl_position[i] in("DE","OLB")];q=pd.concat([pair[("FORTY_YARD_DASH","top_speed")][0],Z["top_speed"]],axis=1,join="inner");q=q[q.index.isin(E9)];print("EDGE 40 top speed vs game top speed r",round(q.corr().iloc[0,1],2),"n",len(q))
