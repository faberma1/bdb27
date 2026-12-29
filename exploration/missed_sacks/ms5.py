import pandas as pd,numpy as np,sys
S=sys.argv[1]; r=pd.read_parquet(S+"/ms_r2.parquet").reset_index(); P=pd.read_csv("nfl-big-data-bowl-2027/players.csv").set_index("nfl_id"); r["name"]=r.nfl_id.map(P.display_name)
r["evade"]=((r.turn90_10==1)|(r.back2==1)).astype(int); r["ub"]=r.unblocked_pressure.fillna(0)==1; r=r[~(r.ub&r.press)]
r["chance"]=(r.press&(r.own|(r.evade==1))).astype(int); r["miss"]=(r.press&~r.own&(r.evade==1)).astype(int); r["sackn"]=r.own.astype(int)
print("rushes",len(r),"blocked pressures",r.press.sum(),"own sacks",r.sackn.sum(),"likely misses",r.miss.sum(),"; miss by position",r.groupby("lined_up_position").miss.sum().to_dict())
m=r[r.miss==1]; print("what happened on misses",m.kind.value_counts().to_dict(),m.pass_result.value_counts().to_dict())
pr=r[r.press]; print("pressured: evaded vs not ->own sack rate",pr.groupby("evade").own.agg(["size","mean"]).round(3).to_dict(),"| at 3-7s:",pr[(pr.end>3)&(pr.end<=7)].groupby("evade").own.agg(["size","mean"]).round(3).to_dict())
g=r.groupby("nfl_id").agg(name=("name","first"),rushes=("miss","size"),press=("press","sum"),sacks=("sackn","sum"),miss=("miss","sum")); print("players",len(g),"100+ rushes",(g.rushes>=100).sum(),"10+ chances",((g.sacks+g.miss)>=10).sum(),"5+",((g.sacks+g.miss)>=5).sum())
g["finish"]=g.sacks/(g.sacks+g.miss); print(g[(g.sacks+g.miss)>=12].sort_values("finish").round(2).to_string(index=False))
rng=np.random.default_rng(1); k=g[g.rushes>=100].index; q=r[r.nfl_id.isin(k)]; gg=q.groupby(["nfl_id","game_id"]).agg(n=("miss","size"),press=("press","sum"),s=("sackn","sum"),m=("miss","sum")).reset_index(); out=[]
for _ in range(300):
    gg["h"]=gg.assign(u=rng.random(len(gg))).groupby("nfl_id").u.rank().astype(int)%2; a=gg.groupby(["nfl_id","h"])[["n","press","s","m"]].sum().unstack()
    f=lambda x,y,mn:(lambda A,B,ok:np.corrcoef(A[ok],B[ok])[0,1])(a[x][0]/a[y][0],a[x][1]/a[y][1],(a[y][0]>=mn)&(a[y][1]>=mn))
    a[("c",0)]=a.s[0]+a.m[0];a[("c",1)]=a.s[1]+a.m[1]; ok=(a.c[0]>=5)&(a.c[1]>=5); out.append((f("press","n",40),f("m","n",40),f("m","press",8),f("s","press",8),np.corrcoef((a.s[0]/a.c[0])[ok],(a.s[1]/a.c[1])[ok])[0,1],ok.sum()))
o=pd.DataFrame(out,columns=["pressure rate","miss per rush","miss per pressure","sack per pressure","finish share","n_finish"]); print(o.quantile([.05,.5,.95]).round(2).to_string())
print(m.sort_values("back",ascending=False).head(400).sample(8,random_state=2)[["name","kind","end","play_description"]].to_string(index=False,max_colwidth=95))
