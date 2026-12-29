import pandas as pd,numpy as np,sys,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
S=sys.argv[1];K=["game_id","play_id","nfl_id"];Y=(2023,2024,2025)
p=pd.concat(pd.read_parquet(f"{S}/ms_p{y}.parquet") for y in Y).set_index(K);t=pd.concat(pd.read_parquet(f"{S}/ms_t{y}.parquet") for y in Y)
P=pd.read_csv("nfl-big-data-bowl-2027/players.csv").set_index("nfl_id"); END={"pass_forward","pass_shovel","qb_sack","qb_strip_sack","run","pass_tipped","safety"}
R=[];tr={}
for k,d in t.groupby(K,sort=False):
    q=p.loc[k]; ev=d.event.isin(END).to_numpy(); 
    if not ev.any(): continue
    T=d.t.to_numpy(); end=T[ev.argmax()]; n=int(round(end/.1)); z=np.c_[d.depth,d.lat]; 
    if len(z)<n or n<10: R.append((*k,end,0,np.nan,np.nan,np.nan,np.nan,np.nan,z[min(n,len(z)-1),0]));continue
    Z=z[:n+1]; best=None
    for c in range(8,n-7):
        if Z[c,0]<4: continue
        a=Z[c]-Z[c-4]; b=Z[c+8]-Z[c+4]; na,nb=np.hypot(*a),np.hypot(*b)
        if na<1.6 or nb<1.0: continue
        an=np.degrees(np.arccos(np.clip(a@b/na/nb,-1,1)))
        if an>=90 and (best is None): best=(T[c],an,Z[c,0],Z[c,1],b[0]/nb)
    R.append((*k,end,int(best is not None),*(best or (np.nan,)*5),Z[-1,0])); 
    if best: tr[k]=Z
r=pd.DataFrame(R,columns=K+["end","redirect","t_r","angle","depth_r","lat_r","post_depth","end_depth"]).set_index(K).join(p[["pass_result","sack","lined_up_position","time_to_pressure","play_description","unblocked_pressure"]]); r["own"]=r.sack.fillna(0)>0; r["press"]=r.time_to_pressure.notna()
r["kind"]=np.select([r.pass_result.eq("R"),r.own,r.pass_result.eq("S")],["scramble","own sack","other sack"],"pass"); r.to_parquet(S+"/ms_r.parquet")
r["bin"]=pd.cut(r.end,[0,2.5,3,3.5,4,5,6,20]); print("redirect rate % by play length"); print((100*r.pivot_table(index="bin",columns="kind",values="redirect",observed=False)).round(1)); print(r.pivot_table(index="bin",columns="kind",values="redirect",aggfunc="size",observed=False))
print(r.groupby(["lined_up_position","kind"]).redirect.agg(["size","sum","mean"]).round(3))
print("redirect vs pressure flag\n",r.groupby(["press","kind"]).redirect.agg(["size","sum","mean"]).round(3))
s=r[r.own]; print("end depth of sacker",s.end_depth.describe().round(1).to_dict())
x=r[r.redirect==1].sample(12,random_state=3); fig,ax=plt.subplots(3,4,figsize=(20,14))
for a,(k,q) in zip(ax.ravel(),x.iterrows()):
    Z=tr[k]; a.scatter(Z[:,1],Z[:,0],c=np.arange(len(Z)),cmap="viridis",s=18); a.plot(q.lat_r,q.depth_r,"rx",ms=12); a.axhline(0,color="b"); a.set_aspect("equal"); a.set_title(f"{P.display_name[k[2]]} {q.lined_up_position[:4]} {q.kind} end {q.end:.1f}s\n{q.play_description[:75]}",fontsize=8)
plt.tight_layout(); plt.savefig(S+"/ms3.png",dpi=60)
