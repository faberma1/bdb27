import pandas as pd,numpy as np,sys,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
S=sys.argv[1]; c=pd.read_parquet(S+"/bag_all.parquet"); R=[];fig,ax=plt.subplots(10,13,figsize=(30,22));ax=ax.ravel()
def cross(t,v,i,j,lev):  # first time in i..j that v rises through lev
    for k in range(i+1,j):
        if v[k-1]<lev<=v[k]: return t[k-1]+(lev-v[k-1])/(v[k]-v[k-1])*(t[k]-t[k-1])
    return np.nan
for q,(e,d) in enumerate(c.groupby("event_id")):
    t=(d.time-d.time.iloc[0]).dt.total_seconds().to_numpy(); y=(d.y-d.y.iloc[0]).to_numpy()
    if y[-1]-y[0]<0: y=-y
    v=pd.Series(np.gradient(y,t)).rolling(3,center=True,min_periods=1).mean().to_numpy()
    i=int(np.argmin(y)); lo=max(0,i-25); p=lo+int(np.argmin(v[lo:i+1])); hi=min(len(t),i+30)
    a=cross(t,v,p,hi,-1.0); z=cross(t,v,p,hi,0.0); b=cross(t,v,p,hi,1.0)
    R.append(dict(nfl_id=d.nfl_id.iloc[0],draft_year=d.draft_year.iloc[0],gap_max=np.diff(t).max(),approach=-v[p],stop_time=z-t[p],go_time=b-z,turn_total=b-t[p],turn_tight=b-a,ymin=y[i]))
    x=ax[q]; x.plot(t,v,"k",lw=1); x.plot(t,y/2,"b",lw=.6); x.axvspan(t[p],b,color="orange",alpha=.4); x.axhline(0,lw=.4); x.set_ylim(-4,4); x.set_title(f"{d.nfl_id.iloc[0]} {d.draft_year.iloc[0]} {b-t[p]:.2f}s",fontsize=7); x.tick_params(labelsize=5)
r=pd.DataFrame(R); r.to_csv(S+"/bag_turn_all.csv",index=False); print(r.drop(columns="nfl_id").groupby("draft_year").agg(["median","min","max"]).round(2).T.unstack().to_string()); print(r.isna().sum().sum(),"missing")
plt.tight_layout(); plt.savefig(S+"/bag_all2.png",dpi=60)
