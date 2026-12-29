import pandas as pd,numpy as np,sys,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
S=sys.argv[1];D="nfl-big-data-bowl-2027/"
c=pd.read_csv(D+"combine_tracking.csv"); print(list(c.columns)); c=c[(c.drill_name=="FOUR_BAG_AGILITY_DRILL")&(c.entity_type=="PLAYER")]
P=pd.read_csv(D+"players.csv").set_index("nfl_id"); c=c[c.nfl_id.map(P.nfl_position).isin(["DE","OLB","DT","NT"])]
c["time"]=pd.to_datetime(c.time,format="ISO8601"); c=c.sort_values(["event_id","time"]); c.to_parquet(S+"/bag_all.parquet")
print(c.groupby("event_id").size().describe(), c.event.value_counts().head() if "event" in c else "")
ids=c.event_id.unique(); print(len(ids))
fig,ax=plt.subplots(4,6,figsize=(22,14)); 
for j,e in enumerate(ids[::len(ids)//12][:12]):
    d=c[c.event_id==e]; t=(d.time-d.time.iloc[0]).dt.total_seconds(); r,k=divmod(j,3); a=ax[r,2*k]; b=ax[r,2*k+1]
    a.scatter(d.x-d.x.iloc[0],d.y-d.y.iloc[0],c=t,s=8,cmap="viridis"); a.set_aspect("equal"); a.set_title(f"{P.display_name[d.nfl_id.iloc[0]]} {d.draft_year.iloc[0]}",fontsize=8)
    for q in range(0,len(d),10): a.annotate(str(q//10),(d.x.iloc[q]-d.x.iloc[0],d.y.iloc[q]-d.y.iloc[0]),fontsize=7)
    b.plot(t,d.s,"k"); b.plot(t,d.x-d.x.iloc[0],"r",lw=.8); b.plot(t,d.y-d.y.iloc[0],"b",lw=.8); b.set_title("speed k, x red, y blue",fontsize=7); b.grid(alpha=.3)
plt.tight_layout(); plt.savefig(S+"/bag_all1.png",dpi=70)
