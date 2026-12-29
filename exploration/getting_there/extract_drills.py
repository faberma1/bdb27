import pandas as pd,numpy as np,sys,matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
S=sys.argv[1];D="nfl-big-data-bowl-2027/";P=pd.read_csv(D+"players.csv").set_index("nfl_id")
c=pd.read_csv(D+"combine_tracking.csv");c=c[c.entity_type=="PLAYER"];c=c[c.nfl_id.map(P.nfl_position).isin(["DE","OLB","DT","NT"])&c.drill_name.isin(["RUN_THE_HOOP_DRILL","PASS_RUSH_DRILL"])];c["time"]=pd.to_datetime(c.time,format="ISO8601");c=c.sort_values(["event_id","nfl_id","time"]);c.to_parquet(S+"/mom.parquet")
for dn,f in (("RUN_THE_HOOP_DRILL","hoop"),("PASS_RUSH_DRILL","pr")):
    d=c[c.drill_name==dn];g=d.groupby(["event_id","nfl_id"]);print(dn,"attempts",g.ngroups,"players",d.nfl_id.nunique(),"attempts per player",g.ngroups/d.nfl_id.nunique(),d.groupby(["draft_year","drill_type"]).nfl_id.nunique().to_dict(),"start speed",g.s.first().describe().round(2).to_dict())
    k=list(g.groups);fig,ax=plt.subplots(3,8,figsize=(24,10))
    for j,e in enumerate(k[::max(1,len(k)//12)][:12]):
        q=g.get_group(e);t=(q.time-q.time.iloc[0]).dt.total_seconds();r,m=divmod(j,4);a,b=ax[r,2*m],ax[r,2*m+1];a.scatter(q.x-q.x.iloc[0],q.y-q.y.iloc[0],c=t,s=9);a.set_aspect("equal");a.set_title(f"{P.display_name[e[1]]} {q.draft_year.iloc[0]}",fontsize=8);b.plot(t,q.s,"k");b.grid(alpha=.3)
    plt.tight_layout();plt.savefig(f"{S}/mom_{f}.png",dpi=60);plt.close()
