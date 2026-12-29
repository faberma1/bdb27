import pandas as pd,numpy as np
rng=np.random.default_rng(1);D="nfl-big-data-bowl-2027/";P=pd.read_csv(D+"players.csv").set_index("nfl_id")
G={"DE":"EDGE","OLB":"EDGE","DT":"IDL","NT":"IDL","CB":"DB","SS":"DB","FS":"DB","DB":"DB","ILB":"DB","MLB":"DB","G":"OL","T":"OL","C":"OL","WR":"WR","TE":"TE","RB":"WR","FB":"TE"}
c=pd.read_csv(D+"combine_tracking.csv");c=c[c.entity_type=="PLAYER"];c["time"]=pd.to_datetime(c.time,format="ISO8601");c=c.sort_values(["drill_name","event_id","nfl_id","time"])
R=[]
for (dn,e,i),d in c.groupby(["drill_name","event_id","nfl_id"],sort=False):
    t=(d.time-d.time.iloc[0]).dt.total_seconds().to_numpy()
    if len(t)<15 or np.diff(t).max()>.35:continue
    x,y=[pd.Series(d[k].to_numpy()).rolling(3,center=True,min_periods=1).mean().to_numpy() for k in("x","y")];vx,vy=np.gradient(x,t),np.gradient(y,t);s=np.hypot(vx,vy);ax,ay=np.gradient(vx,t),np.gradient(vy,t);sm=lambda v:pd.Series(v).rolling(3,center=True,min_periods=1).mean().to_numpy()
    f=s>1;along=sm(np.where(f,(vx*ax+vy*ay)/np.maximum(s,1),0));lat=sm(np.where(f,abs(vx*ay-vy*ax)/np.maximum(s,1),0))
    b=np.nan;k=np.where(s>=3)[0]
    if len(k) and k[0]>0:
        u=np.where(s[:k[0]]<1)[0]
        if len(u):h=lambda a,v:t[a]+(v-s[a])/(s[a+1]-s[a])*(t[a+1]-t[a]);b=h(k[0]-1,3.)-h(u[-1],1.)
    R.append((dn,e,i,d.attempt.iloc[0],d.draft_year.iloc[0],d.time.iloc[0],s.max(),along.max(),-along[2:-2].min(),lat[2:-2].max(),b,len(t),round(d.x.sum()+d.y.sum(),3)))
M=["top_speed","peak_accel","peak_brake","peak_turn","burst_time"]
a=pd.DataFrame(R,columns=["drill","event","nfl_id","attempt","yr","start",*M,"frames","sig"]);a["pos"]=a.nfl_id.map(P.nfl_position).map(G);print("attempts",len(a),"duplicate recordings",a.duplicated(["drill","nfl_id","sig"]).sum(),"no pos",a.pos.isna().sum());a=a.drop_duplicates(["drill","nfl_id","sig"])
a.drop(columns="sig").to_parquet("outputs/reliability/attempts.parquet")
def icc(g):   # list of arrays per player
    k=np.array([len(v) for v in g]);N=k.sum();n=len(g);gm=np.concatenate(g).mean();mu=np.array([v.mean() for v in g]);msb=(k*(mu-gm)**2).sum()/(n-1);msw=sum(((v-m)**2).sum() for v,m in zip(g,mu))/(N-n);k0=(N-(k**2).sum()/N)/(n-1);return (msb-msw)/(msb+(k0-1)*msw)
def rel(d,m,center=("pos","yr")):
    d=d.dropna(subset=[m]);k=d.groupby("nfl_id")[m].transform("size");d=d[k>=2]
    if d.nfl_id.nunique()<20:return None
    v=d[m]-d.groupby(list(center))[m].transform("mean");lo,hi=v.quantile([.005,.995]);v=v.clip(lo,hi);g=[q.to_numpy() for _,q in v.groupby(d.nfl_id)];o=icc(g);B=[icc([g[j] for j in rng.integers(len(g),size=len(g))]) for _ in range(400)];return o,*np.quantile(B,[.025,.975]),len(g)
rows=[]
for dn,d in a.groupby("drill"):
    for m in M:
        r=rel(d,m)
        if r:rows.append((dn,m,*r))
r=pd.DataFrame(rows,columns=["drill","measure","icc","lo","hi","players"]);r["need"]=np.ceil(.8/.2*(1-r.icc.clip(.01))/r.icc.clip(.01));r.to_csv("outputs/reliability/reliability.csv",index=False);pd.set_option("display.width",200)
print("drills",r.drill.nunique());print(r.pivot(index="drill",columns="measure",values="icc")[M].join(r.groupby("drill").players.max()).sort_values("top_speed",ascending=False).round(2).to_string());print("\nby measure: median, range across drills\n",r.groupby("measure").icc.describe()[["count","min","50%","max"]].loc[M].round(2))
print("\nCI for forty/shuttle/cone/pass rush\n",r[r.drill.isin(["FORTY_YARD_DASH","SHORT_SHUTTLE","THREE_CONE_DRILL","PASS_RUSH_DRILL"])].round(2).to_string(index=False))
z=a[a.pos=="EDGE"];print("\nEDGE only");[print("  ",dn,m,[round(float(q),2) for q in v]) for dn,d in z.groupby("drill") for m in M for v in [rel(d,m,("yr",))] if v]
print("\nattempt 2 minus 1 in top speed (learning/fatigue), top drills");w=a.sort_values("start");w["o"]=w.groupby(["drill","nfl_id"]).cumcount();q=w[w.o<2].pivot_table(index=["drill","nfl_id"],columns="o",values="top_speed").dropna();print((q[1]-q[0]).groupby("drill").agg(["mean","size"]).query("size>=60").round(2).to_string())
