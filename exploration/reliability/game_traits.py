import pandas as pd,numpy as np,pyarrow.csv as pc,sys
S,y=sys.argv[1:];D="nfl-big-data-bowl-2027/";K=["game_id","play_id","nfl_id"];g=pd.read_csv(D+"games.csv");g=set(g[g.season_type=="REG"].game_id)
t=pc.read_csv(f"{D}game_tracking_{y}.csv",convert_options=pc.ConvertOptions(include_columns=K+["time","x","y"],column_types={"time":"string"},null_values=["","NA"],strings_can_be_null=True)).to_pandas();t=t[t.game_id.isin(g)&t.nfl_id.notna()]
t["time"]=pd.to_datetime(t.time,format="ISO8601");t=t.sort_values(K+["time"]).reset_index(drop=True);n0=len(t)
u=t.groupby(K,sort=False).ngroup().to_numpy();T=t.time.astype("int64").to_numpy();T=T/(1e9 if T[0]>1e17 else 1e6 if T[0]>1e14 else 1e3);x,yy=t.x.to_numpy(float),t.y.to_numpy(float)
def sh(v,k):r=np.full(len(v),np.nan);(r.__setitem__(slice(k,None),v[:-k]) if k>0 else r.__setitem__(slice(None,k),v[-k:]));return r
same=lambda k:sh(u.astype(float),k)==u
ok1=same(1)&same(-1)&(np.abs(sh(T,-1)-sh(T,1)-.2)<.05)
def sm(v):r=(sh(v,1)+v+sh(v,-1))/3;r[~ok1]=np.nan;return r
def gr(v):r=(sh(v,-1)-sh(v,1))/.2;r[~ok1]=np.nan;return r
X,Y=sm(x),sm(yy);vx,vy=gr(X),gr(Y);s=np.hypot(vx,vy);ax,ay=gr(vx),gr(vy);f=s>1
al=sm(np.where(np.isnan(ax),np.nan,np.where(f,(vx*ax+vy*ay)/np.maximum(s,1),0)));la=sm(np.where(np.isnan(ax),np.nan,np.where(f,abs(vx*ay-vy*ax)/np.maximum(s,1),0)))
d=t[K].copy();d["top_speed"]=s;d["peak_accel"]=al;d["peak_brake"]=-al;d["peak_turn"]=la;r=d.groupby(K,sort=False)[["top_speed","peak_accel","peak_brake","peak_turn"]].max().reset_index();r["n"]=np.bincount(u);r=r[(r.n>=20)&(r.top_speed<13)];r["season"]=int(y);r.to_parquet(f"{S}/gt{y}.parquet");print(y,n0,len(r),r.iloc[:,3:7].quantile([.5,.95]).round(2).values.tolist())
