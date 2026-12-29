import pandas as pd,numpy as np,sys
S=sys.argv[1];K=["game_id","play_id","nfl_id"];Y=(2023,2024,2025)
r=pd.read_parquet(S+"/ms_r.parquet"); t=pd.concat(pd.read_parquet(f"{S}/ms_t{y}.parquet") for y in Y)
rows=[]
for k,d in t.groupby(K,sort=False):
    if k not in r.index: continue
    e=r.at[k,"end"]; Z=d.loc[d.t<=e+.01,["depth","lat"]].to_numpy(); n=len(Z)-1; o=dict(zip(K,k))
    for G in (6,10,14):
        for A in (60,90): o[f"turn{A}_{G}"]=0
        m=0
        if n>=G+8:
            c=np.arange(4,n-G-3); a=Z[c]-Z[c-4]; b=Z[c+G+4]-Z[c+G]; na=np.hypot(*a.T); nb=np.hypot(*b.T); ok=(Z[c,0]>=4)&(na>=1.2)&(nb>=.8)
            if ok.any(): m=np.degrees(np.arccos(np.clip((a*b).sum(1)[ok]/na[ok]/nb[ok],-1,1))).max()
        for A in (60,90): o[f"turn{A}_{G}"]=int(m>=A)
    D=Z[:,0]; i=int(np.argmax(D)); o["maxdepth"]=D[i]; o["back"]=D[i]-D[-1]
    for b in (1,2,3): o[f"back{b}"]=int(D[i]>=4 and D[i]-D[-1]>=b)
    rows.append(o)
q=pd.DataFrame(rows).set_index(K); r=r.join(q); r.to_parquet(S+"/ms_r2.parquet")
f=[c for c in q if c.startswith(("turn","back")) and c!="back"]; v=r[(r.end>3)&(r.end<=7)].copy(); v["bin"]=pd.cut(v.end,[3,3.5,4,4.5,5,6,7])
w=v[v.kind=="scramble"].bin.value_counts(normalize=True)
def adj(kind,c): g=v[v.kind==kind].groupby("bin",observed=False)[c].mean(); return 100*(g*w).sum()
print("time-matched rates (3-7s), weighted to scramble lengths"); 
T=pd.DataFrame({k:{c:adj(k,c) for c in f} for k in ("pass","scramble","other sack","own sack")}).round(1); T["scr/pass"]=(T.scramble/T["pass"]).round(2); T["total_events"]=[int(r[c].sum()) for c in f]; print(T)
for pos in ("EDGE","INTERIOR_LINE"):
    v0=v; v=v0[v0.lined_up_position==pos]; print(pos,{c:(round(adj("pass",c),1),round(adj("scramble",c),1)) for c in ("turn90_10","turn90_14","back2","back3")}); v=v0
print("pressured rushes only"); v0=v; v=v0[v0.press]; print({c:(round(adj("pass",c),1),round(adj("scramble",c),1),v[v.kind=="scramble"][c].sum()) for c in ("turn90_10","turn90_14","back1","back2","back3")})
