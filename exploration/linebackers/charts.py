import pandas as pd,numpy as np,sys,matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
S=sys.argv[1];O="outputs/linebackers/";B,OR,INK,MUT,GR="#257de0","#f47230","#191919","#666666","#e4e4e4"
plt.rcParams.update({"font.family":"Helvetica Neue","font.size":11,"text.color":INK,"axes.labelcolor":MUT,"xtick.color":MUT,"ytick.color":INK,"axes.edgecolor":GR,"axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white"})
d=pd.read_csv(O+"lb_tiers.csv");ev=pd.read_csv(O+"event_correlations.csv").set_index("event");R0=d.m.sum()/d.att.sum()
def head(f,t,s):f.text(.02,.985,t,fontsize=16,weight="bold",va="top");f.text(.02,.985-.42/f.get_figheight(),s,fontsize=11,color=MUT,va="top")
q=d[d.att>=200].sort_values("rate");k=pd.concat([q.head(10),q.tail(10)]).reset_index(drop=True)
f,a=plt.subplots(figsize=(10,8.6));y=np.r_[np.arange(10),np.arange(11,21)]
for i,r in k.iterrows():
    c=B if i<10 else OR;a.plot([100*r.lo,100*r.hi],[y[i]]*2,color=c,lw=2,alpha=.45);a.plot(100*r.rate,y[i],"o",ms=9,color=c,mec="white",mew=1.5);a.text(17.6,y[i],f"{int(r.m)} of {int(r.att)}",va="center",ha="right",color=MUT,fontsize=10)
a.axvline(100*R0,color=MUT,lw=1);a.text(100*R0+.1,10,f"group average {100*R0:.1f}%",va="center",fontsize=10,color=MUT);a.set_yticks(y,k.player);a.invert_yaxis();a.set_xlim(3,17.7);a.set_xlabel("Estimated missed-tackle rate (%), season-adjusted; line = 90% range");a.tick_params(length=0);a.grid(axis="x",color=GR,lw=.7);a.set_axisbelow(True);a.spines["left"].set_visible(False)
a.plot([],[],"o",color=B,label="10 lowest rates");a.plot([],[],"o",color=OR,label="10 highest rates");a.legend(frameon=False,loc="lower left",bbox_to_anchor=(0,1),ncol=2)
a.text(17.6,-1,"missed / attempts",ha="right",fontsize=10,color=MUT);head(f,"The best linebackers miss about half as often as the worst","Off-ball linebackers with 200+ tackle attempts, 2018–2025. Small samples are pulled toward the average.");f.tight_layout(rect=(0,0,1,.93));f.savefig(O+"1_best_vs_worst.png",dpi=150)
N={"forty":"40-yard dash (s)","shuttle":"Short shuttle (s)","cone":"3-cone (s)","vertical":"Vertical (in)","broad_jump":"Broad jump (in)","bench":"Bench reps","wt":"Weight (lb)","ath":"Athletic score (size-adjusted)"}
f,ax=plt.subplots(2,4,figsize=(14,7.6),sharey=True)
for a,(e,l) in zip(ax.ravel(),N.items()):
    z=d.dropna(subset=[e]);a.scatter(z[e],100*z.adj,s=10+z.att/14,color=B,alpha=.5,ec="white",lw=.8);b=np.polyfit(z[e],100*z.adj,1,w=np.sqrt(z.att));x=np.array([z[e].min(),z[e].max()]);a.plot(x,np.polyval(b,x),color=INK,lw=2);a.set_title(f"r = {ev.r[e]:+.2f}   ({len(z)} players)",loc="left",fontsize=11);a.set_xlabel(l);a.grid(color=GR,lw=.6);a.set_axisbelow(True);a.tick_params(length=0)
for a in ax[:,0]:a.set_ylabel("Missed-tackle rate (%)")
head(f,"No Combine event lines up with missed tackles","Each dot is an off-ball linebacker, sized by tackle attempts. Line = attempt-weighted trend. None is statistically distinguishable from zero.");f.tight_layout(rect=(0,0,1,.91));f.savefig(O+"2_events_vs_missed.png",dpi=150)
f,a=plt.subplots(figsize=(10,5.8));o=["forty","shuttle","cone","vertical","broad_jump","bench","ath","wt"]
for i,e in enumerate(o):
    s=-1 if e in("forty","shuttle","cone") else 1;v,l,h=[s*ev.loc[e,c] for c in("diff_sd","dlo","dhi")];a.plot([l,h],[i,i],color=B,lw=2,alpha=.45);a.plot(v,i,"o",ms=9,color=B,mec="white",mew=1.5)
    u=2 if e in("forty","shuttle","cone","ath") else 0;a.text(1.62,i,f"{ev.best_avg[e]:.{u}f}  vs  {ev.worst_avg[e]:.{u}f}",va="center",ha="right",color=MUT,fontsize=10)
a.axvline(0,color=MUT,lw=1);a.set_xticks([-1,-.5,0,.5,1]);a.set_yticks(range(8),[N[e] for e in o]);a.invert_yaxis();a.set_xlim(-1.05,1.65);a.set_xlabel("Left of zero: worst tacklers tested better.  Right: best tacklers tested better (or were heavier).\nDifference in standard deviations; line = 95% range");a.text(1.62,-.75,"best  vs  worst average",ha="right",color=MUT,fontsize=10);a.tick_params(length=0);a.grid(axis="x",color=GR,lw=.7);a.set_axisbelow(True);a.spines["left"].set_visible(False)
head(f,"The best and worst tacklers tested about the same","Combine results: best third vs worst third of 163 off-ball linebackers by missed-tackle rate.");f.tight_layout(rect=(0,0,1,.88));f.savefig(O+"3_best_vs_worst_combine.png",dpi=150)
from matplotlib.colors import LinearSegmentedColormap as LC
C=np.load(S+"/lb_conf.npy");f,a=plt.subplots(figsize=(7.4,6.4));a.imshow(C,cmap=LC.from_list("b",["#ffffff","#cce3fd","#84b9f3","#257de0","#0e3d7e"]),vmin=0,vmax=1);T=["Best third","Middle","Worst third"]
for i in range(3):
    for j in range(3):a.text(j,i,f"{C[i,j]:.0%}",ha="center",va="center",fontsize=16)
a.set_xticks(range(3),T);a.set_yticks(range(3),T);a.set_xlabel("Tier the model predicted");a.set_ylabel("Actual tier");a.tick_params(length=0);[x.set_visible(False) for x in a.spines.values()];a.set_xticks([.5,1.5],minor=True);a.set_yticks([.5,1.5],minor=True);a.grid(which="minor",color="white",lw=3);a.tick_params(which="minor",length=0)
head(f,"The Combine model can't sort the tiers","Share of each actual tier, held-out players. A guess gets 33%; a useful\nmodel would be dark along the diagonal.");f.tight_layout(rect=(0,0,1,.86));f.savefig(O+"4_model_tiers.png",dpi=150)
b=pd.read_csv(O+"edge_four_bag_moment.csv");f,ax=plt.subplots(1,3,figsize=(13,5.2),sharey=True)
for a,(e,l) in zip(ax,{"stop_time":"Braking: peak speed to full stop (s)","go_time":"Restarting: full stop to 1 yd/s back (s)","turn_total":"Whole turn (s)"}.items()):
    for p,c in(("OLB",B),("DE",OR)):z=b[b.pos==p];a.scatter(z[e],100*z.raw,s=25+z.att*1.3,color=c,alpha=.75,ec="white",lw=1,label=f"{p} ({len(z)})")
    k=np.polyfit(b[e],100*b.raw,1,w=np.sqrt(b.att));x=np.array([b[e].min(),b[e].max()]);a.plot(x,np.polyval(k,x),color=INK,lw=2);w=b.att;u,v=b[e]-np.average(b[e],weights=w),b.raw-np.average(b.raw,weights=w);a.set_title(f"r = {(w*u*v).sum()/np.sqrt((w*u*u).sum()*(w*v*v).sum()):+.2f}",loc="left",fontsize=12);a.set_xlabel(l);a.grid(color=GR,lw=.6);a.set_axisbelow(True);a.tick_params(length=0)
ax[0].set_ylabel("Missed-tackle rate (%)");ax[0].legend(frameon=False,loc="upper left");head(f,"Slower braking in the four-bag drill goes with more misses, but the link isn't solid","EDGE players, not off-ball linebackers (who have no drill tracking). 33 players with 10+ tackle attempts; dot size = attempts.\nBraking link falls from +0.44 to +0.13 after adjusting for weight, draft class and position.");f.tight_layout(rect=(0,0,1,.83));f.savefig(O+"5_four_bag_moment.png",dpi=150)
