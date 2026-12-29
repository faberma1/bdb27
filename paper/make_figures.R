# Builds every figure in the paper from saved notebook results.
suppressMessages({library(data.table);library(dplyr);library(ggplot2);library(patchwork)})
a<-commandArgs(TRUE); res<-a[1]; D<-paste0(a[2],"/cache_pass_rush/"); out<-a[3]; I<-a[4]
s8<-readRDS(file.path(res,"s8.rds"));s6<-readRDS(file.path(res,"s6.rds"));s7<-readRDS(file.path(res,"s7.rds"))
blue<-"#257de0";orange<-"#f47230";ink<-"#191919";muted<-"#666666"
th<-theme_classic(base_size=8,base_family="Helvetica")+theme(axis.text=element_text(colour=ink,size=7),axis.title=element_text(size=8),
  axis.line=element_line(linewidth=.3),axis.ticks=element_line(linewidth=.3),strip.background=element_blank(),strip.text=element_text(size=8,face="bold"),
  legend.key.size=unit(9,"pt"),legend.text=element_text(size=7),legend.title=element_blank(),legend.margin=margin(0,0,0,0),
  plot.tag=element_text(size=9,face="bold"),plot.margin=margin(3,5,2,3))
theme_set(th)
save<-function(p,n,w,h){quartz(type="pdf",file=file.path(out,paste0(n,".pdf")),width=w,height=h);print(p);dev.off()
  ggsave(file.path(out,paste0(n,".png")),p,width=w,height=h,dpi=300,bg="white")}
lab<-c(top_speed="Top speed",peak_accel="Acceleration",peak_brake="Braking",peak_turn="Turning",burst_time="Burst time")

## Figure 1: the edge rusher with the most measured rushes, drill and games
feat<-readRDS(paste0(D,"combine_features.rds"))$features%>%filter(in_game_sample); ids<-feat$nfl_id
st<-as.data.table(readRDS(paste0(D,"snap_traits.rds")))[nfl_id%in%ids]; who<-st[,.N,by=nfl_id][order(-N)]$nfl_id[1]
cat("figure 1 player:",feat$display_name[feat$nfl_id==who],"rushes",sum(st$nfl_id==who),"\n")
dr<-s8$drills[drill_name=="PASS_RUSH_DRILL"&nfl_id==who][order(event_id,sec)]
dr[,`:=`(up=x-x[1],raw=y[.N]-y[1],n=.N),by=event_id][,`:=`(lat=(y-y[1])*sign(raw)),by=event_id]
dr[,rep:=paste0(ifelse(raw<0,"Rep 1","Rep 2"))]
g<-as.data.table(readRDS(paste0(D,"rush_tracking.rds"))$tracking)[nfl_id==who&t>=-0.05&t<=2.05]
pc<-readRDS(paste0(D,"path_classes.rds"));si<-as.data.table(pc$snap_info)[nfl_id==who,.(game_id,play_id,play_direction)]
g<-merge(merge(g,si,by=c("game_id","play_id")),st[nfl_id==who,.(game_id,play_id)],by=c("game_id","play_id"))[order(game_id,play_id,t)]
g[,`:=`(up=(x-x[1])*ifelse(play_direction=="left",1,-1),lat=(y-y[1])*sign(26.65-y[1]),k=round(t*10)),by=.(game_id,play_id)]
chk<-merge(g[k==20,.(game_id,play_id,up,lat)],as.data.table(pc$features)[nfl_id==who,.(game_id,play_id,advance_h,lateral_h)],by=c("game_id","play_id"))
cat("check vs step 2: r up",cor(chk$up,chk$advance_h,use="c"),"r lat",cor(chk$lat,chk$lateral_h,use="c"),"\n")
avg<-g[,.(up=mean(up),lat=mean(lat)),by=k]
p1<-ggplot(dr,aes(lat,up,colour=rep,linetype=rep))+geom_path(linewidth=.8)+scale_colour_manual(values=c(blue,orange))+coord_equal(xlim=c(-1,20.5),ylim=c(-.5,11))+
  labs(x="Yards across the field",y="Yards upfield")+theme(legend.position=c(.8,.3))
p2<-ggplot(g,aes(lat,up))+geom_path(aes(group=paste(game_id,play_id)),colour=muted,alpha=.10,linewidth=.25)+geom_path(data=avg,colour=blue,linewidth=1.1)+
  coord_equal(xlim=c(-4,8),ylim=c(-1,7.5))+labs(x="Yards toward middle of field",y="Yards upfield")
save(p1+p2+plot_layout(widths=c(1.75,1.3))+plot_annotation(tag_levels="a"),"fig1_paths",7,2.4)

## Figure 2: attempt 1 against attempt 2
adj<-function(dn,m){d<-s8$attempts[drill_name==dn&order<=2];w<-merge(d[order==1],d[order==2],by="nfl_id");x<-w[[paste0(m,".x")]];y<-w[[paste0(m,".y")]];k<-!is.na(x)&!is.na(y);w<-w[k];x<-x[k];y<-y[k]
  f<-function(v)resid(lm(v~factor(w$position.x)+factor(w$draft_year.x)));cl<-function(e)pmin(pmax(e,quantile(e,.005)),quantile(e,.995));r<-cor(cl(f(x)),cl(f(y)));z<-function(v)as.numeric(scale(cl(f(v))))
  data.table(a=z(x),b=z(y),r=r,n=length(x),t=paste0(ifelse(dn=="FORTY_YARD_DASH","40-yard dash: ","Pass rush drill: "),tolower(lab[m])))}
sc<-rbind(adj("FORTY_YARD_DASH","top_speed"),adj("PASS_RUSH_DRILL","top_speed"),adj("PASS_RUSH_DRILL","peak_turn"),adj("PASS_RUSH_DRILL","peak_accel"));sc[,t:=factor(t,unique(t))]
la<-unique(sc[,.(t,l=sprintf("r = %.2f\nn = %d",r,n))]);print(la)
p<-ggplot(sc,aes(a,b))+geom_abline(colour=muted,linewidth=.3,linetype=2)+geom_point(colour=blue,alpha=.45,size=.8,stroke=0)+geom_text(data=la,aes(-3.3,3.2,label=l),hjust=0,vjust=1,size=2.5,lineheight=.95,family="Helvetica")+
  facet_wrap(~t,nrow=1)+coord_equal(xlim=c(-3.9,3.9),ylim=c(-3.9,3.9))+labs(x="First attempt (SD)",y="Second attempt (SD)")+theme(strip.text=element_text(size=7))
save(p,"fig2_attempts",7,2.15)

## Figure 3: reliability of every drill and measure
nm<-c(FORTY_YARD_DASH="40-yard dash",PASS_RUSH_DRILL="Pass rush",GAUNTLET_DRILL="Gauntlet",LINE_DRILL="Line drill",PASS_RUSH_DROP="Pass rush drop",SHORT_SHUTTLE="Short shuttle",SHORT_ZONE_BREAKS="Short zone breaks",THREE_CONE_DRILL="3-cone",CORNER_ROUTE="Corner route",BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION="Backpedal, 45° break")
R<-as.data.frame(s8$reliability)%>%filter(!(drill_name=="FORTY_YARD_DASH"&measure=="peak_brake"))%>%mutate(drill=nm[drill_name],m=factor(lab[measure],lab))
stopifnot(!anyNA(R$drill));o<-R%>%filter(measure=="top_speed")%>%arrange(r)%>%pull(drill);R$drill<-factor(R$drill,o)
p<-ggplot(R,aes(r,drill))+geom_vline(xintercept=0,colour=muted,linewidth=.3)+geom_vline(xintercept=.7,colour=muted,linewidth=.3,linetype=2)+geom_linerange(aes(xmin=low,xmax=high),colour=blue,linewidth=.5,alpha=.6)+geom_point(colour=blue,size=1.4)+
  facet_wrap(~m,nrow=1)+scale_x_continuous(breaks=c(0,.5,1),labels=c("0","0.5","1"))+coord_cartesian(xlim=c(-.55,1))+labs(x="Correlation between first and second attempts",y=NULL)
save(p,"fig3_reliability",7,2.4)

## Figure 4: averaging more pass rush reps
q<-R%>%filter(drill_name=="PASS_RUSH_DRILL");k<-seq(1,20,.25);sb<-bind_rows(lapply(seq_len(nrow(q)),function(i)data.frame(m=q$m[i],k,rel=k*q$r[i]/(1+(k-1)*q$r[i]))))
en<-sb%>%filter(k==20)%>%arrange(rel)%>%mutate(y=rel);en$y[en$m=="Top speed"]<-en$rel[en$m=="Top speed"]+.05;en$y[en$m=="Braking"]<-en$rel[en$m=="Braking"]+.0
en$y[en$m=="Turning"]<-en$rel[en$m=="Turning"]-.005
p<-ggplot(sb,aes(k,rel,group=m))+geom_hline(yintercept=.7,colour=muted,linewidth=.3,linetype=2)+geom_line(aes(colour=m=="Turning"),linewidth=.6)+geom_text(data=en,aes(20.4,y,label=m),hjust=0,size=2.4,family="Helvetica")+
  scale_colour_manual(values=c(`TRUE`=orange,`FALSE`=blue),guide="none")+scale_x_continuous(breaks=c(1,2,5,10,15,20))+coord_cartesian(xlim=c(1,20),ylim=c(0,1),clip="off")+labs(x="Pass rush reps averaged",y="Projected reliability")+theme(plot.margin=margin(3,46,2,3))
save(p,"fig4_reps",3.35,2.2)

## Figure 5: weight
L<-s8$linemen_data;nm2<-c(BACK_PEDAL_AND_REACT="Backpedal, react",BODY_CONTROL_DRILL="Body control",FORTY_YARD_DASH="40-yard dash",FOUR_BAG_AGILITY_DRILL="Four-bag agility",FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION="Wave, lateral reaction",PASS_RUSH_DRILL="Pass rush",RUN_AND_CLUB_DRILL="Run and club",RUN_THE_HOOP_DRILL="Run the hoop")
K<-s8$links%>%mutate(drill=nm2[drill_name]);stopifnot(!anyNA(K$drill));K$drill<-factor(K$drill,K%>%filter(model=="Before weight")%>%arrange(r)%>%pull(drill))
K$model<-factor(ifelse(K$model=="Before weight","Weight ignored","Weight held fixed"),c("Weight ignored","Weight held fixed"))
p1<-ggplot(L,aes(combine_weight,game_score,colour=side,shape=side))+geom_point(size=1.3,alpha=.85)+geom_smooth(aes(group=1),method="lm",formula=y~x,se=FALSE,colour=ink,linewidth=.5)+scale_colour_manual(values=c(Edge=blue,Interior=orange))+labs(x="Combine weight (lb)",y="In-game movement score (SD)")+theme(legend.position=c(.82,.92))
p2<-ggplot(K,aes(r,drill))+geom_vline(xintercept=0,colour=muted,linewidth=.3)+geom_line(aes(group=drill),colour="#c4c4c4",linewidth=.6)+geom_point(aes(colour=model,shape=model),size=1.8)+scale_colour_manual(values=c(blue,orange))+labs(x="Correlation with in-game movement",y=NULL)+theme(legend.position="top")
save(p1+p2+plot_annotation(tag_levels="a"),"fig5_weight",7,2.5)

## Figure 6: tracking features against traits, all controls fixed
fl<-c(forty_top_speed="40: top speed",forty_t10_30="40: time from 10 to 30 yd",pr_speed5="Pass rush: first-5-yd speed",pr_turn_deg="Pass rush: total turning");tl<-c(speed_1s="Speed at 1 s",lateral_h="Net inside movement",bend_given_speed="Bend")
S<-as.data.frame(s6$screens)%>%filter(adjust=="with_controls")%>%mutate(f=factor(fl[feature],rev(fl)),tr=factor(tl[response],tl));stopifnot(nrow(S)==12,all(S$low<0&S$high>0))
p<-ggplot(S,aes(effect_sd,f))+geom_vline(xintercept=0,colour=muted,linewidth=.3)+geom_linerange(aes(xmin=low,xmax=high),colour=blue,linewidth=.5,alpha=.6)+geom_point(colour=blue,size=1.5)+facet_wrap(~tr)+labs(x="Change in in-game trait (SD) per SD of drill feature",y=NULL)
save(p,"fig6_effects",7,1.65)

## Figure 7: pressure
V<-c("main"="Main model","draft slot and production held fixed"="+ draft slot, production","team removed from trait"="Team removed from trait")
F<-as.data.frame(s7$fits)%>%filter(version%in%names(V))%>%mutate(v=factor(V[version],rev(V)),tr=factor(tl[trait],tl));stopifnot(nrow(F)==9)
p1<-ggplot(F,aes(odds_ratio,v))+geom_vline(xintercept=1,colour=muted,linewidth=.3)+geom_linerange(aes(xmin=or_low,xmax=or_high),colour=blue,linewidth=.5,alpha=.6)+geom_point(colour=blue,size=1.5)+facet_wrap(~tr,ncol=1)+labs(x="Odds ratio for pressure per SD of trait",y=NULL)
src<-readLines(file.path(dirname(D),"../bdb27/exploration/movement/bend_2026.R"),warn=FALSE)
B<-local({src<-src[!grepl('^t1\\(|^print|^b<-',src)];src<-sub('D<-"[^"]*"',paste0('D<-"',D,'"'),src);src<-sub('I<-[^;]*$',paste0('I<-"',I,'/"'),src);e<-new.env(parent=globalenv());capture.output(eval(parse(text=src),e));e$d})
stopifnot(nrow(B)==23)
p2<-ggplot(B,aes(blup_bend_given_speed,p26,size=n26))+geom_smooth(aes(weight=n26),method="lm",formula=y~x,colour=ink,fill="#d9d9d9",linewidth=.5,show.legend=FALSE)+geom_point(colour=blue,alpha=.7)+scale_size_area(max_size=3.2,breaks=c(200,400,600))+labs(x="Bend, 2023\u201325 (yd/s², adjusted)",y="Pressures per 100 snaps, 2026",size="2026 snaps")+theme(legend.position="right",legend.title=element_text(size=7))
save(p1+p2+plot_layout(widths=c(1,1.15))+plot_annotation(tag_levels="a"),"fig7_pressure",7,2.7)
