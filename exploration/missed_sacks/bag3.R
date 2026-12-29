suppressMessages(library(dplyr)); set.seed(2027); S<-commandArgs(TRUE)[1]
D<-"nfl-big-data-bowl-2027/cache_pass_rush/"; rd<-function(f)readRDS(paste0(D,f))
sn<-rd("snap_traits.rds")%>%mutate(season=factor(season),down=factor(down)); f<-rd("combine_features.rds")$features%>%filter(in_game_sample)
C<-c("y_offset","depth0","down","yards_to_go","season")
for(v in c("get_off_sec")){sn$a<-resid(lm(reformulate(C,v),sn,na.action=na.exclude));sn$tm<-resid(lm(reformulate(c(C,"team_abbr"),v),sn,na.action=na.exclude))}
g<-sn%>%group_by(nfl_id)%>%summarise(getoff=mean(a,na.rm=T),getoff_team=mean(tm,na.rm=T),raw=mean(get_off_sec,na.rm=T),n=n())
e<-rd("snaps.rds")$rush%>%group_by(nfl_id)%>%summarise(es=mean(lined_up_position=="EDGE"))
b<-read.csv(file.path(S,"bag_turn.csv")); b$draft_year<-NULL
d<-f%>%inner_join(g,by="nfl_id")%>%inner_join(e,by="nfl_id")%>%left_join(b,by="nfl_id")%>%mutate(yr=factor(draft_year))
cat("raw get-off mean",round(mean(d$raw),2)," sd of adjusted player averages",round(sd(d$getoff),3),"\n")
go<-function(d,y,x,ctl,lab){q<-d[complete.cases(d[,c(y,x,ctl)]),];rs<-function(v)if(length(ctl))resid(lm(reformulate(ctl,v),q))else q[[v]]-mean(q[[v]]);A<-rs(x);B<-rs(y);r<-cor(A,B);n<-nrow(q);k<-if(length(ctl))qr(model.matrix(reformulate(ctl),q))$rank-1 else 0;z<-atanh(r)+c(-1.96,1.96)/sqrt(n-k-3);p<-(1+sum(abs(replicate(4000,cor(sample(A),B)))>=abs(r)))/4001;cat(sprintf("%-46s n=%d r=%.2f [%.2f, %.2f] p=%.3f spearman=%.2f\n",lab,n,r,tanh(z[1]),tanh(z[2]),p,cor(A,B,method="spearman")))}
te<-filter(d,es>=.7); W<-c("weight","yr")
go(te,"getoff","turn_total",W,"MAIN total turn, true edges")
go(te,"getoff","turn_total",character(0),"no controls"); go(d,"getoff","turn_total",W,"all rushers"); go(filter(te,n>=100),"getoff","turn_total",W,"100+ rushes"); go(te,"getoff_team","turn_total",W,"team removed")
go(te,"getoff","turn_total",c(W,"approach"),"also approach speed fixed")
for(x in c("turn_tight","stop_time","go_time","approach"))go(te,"getoff",x,W,paste("part:",x))
cat("comparison\n"); go(te,"getoff","ten_yd_split",W,"10-yd split"); go(te,"getoff","forty",W,"40"); go(te,"getoff","vertical",W,"vertical"); go(te,"getoff","weight","yr","weight")
q<-te[complete.cases(te[,c("getoff","turn_total")]),]; m<-lm(getoff~turn_total+weight+yr,q); cat("slope: +0.1s turn =",round(100*coef(m)["turn_total"],1),"ms get-off; drop-one t range",round(range(sapply(1:nrow(q),function(i)summary(update(m,data=q[-i,]))$coef["turn_total",3])),2),"\n")
