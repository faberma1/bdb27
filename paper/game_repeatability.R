suppressMessages(library(dplyr)); set.seed(2027)
D<-paste0(commandArgs(TRUE)[1],"/cache_pass_rush/")
s<-readRDS(paste0(D,"snap_traits.rds")); f<-readRDS(paste0(D,"combine_features.rds"))$features%>%filter(in_game_sample)
s<-s%>%mutate(season=factor(season),down=factor(down))
cat(nrow(s),n_distinct(s$nfl_id),"\n")
one<-function(tr,team,edge){rhs<-c("y_offset","depth0","down","yards_to_go","season",if(team)"team_abbr")
 e<-unname(resid(lm(reformulate(rhs,tr),s,na.action=na.exclude)))
 d<-data.frame(id=s$nfl_id,g=s$game_id,e)%>%filter(!is.na(e)); if(edge)d<-filter(d,id%in%f$nfl_id)
 g<-d%>%group_by(id,g)%>%summarise(sx=sum(e),n=n(),.groups="drop")
 R<-function(g)replicate(2000,{h<-ave(runif(nrow(g)),g$id,FUN=function(u)rank(u)%%2)==1
  a<-rowsum(cbind(g$sx,g$n)*h,g$id);b<-rowsum(cbind(g$sx,g$n)*!h,g$id);ok<-a[,2]>=20&b[,2]>=20
  c(cor(a[ok,1]/a[ok,2],b[ok,1]/b[ok,2]),sum(ok))})
 r<-R(g)
 # player bootstrap of the median split correlation
 bt<-replicate(1000,{ids<-sample(unique(g$id),replace=TRUE);h<-ave(runif(nrow(g)),g$id,FUN=function(u)rank(u)%%2)==1
  a<-rowsum(cbind(g$sx,g$n)*h,g$id);b<-rowsum(cbind(g$sx,g$n)*!h,g$id);ok<-a[,2]>=20&b[,2]>=20
  i<-match(ids,rownames(a));i<-i[ok[i]];cor(a[i,1]/a[i,2],b[i,1]/b[i,2])})
 data.frame(trait=tr,team,edge,players=median(r[2,]),r=median(r[1,]),lo=quantile(r[1,],.05),hi=quantile(r[1,],.95),blo=quantile(bt,.025),bhi=quantile(bt,.975))}
o<-bind_rows(apply(expand.grid(t=c("speed_1s","lateral_h","bend_given_speed"),team=c(F,T),edge=TRUE,stringsAsFactors=F),1,function(z)one(z[1],as.logical(trimws(z[2])),as.logical(trimws(z[3])))))
rownames(o)<-NULL;print(o,digits=2);saveRDS(o,"game_repeatability.rds")
