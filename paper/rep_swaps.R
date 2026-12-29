# Share of player pairs that swap order between reps. Run from the folder holding s8.rds.
suppressMessages({library(data.table);library(dplyr)});s<-readRDS("s8.rds");A<-s$attempts
sw<-function(dn,m){d<-A[drill_name==dn&order<=2];w<-merge(d[order==1],d[order==2],by="nfl_id");x<-w[[paste0(m,".x")]];y<-w[[paste0(m,".y")]];k<-!is.na(x)&!is.na(y);w<-w[k];f<-function(v)resid(lm(v[k]~factor(w$position.x)+factor(w$draft_year.x)));x<-f(x);y<-f(y)
 i<-combn(length(x),2);cat(dn,m,"n",length(x),"share of pairs that swap",round(mean(sign(x[i[1,]]-x[i[2,]])!=sign(y[i[1,]]-y[i[2,]])),3),"\n")}
sw("FORTY_YARD_DASH","top_speed");for(m in c("top_speed","peak_turn","peak_accel"))sw("PASS_RUSH_DRILL",m)
ms<-c("top_speed","peak_accel","peak_brake","peak_turn");L<-as.data.table(s$linemen_data);p<-A[drill_name=="PASS_RUSH_DRILL"&nfl_id%in%L$nfl_id,lapply(.SD,mean),by=nfl_id,.SDcols=ms];p$sc<-rowMeans(scale(as.matrix(p[,..ms])));L<-merge(L,p[,.(nfl_id,sc)],by="nfl_id")
cat("drill score vs weight",cor(resid(lm(sc~spot+class,L)),resid(lm(combine_weight~spot+class,L))),nrow(L),"\n")
