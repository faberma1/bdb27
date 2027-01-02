# Table 1. r = median correlation over random game splits; b_lo, b_hi = 95% interval from resampling players.
# split5, split95 = spread across random splits only (same players), as in step 3; not a confidence interval.
# old_lo, old_hi = first draft interval (one split per resample), which was too wide.
suppressMessages(library(dplyr)); set.seed(2027)
s<-readRDS(paste0(commandArgs(TRUE)[1],"/cache_pass_rush/snap_traits.rds"))%>%mutate(season=factor(season),down=factor(down))
cat("rushes",nrow(s),"players",n_distinct(s$nfl_id),"\n")
f<-function(tr,team,NS=300,B=4000){
 e<-resid(lm(reformulate(c("y_offset","depth0","down","yards_to_go","season",if(team)"team_abbr"),tr),s,na.action=na.exclude))
 g<-data.frame(id=s$nfl_id,g=s$game_id,e=unname(e))%>%filter(!is.na(e))%>%group_by(id,g)%>%summarise(sx=sum(e),n=n(),.groups="drop")
 A<-C<-matrix(NA,n_distinct(g$id),NS)
 for(k in 1:NS){h<-ave(runif(nrow(g)),g$id,FUN=function(u)rank(u)%%2)==1;a<-rowsum(cbind(g$sx,g$n)*h,g$id);b<-rowsum(cbind(g$sx,g$n)*!h,g$id);ok<-a[,2]>=20&b[,2]>=20;A[ok,k]<-a[ok,1]/a[ok,2];C[ok,k]<-b[ok,1]/b[ok,2]}
 keep<-rowMeans(!is.na(A))>.5;A<-A[keep,];C<-C[keep,];n<-nrow(A)
 wc<-function(w){W<-w*!is.na(A);x<-ifelse(is.na(A),0,A);y<-ifelse(is.na(C),0,C);m<-colSums(W);mx<-colSums(W*x)/m;my<-colSums(W*y)/m
  (colSums(W*x*y)/m-mx*my)/sqrt((colSums(W*x^2)/m-mx^2)*(colSums(W*y^2)/m-my^2))}
 r<-wc(rep(1,n));bt<-replicate(B,median(wc(tabulate(sample(n,n,TRUE),n))));one<-replicate(B,wc(tabulate(sample(n,n,TRUE),n))[sample(NS,1)])
 jk<-sapply(1:n,function(i){w<-rep(1,n);w[i]<-0;median(wc(w))})
 perm<-replicate(2000,{i<-sample(n);C2<-C[i,];median(sapply(seq(1,NS,15),function(k)cor(A[,k],C2[,k],use="c")))})
 z<-atanh(median(r))+c(-1.96,1.96)/sqrt(n-3)
 data.frame(trait=tr,team,n,r=median(r),split5=quantile(r,.05),split95=quantile(r,.95),b_lo=quantile(bt,.025),b_hi=quantile(bt,.975),old_lo=quantile(one,.025),old_hi=quantile(one,.975),fish_lo=tanh(z[1]),fish_hi=tanh(z[2]),p_perm=(1+sum(perm>=median(r)))/2001,jk_min=min(jk),jk_max=max(jk))}
G<-expand.grid(t=c("speed_1s","peak_speed","lateral_h","bend_given_speed","peak_lat_acc"),team=c(F,T),stringsAsFactors=F)
o<-bind_rows(parallel::mclapply(1:nrow(G),function(i){set.seed(i);f(G$t[i],G$team[i])},mc.cores=5));rownames(o)<-NULL;print(o,digits=2);saveRDS(o,"boot.rds")
