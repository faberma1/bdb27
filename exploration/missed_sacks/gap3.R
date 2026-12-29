suppressMessages({library(dplyr);library(tidyr)}); set.seed(2027)
D<-"nfl-big-data-bowl-2027/cache_pass_rush/"; rd<-function(f)readRDS(paste0(D,f))
sn<-rd("snap_traits.rds")%>%mutate(season=factor(season),down=factor(down)); I<-rd("combine_inventory.rds"); f<-rd("combine_features.rds")$features%>%filter(in_game_sample)
R<-c("speed_1s","peak_speed"); for(r in R) sn[[paste0(r,"_a")]]<-resid(lm(reformulate(c("y_offset","depth0","down","yards_to_go","season"),r),sn,na.action=na.exclude))
sn<-filter(sn,nfl_id%in%f$nfl_id)
stat<-function(r){v<-paste0(r,"_a");d<-data.frame(id=sn$nfl_id,g=sn$game_id,x=sn[[v]])%>%filter(!is.na(x));m<-d%>%group_by(id)%>%summarise(m=mean(x),n=n());e<-d%>%left_join(m,by="id")%>%group_by(id,g)%>%summarise(s=sum(x-m),.groups="drop")%>%group_by(id)%>%summarise(ss=sum(s^2),G=n());m%>%left_join(e,by="id")%>%mutate(se=sqrt(ss*G/(G-1))/n)%>%select(nfl_id=id,m,se,n)}
# ---- drills: mean over attempts, centred by draft year on all edge players
dr<-c("PASS_RUSH_DRILL","RUN_THE_HOOP_DRILL","RUN_AND_CLUB_DRILL","FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION","BODY_CONTROL_DRILL","FOUR_BAG_AGILITY_DRILL","BACK_PEDAL_AND_REACT")
sh<-c("passrush","hoop","club","wave","body","fourbag","backpedal")
a<-I$attempt_metrics%>%filter(drill_name%in%dr)%>%mutate(k=sh[match(drill_name,dr)])%>%group_by(k,nfl_id,draft_year)%>%summarise(top=mean(max_speed),acc=mean(peak_accel),.groups="drop")%>%group_by(k,draft_year)%>%mutate(top=top-mean(top),acc=acc-mean(acc))%>%group_by(k)%>%mutate(top=top/sd(top),acc=acc/sd(acc))%>%ungroup()
w<-a%>%pivot_wider(id_cols=nfl_id,names_from=k,values_from=c(top,acc))
al<-function(M){M<-M[complete.cases(M),];k<-ncol(M);k/(k-1)*(1-sum(apply(M,2,var))/var(rowSums(M)))}
cat("consistency across 7 drills (alpha): top",round(al(as.matrix(w[paste0("top_",sh)])),2)," accel",round(al(as.matrix(w[paste0("acc_",sh)])),2),"\n")
w$drill_top<-ifelse(rowSums(!is.na(w[paste0("top_",sh)]))>=5,rowMeans(w[paste0("top_",sh)],na.rm=TRUE),NA);w$drill_acc<-ifelse(rowSums(!is.na(w[paste0("acc_",sh)]))>=5,rowMeans(w[paste0("acc_",sh)],na.rm=TRUE),NA)
feats<-c(paste0("top_",sh),paste0("acc_",sh),"vertical","broad_jump")
es<-rd("snaps.rds")$rush%>%group_by(nfl_id)%>%summarise(es=mean(lined_up_position=="EDGE")); f<-f%>%inner_join(es,by="nfl_id")%>%filter(es>=.7); cat("true edges",nrow(f),"\n"); sn<-filter(sn,nfl_id%in%f$nfl_id)
games<-distinct(sn,nfl_id,game_id)
for(r in R){ cat("\n=========",r,"\n"); d<-f%>%inner_join(stat(r),by="nfl_id")%>%left_join(w,by="nfl_id"); o<-filter(d,!is.na(forty),!is.na(ten_yd_split))
 cat("n official",nrow(o)," cor with 40:",round(cor(o$m,o$forty),2)," split:",round(cor(o$m,o$ten_yd_split),2)," weight:",round(cor(o$m,o$weight),2),"\n")
 m<-lm(m~forty+ten_yd_split,o); loo<-function(b,d,y="m"){sapply(seq_len(nrow(d)),function(i)predict(lm(reformulate(b,y),d[-i,]),d[i,]))}
 L<-function(b,d,y="m")1-sum((d[[y]]-loo(b,d,y))^2)/sum((d[[y]]-mean(d[[y]]))^2)
 o$exp<-loo(c("forty","ten_yd_split"),o);o$gap<-o$m-o$exp; o$fse<-sapply(seq_len(nrow(o)),function(i)predict(lm(m~forty+ten_yd_split,o[-i,]),o[i,],se.fit=TRUE)$se.fit); o$z<-o$gap/sqrt(o$se^2+o$fse^2)
 cat("R2 in-sample",round(summary(m)$r.squared,2),"held-out: 40+split",round(L(c("forty","ten_yd_split"),o),2)," +weight",round(L(c("forty","ten_yd_split","weight"),o),2),"\n")
 rs<-replicate(20,{games$h<-ave(runif(nrow(games)),games$nfl_id,FUN=function(u)rank(u)%%2);q<-sn%>%left_join(games,by=c("nfl_id","game_id"));q$x<-q[[paste0(r,"_a")]];z<-q%>%filter(!is.na(x))%>%group_by(nfl_id,h)%>%summarise(v=mean(x),n=n(),.groups="drop")%>%pivot_wider(names_from=h,values_from=c(v,n))%>%inner_join(o,by="nfl_id")%>%filter(n_0>=20,n_1>=20);cor(resid(lm(v_0~forty+ten_yd_split,z)),resid(lm(v_1~forty+ten_yd_split,z)))})
 cat("does the gap repeat? split-half r",round(median(rs),2)," 5-95%",round(quantile(rs,c(.05,.95)),2),"\n")
 print(o%>%arrange(desc(gap))%>%transmute(display_name,yr=draft_year,pos=nfl_position,wt=weight,forty,split=ten_yd_split,n,actual=round(m,2),expected=round(exp,2),gap=round(gap,2),z=round(z,1))%>%as.data.frame(),row.names=FALSE)
 cat("what goes with the gap: "); for(v in c("weight","height","arm_length","log_pick","ngs_college_production_score","vertical","broad_jump","n"))cat(v,round(cor(o$gap,o[[v]],use="c"),2),"; ");cat("\n")
 # partial correlations with shuffle max-stat
 pc<-function(d,b,v){q<-d[complete.cases(d[,c("m",b,v)]),];c(r=cor(resid(lm(reformulate(b,"m"),q)),resid(lm(reformulate(b,v),q))),n=nrow(q))}
 tests<-list(all42_weight=list(d,"weight"),gap32_40split=list(o,c("forty","ten_yd_split")),gap32_40splitwt=list(o,c("forty","ten_yd_split","weight")))
 for(nm in names(tests)){dd<-tests[[nm]][[1]];b<-tests[[nm]][[2]]
  mn<-sapply(c("drill_top","drill_acc"),function(v)pc(dd,b,v));p<-sapply(c("drill_top","drill_acc"),function(v){k<-pc(dd,b,v);t<-k[1]*sqrt((k[2]-2-length(b))/(1-k[1]^2));2*pt(-abs(t),k[2]-2-length(b))})
  cat("\n[",nm,"] MAIN composite top r=",round(mn[1,1],2)," p=",round(p[1],3)," n=",mn[2,1]," | composite accel r=",round(mn[1,2],2)," p=",round(p[2],3),"\n",sep="")
  k<-t(sapply(feats,function(v)pc(dd,b,v)));k<-as.data.frame(k);df<-k$n-2-length(b);k$p<-2*pt(-abs(k$r*sqrt(df/(1-k$r^2))),df);k$q<-p.adjust(k$p,"BH");print(round(k[order(k$p),][1:6,],3))
  q<-dd[complete.cases(dd[,c("m",b,"drill_top")]),];cat("held-out R2 base",round(L(b,q),2)," +drill top composite",round(L(c(b,"drill_top"),q),2),"\n")}}
