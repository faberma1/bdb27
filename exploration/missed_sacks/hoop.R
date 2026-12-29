suppressMessages({library(dplyr);library(lmerTest)})
C<-readRDS("nfl-big-data-bowl-2027/cache_pass_rush/combine_features.rds");I<-readRDS("nfl-big-data-bowl-2027/cache_pass_rush/combine_inventory.rds");s<-readRDS("nfl-big-data-bowl-2027/cache_pass_rush/player_traits.rds");sn<-readRDS("nfl-big-data-bowl-2027/cache_pass_rush/snap_traits.rds")
h<-I$attempt_metrics%>%filter(drill_name=="RUN_THE_HOOP_DRILL",!is.na(peak_lat_acc))%>%group_by(nfl_id)%>%summarise(hoop=mean(peak_lat_acc),att=n())
d<-C$features%>%filter(in_game_sample)%>%inner_join(select(s$player_traits,nfl_id,starts_with("blup_")),by="nfl_id")%>%left_join(h,by="nfl_id")
d$hoop_z<-as.numeric(scale(d$hoop)); P<-"ngs_college_production_score_z"
cat("have hoop:",sum(!is.na(d$hoop)),"of",nrow(d),"\n"); print(summary(d$hoop))
y<-"blup_bend_given_speed"
S<-list(PLANNED_weight_split=c("weight_z","ten_yd_split_z"),alone=character(0),weight=c("weight_z"),weight_split_prod=c("weight_z","ten_yd_split_z",P))
for(n in names(S)){a<-S[[n]];q<-d[complete.cases(d[,c(y,"hoop_z",a)]),];m<-lm(reformulate(c("hoop_z",a),y),q);k<-summary(m)$coef["hoop_z",];ci<-confint(m)["hoop_z",]/sd(q[[y]])
 w<-sn%>%inner_join(select(q,nfl_id,hoop_z,weight_z,ten_yd_split_z,all_of(P)),by="nfl_id");w$season<-factor(w$season)
 f<-lmer(reformulate(c("hoop_z",a,"y_offset","depth0","down","yards_to_go","season","(1|nfl_id)","(1|game_id)"),"bend_given_speed"),w);o<-coef(summary(f))["hoop_z",]
 cat(sprintf("%-22s n=%d effect=%.2f SD [%.2f,%.2f] t=%.2f p=%.3f | one-stage t=%.2f p=%.3f\n",n,nrow(q),k[1]/sd(q[[y]]),ci[1],ci[2],k[3],k[4],o["t value"],o["Pr(>|t|)"]))
 if(n=="PLANNED_weight_split"){cd<-cooks.distance(m);cat("  max cook",round(max(cd),2)," t range dropping one player:",round(range(sapply(seq_len(nrow(q)),function(i)summary(update(m,data=q[-i,]))$coef["hoop_z",3])),2),"\n")
  l<-function(b)sapply(seq_len(nrow(q)),function(i)q[[y]][i]-predict(lm(reformulate(b,y),q[-i,]),q[i,]))^2;T<-sum((q[[y]]-mean(q[[y]]))^2);e0<-l(a);e1<-l(c(a,"hoop_z"));set.seed(2027);b<-replicate(2000,{i<-sample(nrow(q),replace=T);sum(e0[i]-e1[i])/T});cat("  LOO R2 base",round(1-sum(e0)/T,3),"+hoop",round(1-sum(e1)/T,3),"90% int gain",round(quantile(b,c(.05,.95)),3),"\n")}}
cat("cor hoop with weight, split, drill turn:",round(cor(d$hoop,d[,c("weight","ten_yd_split","pr_turn_deg")],use="p"),2),"\n")
