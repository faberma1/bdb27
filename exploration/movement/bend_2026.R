# Does 2023-25 bend predict 2026 pressure? Plan fixed before looking:
# true edge rushers (>=70% edge rushes), >=150 defensive snaps in 2026 (PFR), pressures per 100 snaps.
# Main test: bend with weight held fixed, two-sided p < .05. Everything else is a sensitivity check.
# Run from the project folder: Rscript bdb27/exploration/movement/bend_2026.R outputs/intermediate
suppressMessages(library(dplyr)); set.seed(2026)
D<-"nfl-big-data-bowl-2027/cache_pass_rush/";I<-paste0(commandArgs(TRUE)[1],"/")
sh<-readRDS(paste0(D,"snaps.rds"))$rush%>%group_by(nfl_id)%>%summarise(share=mean(lined_up_position=="EDGE"))
f<-readRDS(paste0(D,"combine_features.rds"))$features%>%filter(in_game_sample)%>%select(nfl_id,display_name,weight,ten_yd_split,log_pick,prod=ngs_college_production_score)
p<-readRDS(paste0(D,"player_traits.rds"))$player_traits%>%select(nfl_id,snaps,starts_with("blup_"))
past<-readRDS(paste0(D,"snaps.rds"))$rush%>%filter(lined_up_position=="EDGE",!(pressure&unblocked_pressure%in%1))%>%group_by(nfl_id)%>%summarise(past=100*mean(pressure))
x<-read.csv(paste0(I,"ext_players.csv"))%>%filter(!is.na(nfl_id),!is.na(pfr_id))%>%transmute(nfl_id=as.integer(as.numeric(nfl_id)),pfr=pfr_id)%>%distinct(nfl_id,.keep_all=TRUE)
sn<-read.csv(paste0(I,"snap26.csv"))%>%filter(game_type=="REG",defense_snaps>0)%>%distinct(game_id,pfr_player_id,.keep_all=TRUE)
z<-read.csv(paste0(I,"pfr26.csv"))%>%distinct(game_id,pfr_player_id,.keep_all=TRUE)%>%select(game_id,pfr_player_id,def_pressures)
sn<-filter(sn,game_id%in%(count(z,game_id)%>%filter(n>=15)%>%pull(game_id))) # games with no or partial pressure stats are dropped, not counted as zero pressure
s<-left_join(sn,z,by=c("game_id","pfr_player_id"))%>%group_by(pfr=pfr_player_id)%>%summarise(n26=sum(defense_snaps),p26=100*sum(coalesce(def_pressures,0))/n26,team=last(team))
a<-f%>%inner_join(p,by="nfl_id")%>%left_join(sh,by="nfl_id")%>%left_join(past,by="nfl_id")%>%left_join(x,by="nfl_id")%>%left_join(s,by="pfr")
cat("weeks",range(sn$week),"| true edge",sum(a$share>=.7),"| no 2026 id",sum(is.na(a$pfr[a$share>=.7])),"| no 2026 snaps",sum(is.na(a$n26[a$share>=.7])),"| under 150",sum(a$n26[a$share>=.7]<150,na.rm=TRUE),"\n")
t1<-function(v,ctl,l,cut=.7,mins=150){d<-a%>%filter(share>=cut,n26>=mins)%>%select(all_of(c(v,ctl,"p26","n26")))%>%na.omit()
 w<-sqrt(1/(2+600/d$n26));X<-cbind(1,as.matrix(d[ctl]))*w;q<-qr(X);rs<-function(u)qr.resid(q,u*w);u<-rs(d[[v]]);y<-rs(d$p26);r<-sum(u*y)/sqrt(sum(u^2)*sum(y^2));n<-nrow(d);k<-length(ctl)
 pv<-(1+sum(abs(replicate(5000,{i<-sample(n);sum(u[i]*y)/sqrt(sum(u^2)*sum(y^2))}))>=abs(r)))/5001;ci<-tanh(atanh(r)+c(-1.96,1.96)/sqrt(n-k-3))
 cat(sprintf("%-52s n=%d r=%+.2f [%+.2f, %+.2f] p=%.3f | per SD %+.2f pressures/100 snaps\n",l,n,r,ci[1],ci[2],pv,sum(u*y)/sum(u^2)*sd(d[[v]])))}
b<-"blup_bend_given_speed"
t1(b,"weight","MAIN bend, weight fixed");t1(b,character(0),"bend alone");t1(b,c("weight","past"),"bend, also past pressure rate");t1(b,c("weight","log_pick","prod"),"bend, draft slot + production")
t1("blup_team_bend_given_speed","weight","bend, team removed");t1(b,"weight","bend, 85% edge cutoff",.85);t1(b,"weight","bend, 50% cutoff",.5);t1(b,"weight","bend, 300+ snaps",.7,300)
t1("blup_lateral_h","weight","net movement");t1("blup_speed_1s","weight","speed at 1 s");t1("ten_yd_split","weight","10-yd split (lower = faster)");t1("past","weight","past pressure rate (comparison)")
d<-a%>%filter(share>=.7,n26>=150);cat("range of drop-one r:",range(sapply(seq_len(nrow(d)),function(i){e<-d[-i,];cor(resid(lm(p26~weight,e)),resid(lm(blup_bend_given_speed~weight,e)))})),"\n")
print(as.data.frame(d%>%arrange(desc(blup_bend_given_speed))%>%transmute(display_name,bend=round(blup_bend_given_speed,2),past=round(past,1),p26=round(p26,1),n26)))
