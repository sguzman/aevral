# GNU awk input: normalized observations, unique matched pairs, next-date daily price files.
# Only market coverage/payout parity, no probability model or scoring.
BEGIN{FS=OFS=",";cities["LAS"]="las_vegas";cities["LAX"]="los_angeles";cities["MIA"]="miami";cities["LGA"]="new_york_city";cities["SFO"]="san_francisco";quarantine="results/C022/cohort/post-close-pairs.csv";print "pair_id,event_contract,expiration_date,quantity,yes_price,no_price,pair_time" > quarantine}
function die(s){print "market cohort failure: " FILENAME ":" FNR " " s > "/dev/stderr";fatal=1;exit 1}
function utc(s,a){if(!match(s,/^2026-11-([0-9]{2})T([0-9]{2}):([0-9]{2}):([0-9]{2})(\.([0-9]{1,9}))?-06:00$/,a))die("timestamp " s); frac=substr(a[6] "000000000",1,9);return mktime("2026 11 " a[1] " " a[2] " " a[3] " " a[4],1)+21600}
ARGIND==1{if(FNR==1)next;v[$1 SUBSEP $3]=$6+0;next}
ARGIND==2{
 if(FNR==1)next
 if(!match($2,/^HRU(LAS|LAX|MIA|LGA|SFO)_112([3-7])2613_(-?[0-9]+)$/,a))next
 city=cities[a[1]];day=20+a[2];strike=a[3]+0
 target=mktime("2026 11 " day " 19 00 00",1)
 if(utc($3)!=target||frac!="000000000")die("expiry identity")
 event=city SUBSEP target
 k=$2;roster[k]=event;strikes[k]=strike;target_time[k]=target
 t=utc($7);f=frac
 if(t>target-60||(t==target-60&&f!="000000000")){post_close++;print $0 > quarantine;next}
 if($5!~/^(0|1)\.[0-9]{2}$/||$6!~/^(0|1)\.[0-9]{2}$/||$5<0||$5>1||$6<0||$6>1||$4!~/^[1-9][0-9]*$/||int(100*$5+0.5)+int(100*$6+0.5)!=100)die("pair economics")
 for(i=1;i<=4;i++){
  lead=(i==1?15:i==2?30:i==3?60:120);cut=target-60*lead
  if(t>cut||(t==cut&&f!="000000000")||t<cut-1800)continue
  idx=k SUBSEP lead
  if(!(idx in pt)||t>pt[idx]||(t==pt[idx]&&("x" f>"x" pf[idx]||(f==pf[idx]&&$1>pid[idx])))){
   pt[idx]=t;pf[idx]=f;pid[idx]=$1;stamp[idx]=$7;yes[idx]=$5;no[idx]=$6
  }
 }
 next
}
ARGIND>=3{
 if(FNR==1){if($0!="event_contract,subtype,expiration_date,date,start_price,high_price,low_price,end_price,settlement_price,pair_quantity,open_interest,vwap")die("price header");next}
 if(!($1 in roster))next
 if(!match(FILENAME,/prices-(202611[0-9]{2})\.csv$/,b))die("price filename")
 # The daily archive records settlement_price on the contract's local expiry
 # date. It is used only as payout evidence, never as a pre-cutoff predictor.
 day=strftime("%Y%m%d",target_time[$1],1)
 if(b[1]+0!=day)next
 if(utc($3)!=target_time[$1])die("price expiry")
 if($2!="YES"&&$2!="NO")die("side")
 if($9!="1.00"&&$9!="0.00")next
 idx=$1 SUBSEP $2
 if(idx in payout&&payout[idx]!=$9+0)die("conflicting payout")
 payout[idx]=$9+0
}
END{
 if(fatal)exit 1
 print "contract,city,target_utc_s,strike_f,lead_minutes,mark_time,yes_mark,no_mark,pair_id" > marks
 print "contract,city,target_utc_s,strike_f,resolution_f,yes_outcome" > outcomes
 for(k in roster){
  split(roster[k],a,SUBSEP);city=a[1];target=a[2];events[roster[k]]=1
  if(!(roster[k] in v)){missing_temp++;continue}
  y=(v[roster[k]]>strikes[k])
  if(!((k SUBSEP "YES") in payout)||!((k SUBSEP "NO") in payout)){missing_payout++;continue}
  if(payout[k SUBSEP "YES"]!=y||payout[k SUBSEP "NO"]!=1-y){mismatch++;continue}
  print k,city,target,strikes[k],v[roster[k]],y > outcomes
  valid++;valid_events[roster[k]]=1
  for(i=1;i<=4;i++){
   lead=(i==1?15:i==2?30:i==3?60:120);idx=k SUBSEP lead
   if(idx in pt){print k,city,target,strikes[k],lead,stamp[idx],yes[idx],no[idx],pid[idx] > marks;n[lead]++;e[lead SUBSEP roster[k]]=1}
  }
 }
 print "excluded_post_close_pairs," post_close+0
 print "contracts," length(roster)
 print "city_hours," length(events)
 print "payout_verified_contracts," valid+0
 print "payout_verified_city_hours," length(valid_events)
 print "missing_temperature," missing_temp+0
 print "missing_payout," missing_payout+0
 print "payout_mismatch," mismatch+0
 for(i=1;i<=4;i++){lead=(i==1?15:i==2?30:i==3?60:120);count=0;for(k in e){split(k,a,SUBSEP);if(a[1]==lead)count++}print "fresh_mark_lead_" lead "," n[lead]+0 "," count}
}
