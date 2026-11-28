# Read concatenated verified metrics.csv files plus explicit terminal inventory.
# No test data may enter this script. Inventory: recipe,status,reason.
BEGIN {FS=OFS=","; daily=2566.487685984; n_expected=split("L01 L02 D01 D02 D03 R01 R02 R03 C01 C02 A01 T01 T02 T03",ids," ");for(i=1;i<=n_expected;i++)expected[ids[i]]=1}
function fail(s){print "selection failure: " s > "/dev/stderr";fatal=1;exit 1}
ARGIND==1 {
 if(FNR==1){if($0!="recipe,status,reason")fail("inventory header");next}
 if(NF!=3||!($1 in expected)||($1 in status)||($2!="verified"&&$2!="failed"))fail("invalid terminal inventory " $0)
 if($2=="failed"&&$3=="")fail("missing failure reason")
 status[$1]=$2;reason[$1]=$3;next
}
FNR==1 {if($0!="recipe,lead,n,mae_mw,rmse_mw,wape_pct,bias_mw")fail("metric header");next}
$2==0 {
 if(NF!=7||status[$1]!="verified"||($1 in mae)||$3!=419928||$4 !~ /^[0-9]+([.][0-9]+)?$/||$4<=0)fail("invalid aggregate " $0)
 mae[$1]=$4+0;rmse[$1]=$5+0;wape[$1]=$6+0;next
}
END{
 if(fatal)exit 1
 if(length(status)!=n_expected)fail("incomplete terminal inventory")
 for(i in expected){if(status[i]=="verified"&&!(i in mae))fail("missing verified result " i);if(status[i]=="failed"&&(i in mae))fail("failed candidate with metrics " i)}
 print "rank,recipe,status,mae_mw,rmse_mw,wape_pct,daily_skill_pct,finalist,reason"
 for(rank=1;rank<=length(mae);rank++){
  best=""
  for(id in mae)if(!(id in used)&&(best==""||mae[id]<mae[best]||(mae[id]==mae[best]&&id<best)))best=id
  if(best=="")fail("sort failure")
  used[best]=1;sel=(rank<=3&&mae[best]<daily)||(rank==1&&mae[best]>=daily)
  printf "%d,%s,verified,%.9f,%.9f,%.9f,%.9f,%s,\n",rank,best,mae[best],rmse[best],wape[best],100*(1-mae[best]/daily),sel?"yes":"no"
  if(sel)chosen++
 }
 for(i=1;i<=n_expected;i++){id=ids[i];if(status[id]=="failed")print "",id,"failed","","","","","no",reason[id]}
 if(chosen<1||chosen>3)fail("invalid finalist count")
}
