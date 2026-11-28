# Independent candidate evaluation. Input: canonical grid, baseline predictions,
# candidate predictions, candidate metrics, candidate peak, candidate scale.
BEGIN {FS=OFS=",";cutoff=(mktime("2024 01 01 00 00 00",1)-mktime("2000 01 01 00 00 00",1))/60}
function fail(s){print "candidate audit failure: " s > "/dev/stderr";fatal=1;exit 1}
function finite(s){return s ~ /^[-+]?([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][-+]?[0-9]+)?$/}
function eq(a,b){return (a-b<0?b-a:a-b)<=1e-7+1e-10*(b<0?-b:b)}
function add(h,y,p,e){e=p-y;n[h]++;abs[h]+=(e<0?-e:e);sq[h]+=e*e;bias[h]+=e;sum[h]+=y}
function check(h,nn,mae,rmse,wape,b,k){if(h in seen||nn!=n[h]||nn<1||!eq(mae,abs[h]/nn)||!eq(rmse,sqrt(sq[h]/nn))||!eq(wape,100*abs[h]/sum[h])||!eq(b,bias[h]/nn))fail("metrics " h);seen[h]=1}
FNR==1 {
 if(ARGIND==1&&$0!="utc_minute,utc_end,local_end,demand_mw,operator_forecast_mw,status")fail("grid header")
 if(ARGIND==2&&$0!="origin_minute,lead,target_mw,persistence_mw,daily_mw,weekly_mw,climatology_mw,operator_mw")fail("baseline header")
 if(ARGIND==3&&$0!="origin_minute,lead,target_mw,prediction_mw")fail("prediction header")
 next
}
ARGIND==1 {if($1<cutoff&&$4!=""&&$4>0){k++;delta=$4-mean;mean+=delta/k;m2+=delta*($4-mean)};next}
ARGIND==2 {base[++nb]=$1 "," $2 "," $3; operator[nb]=($8!=""); daypred[nb]=$5+0; oppred[nb]=$8+0; next}
ARGIND==3 {
 if(NF!=4||++np>nb||($1 "," $2 "," $3)!=base[np]||!finite($4))fail("target identity/order or prediction at " FNR)
 h=$2+0;y=$3+0;p=$4+0;add(0,y,p);add(h,y,p)
 if(operator[np]){add(26,y,p);add(27,y,oppred[np]);add(28,y,daypred[np])}
 if(y>=80000){add(29,y,p);add(30,y,daypred[np])}
 if(h==1){ym=y;pm=p}else{if(y>ym)ym=y;if(p>pm)pm=p}
 if(h==24)add(25,ym,pm)
 next
}
ARGIND==4 {if(NF!=7||$1!=recipe||$2<0||$2>24)fail("lead metrics shape");check($2+0,$3,$4,$5,$6,$7);next}
ARGIND==5 {if(NF!=6||$1!=recipe)fail("peak metrics shape");check(25,$2,$3,$4,$5,$6);next}
ARGIND==6 {if(++sc!=1||NF!=3||$1!=k||!eq($2,mean)||!eq($3,sqrt(m2/k)))fail("scale");next}
END {
 if(fatal)exit 1
 if(nb!=414720||np!=nb||n[25]!=17280||length(seen)!=26||sc!=1)fail("counts")
 print "independent_candidate",recipe,"pass",np,n[25],length(seen),k
 print "subset,model,n,mae_mw,rmse_mw,wape_pct,bias_mw" > subsets
 for(h=26;h<=30;h++)if(n[h]>0){name=(h==26||h==29?recipe:(h==27?"operator":"daily"));printf "%s,%s,%d,%.9f,%.9f,%.9f,%.9f\n",(h<=28?"operator-matched":"demand-ge-80000"),name,n[h],abs[h]/n[h],sqrt(sq[h]/n[h]),100*abs[h]/sum[h],bias[h]/n[h] > subsets}
}
