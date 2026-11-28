# Input order: frozen grid, locked origins, test predictions, metrics, peak.
BEGIN {
 FS=OFS=","
 epoch=mktime("2000 01 01 00 00 00",1)
 cutoff=(mktime("2024 01 01 00 00 00",1)-epoch)/60
 names[1]="persistence";names[2]="daily";names[3]="weekly";names[4]="climatology";names[5]="operator"
}
function fail(s){ print "baseline audit failure: " s > "/dev/stderr";fatal=1;exit 1 }
function close_enough(x,y){return (x-y<0?y-x:x-y)<=1e-7+1e-10*(y<0?-y:y)}
function key(t){return strftime("%m:%w:%H",epoch+t*60)}
function add(c,m,h,y,p, k,e){k=c SUBSEP m SUBSEP h;e=p-y;n[k]++;a[k]+=(e<0?-e:e);sq[k]+=e*e;b[k]+=e;total[k]+=y}
function check(c,m,h,nn,mae,rmse,wape,bias,k){
 k=c SUBSEP m SUBSEP h
 if(k in seen||nn!=n[k]||nn<=0||!close_enough(mae,a[k]/nn)||!close_enough(rmse,sqrt(sq[k]/nn))||!close_enough(wape,100*a[k]/total[k])||!close_enough(bias,b[k]/nn))fail("metrics " c "," m "," h)
 seen[k]=1
}
FNR==1 {
 if(ARGIND==2){
  for(k in samples){nn=asort(samples[k]);med[k]=(samples[k][int((nn+1)/2)]+samples[k][int((nn+2)/2)])/2}
 }
 next
}
ARGIND==1 {
 t=$1+0
 if($4!=""&&$4+0>0){d[t]=$4+0;if(t<cutoff){k=key(t);samples[k][++cnt[k]]=d[t]}}
 if($5!=""&&$5+0>0)op[t]=$5+0
 next
}
ARGIND==2 {if($2=="test")orig[++no]=$1+0;next}
ARGIND==3 {
 i=int(rows/24)+1;h=rows%24+1;t=orig[i];target=t+60*h
 if(NF!=8||i>no||$1!=t||$2!=h||!(target in d)||$3!=d[target])fail("target/order " FNR)
 lag=(h<=22?24:48)
 expected[1]=d[t-120];expected[2]=d[target-60*lag];expected[3]=d[target-10080];expected[4]=med[key(target)]
 has=(target in op)
 if((has&&($8==""||$8!=op[target]))||(!has&&$8!=""))fail("operator value " FNR)
 expected[5]=op[target]
 y=d[target]
 if(h==1){actual_peak=y;complete=1;for(j=1;j<=5;j++)pmax[j]=expected[j]}
 if(!has)complete=0
 for(j=1;j<=5;j++){
  if(j==5&&!has)continue
  if(!close_enough($(j+3),expected[j]))fail("forecast " names[j] " row " FNR)
  if(j<5){add("all",names[j],0,y,expected[j]);add("all",names[j],h,y,expected[j])}
  if(has){add("operator-matched",names[j],0,y,expected[j]);add("operator-matched",names[j],h,y,expected[j])}
  if(expected[j]>pmax[j])pmax[j]=expected[j]
 }
 if(y>actual_peak)actual_peak=y
 if(h==24){if(complete)complete_origins++;for(j=1;j<=5;j++){if(j<5)add("all",names[j],"peak",actual_peak,pmax[j]);if(complete)add("operator-complete-origin",names[j],"peak",actual_peak,pmax[j])}}
 rows++;next
}
ARGIND==4 {if(NF!=8)fail("metrics shape");check($1,$2,$3,$4,$5,$6,$7,$8);next}
ARGIND==5 {if(NF!=7)fail("peak shape");check($1,$2,"peak",$3,$4,$5,$6,$7);next}
END{
 if(fatal)exit 1
 if(no!=17280||rows!=414720||length(seen)!=length(n))fail("counts")
 print "independent_baseline,pass,origins," no ",target_rows," rows ",metric_rows," length(seen) ",complete_operator_origins," complete_origins
}
