# Independent GNU awk reconstruction from official balance CSVs.
# The first seven columns are explicitly verified against each original header.
# Input: twenty raw balance CSVs followed by the canonical Rust-filtered CSV.
BEGIN {
 FS=OFS=","
 epoch=mktime("2000 01 01 00 00 00",1)
 start=mktime("2016 01 01 00 00 00",1)
 valid=mktime("2022 01 01 00 00 00",1)
 test=mktime("2024 01 01 00 00 00",1)
 stop=mktime("2026 01 01 00 00 00",1)
 print "origin_minute,split" > origins
 print "split,possible,eligible,missing_history,missing_target,missing_both" > counts
}
function fail(s) { print "audit failure: " s > "/dev/stderr"; fatal=1; exit 1 }
function unquote(s) { sub(/\r$/,"",s); if(s ~ /^".*"$/) { sub(/^"/,"",s);sub(/"$/,"",s) } return s }
function timevalue(s, a,h,t) {
 s=unquote(s)
 if(!match(s,/^([0-9]{2})\/([0-9]{2})\/([0-9]{4}) ([0-9]{1,2}):00:00 (AM|PM)$/,a)) fail("unexpected time " s)
 h=a[4]+0
 if(h<1||h>12) fail("bad twelve-hour time " s)
 h=h%12+(a[5]=="PM"?12:0)
 t=mktime(sprintf("%d %d %d %d 0 0",a[3],a[1],a[2],h),1)
 if(strftime("%Y-%m-%d %H",t,1)!=sprintf("%04d-%02d-%02d %02d",a[3],a[1],a[2],h)) fail("normalized invalid date " s)
 return t
}
function number(s) {
 s=unquote(s)
 if(s=="") return ""
 if(s !~ /^-?[0-9]+([.][0-9]+)?$/) fail("invalid raw MW " s)
 return sprintf("%.15g",s+0)
}
ARGIND<ARGC-1 && FNR==1 {
 if(unquote($1)!="Balancing Authority"||unquote($2)!="Data Date"||unquote($3)!="Hour Number"||unquote($4)!="Local Time at End of Hour"||unquote($5)!="UTC Time at End of Hour"||unquote($6)!="Demand Forecast (MW)"||unquote($7)!="Demand (MW)") fail("unexpected first seven columns " FILENAME)
 files++; next
}
ARGIND<ARGC-1 {
 if(unquote($1)!="ERCO") next
 t=timevalue($5); l=timevalue($4)
 if(t in raw) fail("duplicate UTC raw timestamp " t)
 if(strftime("%Y-%m-%d %H:%M",t)!=strftime("%Y-%m-%d %H:%M",l,1)) fail("local offset disagrees with America/Chicago " t)
 raw[t]=1; local[t]=strftime("%Y-%m-%d %H:%M",l,1)
 load[t]=number($7); forecast[t]=number($6)
 selected++
 if(t<start||t>=stop) outside++
 next
}
ARGIND==ARGC-1 && FNR==1 {
 if($0!="utc_minute,utc_end,local_end,demand_mw,operator_forecast_mw,status") fail("canonical header")
 next
}
ARGIND==ARGC-1 {
 t=start+rows*3600
 if(NF!=6 || $1!=(t-epoch)/60 || $2!=strftime("%Y-%m-%d %H:%M",t,1)) fail("canonical UTC grid at row " FNR)
 if(t in raw) {
  if($6!="reported"||$3!=local[t]||number($4)!=load[t]||number($5)!=forecast[t]) fail("raw/canonical mismatch " $2)
  if($4!="" && $4+0>0) { good[rows]=1; usable++ }
  else missing++
 } else {if($6!="absent"||$3!=""||$4!=""||$5!="") fail("absent mismatch " $2); absent++}
 rows++
}
END {
 if(fatal) exit 1
 if(files!=20||selected!=87672||rows!=87672||outside!=7||absent!=7||missing!=288||usable!=87377) fail("unexpected source counts")
 # Full 168 hourly observations ending origin-2h, and 24 labels origin+1..+24.
 # The two unavailable intervening observations are intentionally not required.
 for(i=0;i<rows;i++) prefix[i+1]=prefix[i]+(i in good?0:1)
 for(i=169;i+24<rows;i++){
  t=start+i*3600; a=t+3600; b=t+24*3600
  partition=(b<valid?"train":(a>=valid&&b<test?"validation":(a>=test&&b<stop?"test":"")))
  if(partition=="") continue
  possible[partition]++
  x=prefix[i-1]-prefix[i-169]; y=prefix[i+25]-prefix[i+1]
  if(x&&y) both[partition]++; else if(x) hist[partition]++; else if(y) targ[partition]++
  else { eligible[partition]++; print (t-epoch)/60,partition > origins }
 }
 for(k=1;k<=3;k++) {
  partition=(k==1?"train":(k==2?"validation":"test"))
  if(eligible[partition]<1 || possible[partition]!=eligible[partition]+hist[partition]+targ[partition]+both[partition]) fail("invalid cohort")
  print partition,possible[partition],eligible[partition],hist[partition]+0,targ[partition]+0,both[partition]+0 > counts
 }
 print "independent_source,files,selected,rows,outside,absent,missing,usable"
 print "pass",files,selected,rows,outside,absent,missing,usable
}
