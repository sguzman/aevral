# GNU awk; source CSVs Nov16–27 only (standard time, no DST transition).
# Output all official hourly values with valid/publication UTC seconds; fail closed.
BEGIN{FS=OFS=",";print "city,local_date,valid_utc_s,published_utc_s,kelvin_cent,F_rounded"}
function die(s){print "normalization failure: " FILENAME ":" FNR " " s > "/dev/stderr";exit 1}
function clock(s,zone,a,h){if(!match(s,/^([0-9]{1,2}):([0-9]{2})(:([0-9]{2}))? (AM|PM) (PST|EST)$/,a)||a[6]!=zone||a[1]<1||a[1]>12||a[2]>59||a[4]>59)die("clock " s);h=a[1]%12+12*(a[5]=="PM");return 3600*h+60*a[2]+a[4]}
FNR==1{
 if(!match(FILENAME,/\/([a-z_]+)-(202611[0-9]{2})\.csv$/,f))die("filename")
 city=f[1];d=f[2];if(d<20261129||d>20261130)die("date")
 zone=(city=="miami"||city=="new_york_city"?"EST":"PST")
 if(city!="miami"&&city!="new_york_city"&&city!="las_vegas"&&city!="los_angeles"&&city!="san_francisco")die("city")
 start=mktime(substr(d,1,4) " " substr(d,5,2) " " substr(d,7,2) " 00 00 00",1)+(zone=="EST"?5:8)*3600
 next
}
{ sub(/\r$/,"",$0) }
FNR==4{if($0!="Local Time,Resolution Value (F),Raw Value (Kelvin),Publication time")die("header");next}
FNR<=3{next}
NF==4&&$1!=""{
 if($2==""||$3==""||$4=="")next
 if($2!~/^-?[0-9]+$/||$3!~/^[0-9]+\.[0-9]{2}$/)die("numeric")
 t=clock($1,zone);pub=clock($4,zone);if(t%3600!=0)die("nonhour")
 if(pub<t)pub+=86400
 # Long/ambiguous late publications are excluded from feature/target corpus.
 if(pub-t>5400)next
 k=($3+0)*100;k=int(k+0.5)
 num=9*(k-27315)+16000
 rounded=(num<0?-1:1)*int(((num<0?-num:num)+250)/500)
 if(rounded!=$2+0)die("rounding")
 key=city SUBSEP (start+t);if(key in seen)die("duplicate valid hour");seen[key]=1
 print city,d,start+t,start+pub,k,rounded
 next
}
$0!=""{die("unexpected row")}
