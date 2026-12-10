"""C036 M01: source calendar/horizon alignment and outcome-free quarterly feasibility."""
import csv,hashlib,pathlib,sys,json,datetime as dt
from collections import defaultdict,Counter
src=pathlib.Path("results/C036/m00-a");base=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
def verify(root,manifest):
 for line in manifest.read_text().splitlines():
  h,n=line.split();assert hashlib.sha256((root/n).read_bytes()).hexdigest()==h,(root,n)
verify(src,src/"EVIDENCE.sha256");verify(base,pathlib.Path("results/C027/s01/reconciliation.sha256"))
def read(p):
 with p.open(newline="") as f:return list(csv.DictReader(f))
def write(p,h,rows):
 with p.open("w",newline="") as f:
  w=csv.writer(f);w.writerow(h);w.writerows(rows)
def mi(s):
 y,m=map(int,s[:7].split("-"));return y*12+m-1
def fmt(m):return f"{m//12:04d}-{m%12+1:02d}"
def qfmt(q):return f"{q//4:04d}Q{q%4+1}"
cal={}
for r in read(src/"release-calendar.csv"):
 q=int(r["year"])*4+int(r["quarter"])-1
 assert q not in cal and r["deadline"]<=r["release_date"] and mi(r["release_date"])//3==q
 cal[q]=(r["deadline"],r["release_date"])
assert len(cal)==84 and list(cal)==sorted(cal)
forecast={};aligned=[]
for tag in ("CPI","CORECPI"):
 for r in read(src/(tag+"-candidate-forecasts.csv")):
  q=int(r["survey_year"])*4+int(r["survey_quarter"])-1;h=int(r["original_header"].removeprefix(tag))-2
  assert 0<=h<=4 and (tag,q,h) not in forecast and (r["deadline"],r["release_date"])==cal[q]
  value=r["forecast_annualized_pp"];assert bool(value)==(tag=="CPI" or q>=2007*4)
  forecast[tag,q,h]=value
  aligned.append([tag,qfmt(q),h,qfmt(q+h),*cal[q],value])
assert len(forecast)==840 and sum(bool(x) for x in forecast.values())==700
write(out/"aligned-survey-forecasts.csv",["series","survey_quarter","quarter_horizon","target_quarter","deadline","release_date","forecast_annualized_pp"],aligned)
# Read only availability keys, not numerical target magnitudes.
keys=defaultdict(set);count=0
with (base/"vintage-panel.csv").open(newline="") as f:
 for r in csv.DictReader(f):
  v=mi(r["vintage_month"]);m=mi(r["reference_month"]);assert m<v and r["conservative_available_et_date"]==fmt(v+1)+"-01"
  if v>=mi("2021-01"):continue
  s=r["series"];assert s in ("PCPI","PCPIX") and m not in keys[s,v]
  keys[s,v].add(m);count+=1
rows=[];support=[]
for tag,s in [("CPI","PCPI"),("CORECPI","PCPIX")]:
 for q in sorted(cal):
  for h in range(5):
   t=q+h;end=3*t+2;v=end+1;avail=fmt(v+1)+"-01"
   if avail>"2021-01-01":status="outside_preassessment_maturity"
   elif not set(range(end-5,end+1))<=keys.get((s,v),set()):status="missing_six_month_vintage"
   else:status="target_key_available"
   issue=cal[q][1];part="train" if issue<"2012-01-01" else "development" if issue<"2019-01-01" else "gap"
   fold="D1" if "2012-01-01"<=issue<"2015-01-01" else "D2" if "2015-01-01"<=issue<"2017-01-01" else "D3" if "2017-01-01"<=issue<"2019-01-01" else ""
   rows.append([tag,qfmt(q),h,qfmt(t),issue,fmt(v),avail,part,fold,status,int(bool(forecast[tag,q,h]))])
 for h in range(5):
  for f,cut in [("D1","2012-01-01"),("D2","2015-01-01"),("D3","2017-01-01")]:
   x=[r for r in rows if r[0]==tag and r[2]==h]
   tr=[r for r in x if r[4]<cut and r[6]<cut and r[7]!="gap" and r[9]=="target_key_available"]
   dev=[r for r in x if r[8]==f and r[9]=="target_key_available"]
   n=sum(r[10] for r in tr);d=sum(r[10] for r in dev)
   support.append([tag,h,f,len(tr),n,len(dev),d,int(n>=24 and d>=12)])
write(out/"quarterly-key-cohort.csv",["series","survey_quarter","quarter_horizon","target_quarter","release_date","target_vintage","target_available_et_date","partition","fold","target_key_status","spf_present"],rows)
write(out/"quarterly-support.csv",["series","quarter_horizon","fold","mature_train_targets","matched_train","dev_targets","matched_dev","fit_eligible"],support)
# Monthly exogenous features, retaining the original survey-relative horizons.
monthly=[]
for o in range(mi("2000-01"),mi("2026-10")+1):
 date=fmt(o)+"-01";available=[q for q,(_,d) in cal.items() if d<date]
 q=max(available,default=None);release=cal[q][1] if q is not None else "";age=o-mi(release) if release else None
 status="no_survey" if q is None else "stale_survey" if age>4 else "usable"
 vals=[forecast[tag,q,h] for tag in ("CPI","CORECPI") for h in range(5)] if status=="usable" else [""]*10
 monthly.append([fmt(o),qfmt(q) if q is not None else "",release,age,status,*vals])
assert len(monthly)==322
# Independent selection by sorted release date and exact source-key lookup.
for r in monthly:
 o=mi(r[0]);eligible=sorted((d,q) for q,(_,d) in cal.items() if d<r[0]+"-01")
 if not eligible:assert r[4]=="no_survey" and not any(r[5:]);continue
 d,q=eligible[-1];assert r[1:4]==[qfmt(q),d,o-mi(d)]
 if o-mi(d)>4:assert r[4]=="stale_survey" and not any(r[5:]);continue
 assert r[4]=="usable"
 for i,tag in enumerate(("CPI","CORECPI")):
  assert r[5+i*5:10+i*5]==[forecast[tag,q,h] for h in range(5)]
write(out/"monthly-professional-features.csv",["origin_et_month","survey_quarter","release_date","age_months","status"]+[tag+"_q"+str(h) for tag in ("CPI","CORECPI") for h in range(5)],monthly)
summary=dict(survey_quarters=len(cal),forecast_slots=len(forecast),finite_forecasts=700,vintage_keys_read=count,quarterly_cohort_keys=len(rows),quarterly_support_groups=len(support),eligible_quarterly_fit_groups=sum(r[-1] for r in support),monthly_origins=len(monthly),monthly_finite_features=sum(bool(v) for r in monthly for v in r[5:]),monthly_status=dict(Counter(r[4] for r in monthly)),outcomes_parsed=False,model_fits=0)
(out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print("PASS",json.dumps(summary,sort_keys=True))
