"""Create preassessment quarterly cases from immutable C027 same-vintage levels."""
import csv,sys,pathlib,hashlib,math,json
from decimal import Decimal
from collections import defaultdict
base=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
m=pathlib.Path("results/C036/m01")
def verify(root,manifest):
 for line in manifest.read_text().splitlines():
  h,n=line.split();assert hashlib.sha256((root/n).read_bytes()).hexdigest()==h
verify(base,pathlib.Path("results/C027/s01/reconciliation.sha256"));verify(m,m/"EVIDENCE.sha256")
def read(p):
 with p.open(newline="") as f:return list(csv.DictReader(f))
def mi(s):
 y,k=map(int,s[:7].split("-"));return y*12+k-1
def fmt(i):return f"{i//12:04d}-{i%12+1:02d}"
def qi(s):return int(s[:4])*4+int(s[-1])-1
def qfmt(q):return f"{q//4:04d}Q{q%4+1}"
def write(p,h,rows):
 with p.open("w",newline="") as f:
  w=csv.writer(f);w.writerow(h);w.writerows(rows)
needed={3*q+3:set(range(3*q-3,3*q+3)) for q in range(1998*4,2020*4+4) if fmt(3*q+4)+"-01"<="2021-01-01"}
levels=defaultdict(dict)
with (base/"vintage-panel.csv").open(newline="") as f:
 for r in csv.DictReader(f):
  v=mi(r["vintage_month"]);t=mi(r["reference_month"])
  if v not in needed or t not in needed[v]:continue
  assert r["conservative_available_et_date"]==fmt(v+1)+"-01" and v<mi("2021-01")
  s=r["series"];assert t not in levels[s,v];x=Decimal(r["index_level"]);assert x.is_finite() and x>0
  levels[s,v][t]=x
actual={};maxdiff=0.;ev=[]
for s in ("PCPI","PCPIX"):
 for v,months in needed.items():
  a=levels.get((s,v),{})
  if set(a)!=months:continue
  q=(v-3)//3;ordered=[a[k] for k in sorted(months)]
  y=Decimal(100)*((sum(ordered[3:])/sum(ordered[:3]))**4-1)
  alt=100*((sum(map(float,ordered[3:]))/sum(map(float,ordered[:3])))**4-1)
  err=abs(float(y)-alt);assert err<=1e-10;maxdiff=max(maxdiff,err)
  actual[s,q]=(float(y),fmt(v+1)+"-01");ev.append([s,qfmt(q),fmt(v),fmt(v+1)+"-01",*[str(x) for x in ordered],str(y)])
write(out/"quarterly-realizations.csv",["series","target_quarter","vintage","available","prior_m1","prior_m2","prior_m3","current_m1","current_m2","current_m3","annualized_pp"],ev)
spf={(r["series"],r["survey_quarter"],int(r["quarter_horizon"])):r for r in read(m/"aligned-survey-forecasts.csv")}
cases=[]
for r in read(m/"quarterly-key-cohort.csv"):
 tag=r["series"];s="PCPI" if tag=="CPI" else "PCPIX";q=qi(r["survey_quarter"]);h=int(r["quarter_horizon"]);t=qi(r["target_quarter"])
 f=spf[tag,r["survey_quarter"],h];assert t==q+h and f["release_date"]==r["release_date"]
 if r["target_key_status"]!="target_key_available" or r["spf_present"]!="1":continue
 y,av=actual[s,t];assert av==r["target_available_et_date"] and av>r["release_date"]
 past=[k for ss,k in actual if ss==s and k<t and actual[s,k][1]<r["release_date"]]
 assert past;last=max(past);p,pav=actual[s,last]
 cases.append([tag,r["survey_quarter"],h,r["target_quarter"],r["release_date"],av,r["partition"],r["fold"],f["forecast_annualized_pp"],qfmt(last),pav,format(p,".17g"),format(y,".17g")])
assert sum(r[6]=="development" for r in cases)==280
write(out/"cases.csv",["series","survey_quarter","horizon","target_quarter","release_date","target_available","partition","fold","spf","last_quarter","last_available","persistence","actual"],cases)
(out/"target-audit.json").write_text(json.dumps(dict(realizations=len(ev),cases=len(cases),dev_cases=280,max_decimal_float_difference_pp=maxdiff,assessment_outcomes_parsed=False),indent=2)+"\n")
print("PASS quarter reconstruction",len(ev),len(cases),maxdiff)
