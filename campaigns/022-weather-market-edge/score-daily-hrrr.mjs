// C022 fixed-cycle daily extremes. Frozen calibration and point-in-time comparison.
import {readFileSync,writeFileSync,mkdirSync} from "node:fs";
const read=p=>{let [h,...ls]=readFileSync(p,"utf8").trim().split(/\r?\n/);h=h.split(",");return ls.map(l=>Object.fromEntries(l.split(",").map((v,i)=>[h[i],v])))};
const root="results/C022",out=process.argv[2]||root+"/daily-hrrr-score";
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length,round=x=>x>=0?Math.floor(x+.5):Math.ceil(x-.5);
const key=(...a)=>a.join("|"),assert=(v,msg)=>{if(!v)throw Error(msg)};
const put=(m,k,v)=>{if(!m.has(k))m.set(k,[]);m.get(k).push(v)};
const csv=a=>{assert(a.length,"empty output");const k=Object.keys(a[0]);return k.join(",")+"\n"+a.map(r=>k.map(x=>r[x]).join(",")).join("\n")+"\n"};
const cities=["las_vegas","los_angeles","miami","new_york_city","san_francisco"],hours=[0,6,12],days=[18,19,20,21,23,24,25,26,27,28,...(process.env.C022_EXTEND_DAILY==='30'?[29,30]:[])],models=["hrrr","hrrr_half","hrrr_full"];
const start=(c,d)=>Date.UTC(2026,10,d,c==="miami"||c==="new_york_city"?5:8)/1000;
const obs=new Map(),guide=new Map(),labels=new Map(),cases=new Map(),banks=new Map(),pred=new Map(),coverage=[],physical=[],market=[];
for(const r of read(root+"/nov28-check/observations.csv")){
 const k=key(r.city,r.valid_utc_s);assert(!obs.has(k),"duplicate obs");
 obs.set(k,{pub:+r.published_utc_s,temp:(+r.kelvin_cent/100-273.15)*1.8+32});
}
for(const r of read(root+"/daily-extrema-verified/daily-labels.csv"))labels.set(key(r.city,+r.local_date.slice(-2),r.kind),r);
for(const shard of ["cal-a","cal-b","test-a","test-b","test-c",...(process.env.C022_EXTEND_DAILY==='30'?["extension"]:[])])for(const r of read(root+"/daily-hrrr/"+shard+"/forecasts.csv")){
 const c=r.city,d=+r.local_day,h=+r.cutoff_local_hour,t=+r.target_utc_s,p=+r.archive_published_utc_s,cut=start(c,d)+h*3600-1800,k=key(c,d,h,t);
 assert(!guide.has(k)&&p>=+r.cycle_utc_s&&+r.cycle_utc_s===Date.UTC(2026,10,d,h)/1000&&t===+r.cycle_utc_s+3600*+r.lead&&cut===+r.feature_cutoff_utc_s&&+r.available_at_cutoff===+(p<=cut),"guidance identity");
 guide.set(k,{p,f:+r.forecast_f});
}
assert(guide.size===(process.env.C022_EXTEND_DAILY==='30'?4500:3750),"missing guide rows");
function make(c,d,h){
 const base=start(c,d),cut=base+h*3600-1800;let pub=0;
 const known=t=>{const r=obs.get(key(c,t));if(!r||t>cut||r.pub>cut)return null;pub=Math.max(pub,r.pub);return r.temp};
 const forecast=t=>{const r=guide.get(key(c,d,h,t));if(!r||r.p>cut)return null;pub=Math.max(pub,r.p);return r.f};
 const diffs=[];
 // Recent errors from the SAME forecast cycle, using only published observations.
 for(let t=Math.floor(cut/3600)*3600;t>=cut-8*3600&&diffs.length<3;t-=3600){const y=known(t),f=forecast(t);if(y!==null&&f!==null)diffs.push(y-f)}
 if(diffs.length!==3)return {reason:"missing_three_recent_errors"};
 const actual=[],observed=[],point=[];
 for(let i=0;i<24;i++){
  const t=base+i*3600,o=obs.get(key(c,t));if(!o)return {reason:"missing_label"};
  const y=known(t),f=forecast(t);
  if(y===null&&f===null)return {reason:"missing_future_guidance"};
  if(d<=21&&o.pub>start("new_york_city",23)-1800)throw Error("late calibration label");
  actual.push(o.temp);observed.push(y);point.push(f);
 }
 const hi=labels.get(key(c,d,"UH")),lo=labels.get(key(c,d,"UL"));
 assert(hi?.parity==="1"&&lo?.parity==="1"&&round(Math.max(...actual))===+hi.resolution_f&&round(Math.min(...actual))===+lo.resolution_f,"label parity");
 assert(pub<=cut,"future feature");
 return {c,d,h,cut,pub,actual,observed,point,shift:mean(diffs)};
}
const point=(r,m,i)=>r.point[i]===null?null:r.point[i]+(m==="hrrr"?0:m==="hrrr_half"?.5:1)*r.shift;
for(const c of cities)for(const d of days)for(const h of hours){
 const r=make(c,d,h);coverage.push({city:c,day:d,hour:h,reason:r.reason||"eligible"});
 if(r.reason)continue;cases.set(key(c,d,h),r);
 if(d<=21)for(const m of models)put(banks,key(c,h,m),r.actual.map((y,i)=>point(r,m,i)===null?null:y-point(r,m,i)));
}
const minCal=4;
for(const r of cases.values()){
 if(r.d<=21)continue;
 // All models and banks share a common cohort. Require complete residual support
 // at all currently unobserved hours, not zero-padding missing forecasts.
 const selected=new Map();let ok=true;
 for(const m of models)for(const pool of ["city","pooled"]){
  const bank=(pool==="city"?(banks.get(key(r.c,r.h,m))||[]):cities.flatMap(c=>banks.get(key(c,r.h,m))||[])).filter(e=>e.every((v,i)=>r.observed[i]!==null||v!==null));
  if(bank.length<(pool==="city"?minCal:5*minCal)){ok=false;break}
  selected.set(m+"_"+pool,bank);
 }
 if(!ok){coverage.find(x=>x.city===r.c&&x.day===r.d&&x.hour===r.h).reason="incomplete_joint_calibration";continue}
 for(const [name,bank] of selected){
  const m=name.replace(/_(city|pooled)$/,"");
  const draws=bank.map(e=>{const v=r.actual.map((_,i)=>r.observed[i]??(point(r,m,i)+e[i]));return {UH:round(Math.max(...v)),UL:round(Math.min(...v))}});
  for(const kind of ["UH","UL"]){
   const y=+labels.get(key(r.c,r.d,kind)).resolution_f,a=draws.map(x=>x[kind]).sort((a,b)=>a-b),p=mean(a),crps=mean(a.map(x=>Math.abs(x-y)))-a.reduce((s,x,i)=>s+(2*i-a.length+1)*x,0)/a.length**2;
   pred.set(key(r.c,r.d,r.h,kind,name),a);
   physical.push({city:r.c,day:r.d,hour:r.h,kind,model:name,cutoff:r.cut,feature_pub:r.pub,observed:r.observed.filter(x=>x!==null).length,draws:a.length,actual:y,point:p,mae:Math.abs(p-y),crps});
  }
 }
}
const basePhysical=read(root+"/daily-extrema-baseline/physical.csv"),baseMarket=read(root+"/daily-extrema-baseline/market.csv"),baseIndex=new Map();
for(const r of baseMarket)put(baseIndex,key(r.contract,r.hour),r);
const matchedPhysical=[];
for(const r of basePhysical)if(pred.has(key(r.city,r.day,r.hour,r.kind,"hrrr_city")))matchedPhysical.push({...r,day:+r.day,hour:+r.hour,actual:+r.actual,point:+r.point,mae:+r.mae,crps:+r.crps});
matchedPhysical.push(...physical);
const match=[];
for(const r of read(root+"/daily-extrema-verified/verified-marks.csv")){
 const c=r.city,d=+r.contract_date.slice(-2),h=+r.cutoff_local_hour,kind=r.kind,k=+r.contract.split("_").at(-1),y=+r.yes_payout,q=+r.yes_mark;
 if(!hours.includes(h))continue;
 if(!pred.has(key(c,d,h,kind,"hrrr_city"))){match.push({contract:r.contract,hour:h,reason:"missing_common_trajectory"});continue}
 const ca=cases.get(key(c,d,h)),stamp=Date.parse(r.mark_time)/1000;
 assert(ca.cut===+r.cutoff_utc_s-1800&&ca.pub<=stamp&&stamp>=ca.cut&&stamp<=ca.cut+1800,"mark timing");
 assert(y===+(kind==="UH"?+r.derived_f>k:+r.derived_f<k),"strict payout");
 const old=baseIndex.get(key(r.contract,h));assert(old?.length===25,"baseline parity");
 for(const b of old){
  assert(+b.outcome===y&&+b.market===q&&+b.feature_pub<=stamp,"baseline mark mismatch");
  market.push({...b,day:+b.day,hour:+b.hour,probability:+b.probability,market:q,outcome:y,brier:+b.brier,log_loss:+b.log_loss});
 }
 const probs={};
 for(const m of models)for(const pool of ["city","pooled"]){
  const n=m+"_"+pool,a=pred.get(key(c,d,h,kind,n)),p=mean(a.map(x=>+(kind==="UH"?x>k:x<k)));
  probs[n]=p;for(const w of [.1,.25,.5])probs[n+"_pool_"+w.toFixed(2)]=(1-w)*q+w*p;
 }
 for(const [model,p] of Object.entries(probs))market.push({city:c,day:d,hour:h,kind,contract:r.contract,model,probability:p,market:q,outcome:y,brier:(p-y)**2,log_loss:-Math.log(Math.max(1e-6,y?p:1-p)),feature_pub:ca.pub,mark_time:r.mark_time});
 match.push({contract:r.contract,hour:h,reason:"matched"});
}
assert(physical.length>0&&market.length>0,"no common eligible evidence");
const ev=new Map(),ag=new Map(),pg=new Map();
for(const r of market)put(ev,key(r.city,r.day,r.hour,r.kind,r.model),r);
for(const [k,a] of ev){
 const [c,d,h,kind,m]=k.split("|"),v={contracts:a.length,brier:mean(a.map(x=>x.brier)),ll:mean(a.map(x=>x.log_loss))};
 for(const [scope,name] of [["all","all"],["kind",kind],["kind_hour",kind+":"+h],["city_kind",c+":"+kind],["city_kind_hour",c+":"+kind+":"+h]])put(ag,key(scope,name,m),v);
}
for(const r of matchedPhysical)for(const city of [r.city,"all"])put(pg,key(city,r.kind,r.hour,r.model),r);
const physicalMetrics=[...pg].map(([k,a])=>{const [city,kind,hour,model]=k.split("|");return {city,kind,hour,model,n:a.length,mae:mean(a.map(x=>x.mae)),crps:mean(a.map(x=>x.crps))}});
const marketMetrics=[...ag].map(([k,a])=>{const [scope,name,model]=k.split("|");return {scope,name,model,events:a.length,contracts:a.reduce((s,x)=>s+x.contracts,0),brier:mean(a.map(x=>x.brier)),log_loss:mean(a.map(x=>x.ll))}});
mkdirSync(out,{recursive:true});for(const [name,rows] of Object.entries({coverage,match,physical:matchedPhysical,physicalMetrics,market,marketMetrics}))writeFileSync(out+"/"+name+".csv",csv(rows));
console.log("common physical rows",matchedPhysical.length,"market scores",market.length,"matched marks",match.filter(r=>r.reason==="matched").length,"recipes",new Set(market.map(r=>r.model)).size,"executable positions=0");
