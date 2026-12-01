// C022 daily extrema causal trajectory baseline; no external packages.
import {readFileSync,writeFileSync,mkdirSync} from "node:fs";
function evaluate(inputs){
 const parse=s=>{let [h,...ls]=s.trim().split(/\r?\n/);h=h.split(",");return ls.map(l=>Object.fromEntries(l.split(",").map((v,i)=>[h[i],v])))};
 const mean=a=>a.reduce((s,x)=>s+x,0)/a.length,round=x=>x>=0?Math.floor(x+.5):Math.ceil(x-.5);
 const obs=new Map(),labels=new Map(),cases=new Map(),res=new Map(),pred=new Map(),physical=[],market=[],hours=[0,6,12,18,21],models=["daily","daily_half","daily_full"],cities=[...new Set(parse(inputs[0]).map(r=>r.city))].sort();
 const start=(c,d)=>Date.UTC(2026,10,d,c==="miami"||c==="new_york_city"?5:8)/1000;
 for(const r of parse(inputs[0])){const k=r.city+"|"+r.valid_utc_s;if(obs.has(k))throw Error("duplicate");obs.set(k,{pub:+r.published_utc_s,temp:(+r.kelvin_cent/100-273.15)*1.8+32,label:+r.F_rounded})}
 for(const r of parse(inputs[1]))labels.set([r.city,+r.local_date.slice(-2),r.kind].join("|"),r);
 const get=(c,t)=>obs.get(c+"|"+t);
 function make(c,d,h){
  const base=start(c,d),cut=base+h*3600-1800;let pub=0;
  const known=t=>{const r=get(c,t);if(!r||t>cut||r.pub>cut)return null;pub=Math.max(pub,r.pub);return r.temp};
  const diffs=[];
  for(let t=Math.floor(cut/3600)*3600;t>=cut-8*3600&&diffs.length<3;t-=3600){const x=known(t),y=known(t-86400);if(x!==null&&y!==null)diffs.push(x-y)}
  if(diffs.length!==3)throw Error("missing shift history "+[c,d,h]);
  const shift=mean(diffs),actual=[],observed=[],point=[];
  for(let i=0;i<24;i++){const t=base+i*3600,r=get(c,t);if(!r)throw Error("missing actual");actual.push(r.temp);
   const k=known(t);observed.push(k);
   const p=known(t-86400)??known(t-172800);if(p===null)throw Error("missing prior trajectory");point.push(p);
  }
  if(pub>cut)throw Error("future feature");
  const high=labels.get([c,d,"UH"].join("|")),low=labels.get([c,d,"UL"].join("|"));
  if(!high||!low||high.parity!=="1"||low.parity!=="1"||round(Math.max(...actual))!==+high.resolution_f||round(Math.min(...actual))!==+low.resolution_f)throw Error("label parity");
  return {c,d,h,cut,pub,actual,observed,point,shift};
 }
 const point=(r,m,i)=>r.point[i]+(m==="daily"?0:m==="daily_half"?.5:1)*r.shift;
 for(const c of cities)for(let d=18;d<=+(process.env.C022_EXTEND_DAILY||28);d++)for(const h of hours){const r=make(c,d,h);cases.set([c,d,h].join("|"),r);if(d<=21){for(const m of models){const a=r.actual.map((x,i)=>r.observed[i]===null?x-point(r,m,i):0);const k=[c,h,m].join("|");if(!res.has(k))res.set(k,[]);res.get(k).push(a)}for(let i=0;i<24;i++)if(get(c,start(c,d)+i*3600).pub>start("new_york_city",23)-1800)throw Error("late cal label")}}
 for(const r of cases.values()){if(r.d<23)continue;
  for(const m of models)for(const pool of ["city","pooled"]){
   const bank=pool==="city"?res.get([r.c,r.h,m].join("|")):cities.flatMap(c=>res.get([c,r.h,m].join("|")));
   const draws=bank.map(e=>{const v=r.actual.map((_,i)=>r.observed[i]??(point(r,m,i)+e[i]));return {UH:round(Math.max(...v)),UL:round(Math.min(...v))}});
   for(const kind of ["UH","UL"]){const y=+labels.get([r.c,r.d,kind].join("|")).resolution_f,a=draws.map(x=>x[kind]).sort((a,b)=>a-b),p=mean(a),crps=mean(a.map(x=>Math.abs(x-y)))-a.reduce((s,x,i)=>s+(2*i-a.length+1)*x,0)/a.length**2;
    const name=m+"_"+pool;pred.set([r.c,r.d,r.h,kind,name].join("|"),a);physical.push({city:r.c,day:r.d,hour:r.h,kind,model:name,cutoff:r.cut,feature_pub:r.pub,observed:r.observed.filter(x=>x!==null).length,draws:a.length,actual:y,point:p,mae:Math.abs(p-y),crps});
   }
  }
 }
 for(const r of parse(inputs[2])){
  const d=+r.contract_date.slice(-2),h=+r.cutoff_local_hour,c=r.city,kind=r.kind,k=+r.contract.split("_").at(-1),y=+r.yes_payout,q=+r.yes_mark,case_=cases.get([c,d,h].join("|")),stamp=Date.parse(r.mark_time)/1000;
  if(case_.cut!==+r.cutoff_utc_s-1800||case_.pub>stamp||stamp<case_.cut||stamp>case_.cut+1800)throw Error("mark timing");
  if(y!==+(kind==="UH"?+r.derived_f>k:+r.derived_f<k))throw Error("strict payout");
  const probs={market:q};
  for(const m of models)for(const pool of ["city","pooled"]){const n=m+"_"+pool,a=pred.get([c,d,h,kind,n].join("|"));const p=mean(a.map(x=>+(kind==="UH"?x>k:x<k)));probs[n]=p;for(const w of [.1,.25,.5])probs[n+"_pool_"+w.toFixed(2)]=(1-w)*q+w*p}
  for(const [model,p] of Object.entries(probs))market.push({city:c,day:d,hour:h,kind,contract:r.contract,model,probability:p,market:q,outcome:y,brier:(p-y)**2,log_loss:-Math.log(Math.max(1e-6,y?p:1-p)),feature_pub:case_.pub,mark_time:r.mark_time});
 }
 const ev=new Map(),ag=new Map(),pg=new Map();
 function put(map,k,v){if(!map.has(k))map.set(k,[]);map.get(k).push(v)}
 for(const r of market)put(ev,[r.city,r.day,r.hour,r.kind,r.model].join("|"),r);
 for(const [key,a] of ev){const [c,d,h,k,m]=key.split("|");const v={contracts:a.length,brier:mean(a.map(x=>x.brier)),ll:mean(a.map(x=>x.log_loss))};for(const [scope,name] of [["all","all"],["kind",k],["kind_hour",k+":"+h],["city_kind",c+":"+k],["city_kind_hour",c+":"+k+":"+h]])put(ag,[scope,name,m].join("|"),v)}
 for(const r of physical)put(pg,[r.city,r.kind,r.hour,r.model].join("|"),r);
 return {physical,market,physicalMetrics:[...pg].map(([key,a])=>{const [city,kind,hour,model]=key.split("|");return {city,kind,hour,model,n:a.length,mae:mean(a.map(x=>x.mae)),crps:mean(a.map(x=>x.crps))}}),marketMetrics:[...ag].map(([key,a])=>{const [scope,name,model]=key.split("|");return {scope,name,model,events:a.length,contracts:a.reduce((s,x)=>s+x.contracts,0),brier:mean(a.map(x=>x.brier)),log_loss:mean(a.map(x=>x.ll))}})};
}
const result=evaluate(["results/C022/nov28-check/observations.csv","results/C022/daily-extrema-verified/daily-labels.csv","results/C022/daily-extrema-verified/verified-marks.csv"].map(p=>readFileSync(p,"utf8")));
const csv=a=>{const k=Object.keys(a[0]);return k.join(",")+"\n"+a.map(r=>k.map(x=>r[x]).join(",")).join("\n")+"\n"};
const out=process.argv[2]||"results/C022/daily-extrema-baseline";mkdirSync(out,{recursive:true});for(const [name,rows] of Object.entries(result))writeFileSync(out+"/"+name+".csv",csv(rows));
