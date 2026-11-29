// Standalone independent reproduction of C022 short-range guidance screen.
import {readFileSync,writeFileSync,mkdirSync} from "node:fs";
function reproduce(input){
 const parse=s=>{let [h,...ls]=s.trim().split(/\r?\n/);h=h.split(",");return ls.map(l=>Object.fromEntries(l.split(",").map((v,i)=>[h[i],v])))};
 const mean=a=>a.reduce((s,x)=>s+x,0)/a.length,at=d=>Date.UTC(2026,10,d,6)/1000,round=x=>x>=0?Math.floor(x+.5):Math.ceil(x-.5);
 const obs=new Map(),guide=new Map(),support=new Map(),meta=new Map();
 const names=["persistence","daily","trend3","hrrr_raw","hrrr_bias","hrrr_recent_half","hrrr_recent_full","hrrr_ridge"];
 const oldCandidates={las_vegas:["daily",.5],los_angeles:["daily",.1],miami:["trend3",.1],new_york_city:["trend6",.1],san_francisco:["ridge72",.1]};
 for(const r of parse(input[0])){if(!obs.has(r.city))obs.set(r.city,new Map());obs.get(r.city).set(+r.valid_utc_s,{p:+r.published_utc_s,x:(+r.kelvin_cent/100-273.15)*1.8+32,y:+r.F_rounded})}
 for(const s of input.slice(1,5))for(const r of parse(s)){const k=r.city+"|"+r.target_utc_s; if(guide.has(k))throw Error("duplicate guidance");guide.set(k,{p:+r.archive_published_utc_s,f:+r.forecast_f})}
 if(guide.size!==1320)throw Error("missing guidance");
 const archived=new Map(parse(input[5]).map(r=>[r.city+"|"+r.target_utc_s+"|"+r.model,r]));
 let maxPointDiff=0,maxCrpsDiff=0,n=0;
 function solve(rows){let k=rows[0].x.length,a=Array.from({length:k},()=>Array(k+1).fill(0));for(const r of rows)for(let i=0;i<k;i++){for(let j=0;j<k;j++)a[i][j]+=r.x[i]*r.x[j];a[i][k]+=r.x[i]*(r.y-r.f)/10;}for(let i=1;i<k;i++)a[i][i]+=5;for(let i=0;i<k;i++){let p=i;for(let j=i+1;j<k;j++)if(Math.abs(a[j][i])>Math.abs(a[p][i]))p=j;[a[p],a[i]]=[a[i],a[p]];let v=a[i][i];if(Math.abs(v)<1e-10)throw Error("singular");a[i]=a[i].map(z=>z/v);for(let j=0;j<k;j++)if(j!==i){let v=a[j][i];a[j]=a[j].map((u,l)=>u-v*a[i][l])}}return a.map(r=>r[k])}
 for(const [city,s] of [...obs].sort((a,b)=>a[0].localeCompare(b[0]))){
  const cases=[];
  for(let t=at(17);t<at(28);t+=3600){let g=guide.get(city+"|"+t),o=s.get(t),cut=t-1800;if(!o||g.p>cut)continue;const h=[...s].filter(([v,r])=>v<t&&r.p<=cut).sort((a,b)=>a[0]-b[0]).slice(-3);if(h.length!==3||h[1][0]-h[0][0]!==3600||h[2][0]-h[1][0]!==3600)continue;const daily=s.get(t-86400),prev=guide.get(city+"|"+h[2][0]);if(!daily||daily.p>cut||!prev||prev.p>cut)continue;
   const part=t<at(20)?"train":t<at(23)?"cal":t<at(27)?"exposed":"additional";if(part==="train"&&o.p>at(20)-1800||part==="cal"&&o.p>at(23)-1800)continue;
   const last=h[2][1].x,f=g.f,err=last-prev.f,xs=h.map(([v])=>(v-t)/3600),ys=h.map(([v,r])=>r.x),xm=mean(xs),ym=mean(ys),tr=ym-xs.reduce((v,x,i)=>v+(x-xm)*(ys[i]-ym),0)/xs.reduce((v,x)=>v+(x-xm)**2,0)*xm;
   const phase=2*Math.PI*((t/3600-6)%24)/24;cases.push({t,part,y:o.y,last,daily:daily.x,tr,f,err,pub:Math.max(g.p,prev.p,daily.p,...h.map(([v,r])=>r.p)),x:[1,err/10,(last-f)/10,(tr-f)/10,(daily.x-f)/10,Math.sin(phase),Math.cos(phase)]});
  }
  const train=cases.filter(r=>r.part==="train"),cal=cases.filter(r=>r.part==="cal"),w=solve(train),bias=mean(train.map(r=>r.y-r.f));
  const points=r=>[r.last,r.daily,r.tr,r.f,r.f+bias,r.f+.5*r.err,r.f+r.err,r.f+10*r.x.reduce((s,x,i)=>s+x*w[i],0)];
  const residuals=names.map((name,i)=>{let a=cal.map(r=>r.y-points(r)[i]);if(i===3||i===4){const center=mean(a);a=a.map(x=>x-center)}return a});
  for(const r of cases.filter(r=>r.part==="exposed"||r.part==="additional")){
   meta.set(city+"|"+r.t,r);
   points(r).forEach((p,i)=>{const a=residuals[i].map(e=>round(p+e)).sort((a,b)=>a-b);const k=city+"|"+r.t+"|"+names[i];support.set(k,a);const old=archived.get(k);if(!old||+old.actual_f!==r.y||+old.latest_feature_pub!==r.pub)throw Error("physical identity "+k);
    const point=mean(a),crps=mean(a.map(x=>Math.abs(x-r.y)))-a.reduce((s,x,j)=>s+(2*j-a.length+1)*x,0)/a.length**2;
    maxPointDiff=Math.max(maxPointDiff,Math.abs(point-+old.point_f));maxCrpsDiff=Math.max(maxCrpsDiff,Math.abs(crps-+old.crps_f));n++;
   })
  }
 }
 if(n!==archived.size||maxPointDiff>1e-8||maxCrpsDiff>1e-8)throw Error("physical parity mismatch");
 const ev=new Map(),ledger=[];
 for(const [part,marks,old] of [["exposed",input[6],input[8]],["additional",input[7],input[9]]]){
  const oldMap=new Map(parse(old).filter(r=>r.model===oldCandidates[r.city][0]).map(r=>[r.contract,r]));
  for(const m of parse(marks).filter(r=>r.lead_minutes==="30")){
   const c=m.city,t=+m.target_utc_s,r=meta.get(c+"|"+t),prior=oldMap.get(m.contract),q=+m.yes_mark,y=+m.yes_outcome;
   if(!r||!prior||+prior.market_yes!==q||+prior.outcome!==y||y!==+(r.y>+m.strike_f))throw Error("market match");
   const stamp=Date.parse(m.mark_time)/1000,pub=Math.max(r.pub,+prior.latest_feature_pub);if(pub>stamp||stamp>t-1800)throw Error("alignment");
   const a={market:q,previous_city_candidate:(1-oldCandidates[c][1])*q+oldCandidates[c][1]*+prior.yes_probability};
   for(const name of names){const draws=support.get(c+"|"+t+"|"+name),p=mean(draws.map(x=>+(x>+m.strike_f)));a[name]=p;for(const w of [.1,.25,.5])a[name+"_pool_"+w.toFixed(2)]=(1-w)*q+w*p}
   for(const [name,p] of Object.entries(a))for(const filter of ["all","fresh15","fresh5"]){const age=t-1800-stamp;if(filter==="fresh15"&&age>900||filter==="fresh5"&&age>300)continue;const key=[part,filter,c,t,name].join("|");if(!ev.has(key))ev.set(key,[]);ev.get(key).push({contract:m.contract,p,q,y})}
  }
 }
 const aggregates=new Map(),dateBlocks=new Map();
 for(const [key,rows] of ev){const [part,filter,city,t,name]=key.split("|");const date=new Date((+t-21600)*1000).toISOString().slice(0,10);const brier=mean(rows.map(r=>(r.p-r.y)**2)),ll=mean(rows.map(r=>-Math.log(Math.max(1e-6,r.y?r.p:1-r.p))));
 const opts=rows.flatMap(r=>[{contract:r.contract,side:"YES",p:r.p,q:r.q,y:r.y},{contract:r.contract,side:"NO",p:1-r.p,q:1-r.q,y:1-r.y}]).map(r=>({...r,ev:r.p-r.q-.02})).filter(r=>r.ev+1e-12>=.05).sort((a,b)=>b.ev-a.ev||a.contract.localeCompare(b.contract)||a.side.localeCompare(b.side));const pick=opts[0],x={contracts:rows.length,brier,ll,signals:pick?1:0,net:pick?pick.y-pick.q-.02:0};
 for(const k of [[part,filter,city,name],[part,filter,"all",name]]){const key=k.join("|");if(!aggregates.has(key))aggregates.set(key,[]);aggregates.get(key).push(x)}
 const d=[part,filter,city,date,name].join("|");if(!dateBlocks.has(d))dateBlocks.set(d,[]);dateBlocks.get(d).push(x)
 }
 const sum=(a,k)=>a.reduce((s,r)=>s+r[k],0);
 const metrics=[...aggregates].map(([k,a])=>{const [part,filter,city,model]=k.split("|");return {part,filter,city,model,events:a.length,contracts:sum(a,"contracts"),brier:mean(a.map(x=>x.brier)),log_loss:mean(a.map(x=>x.ll)),signals:sum(a,"signals"),proxy_net:sum(a,"net")}});
 const dates=[...dateBlocks].map(([k,a])=>{const [part,filter,city,date,model]=k.split("|");return {part,filter,city,date,model,events:a.length,contracts:sum(a,"contracts"),brier:mean(a.map(x=>x.brier)),log_loss:mean(a.map(x=>x.ll)),signals:sum(a,"signals"),proxy_net:sum(a,"net")}});
 return {parity:{n,maxPointDiff,maxCrpsDiff},metrics,dates};
}
const paths=["results/C022/cohort/observations.csv","results/C022/hourly-hrrr/train/forecasts.csv","results/C022/hourly-hrrr/calibration/forecasts.csv","results/C022/hourly-hrrr/assessment-a/forecasts.csv","results/C022/hourly-hrrr/assessment-b/forecasts.csv","results/C022/hourly-hrrr-score/physical-predictions.csv","results/C022/hourly-market-screen-v2/matched-marks.csv","results/C022/nov27-check/matching/non13-marks.csv","results/C022/temperature-zoo/market-probabilities.csv","results/C022/nov27-check/scored/market-probabilities.csv"];
const result=reproduce(paths.map(p=>readFileSync(p,"utf8")));
const csv=a=>{const keys=Object.keys(a[0]);return keys.join(",")+"\n"+a.map(r=>keys.map(k=>typeof r[k]==="number"&&!Number.isInteger(r[k])?r[k].toFixed(10):r[k]).join(",")).join("\n")+"\n"};
const out=process.argv[2]||"results/C022/hourly-hrrr-compact";mkdirSync(out,{recursive:true});writeFileSync(out+"/market.csv",csv(result.metrics));writeFileSync(out+"/date-blocks.csv",csv(result.dates));console.log(JSON.stringify(result.parity));
