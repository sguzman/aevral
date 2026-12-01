// C022 frozen daily market mark-proxy audit; never interprets marks as fills.
import {readFileSync,writeFileSync,mkdirSync} from "node:fs";
const [input,out,cohort='exposed']=process.argv.slice(2);
if(!['exposed','nov28','nov29','nov30'].includes(cohort))throw Error('unknown cohort');
const fail=(x,m)=>{if(!x)throw Error(m)};
const [header,...lines]=readFileSync(input,"utf8").trim().split(/\r?\n/);
const cols=header.split(",");
const rows=lines.map(line=>{const a=line.split(",");fail(a.length===cols.length,"CSV schema");return Object.fromEntries(cols.map((k,i)=>[k,a[i]]))});
const policies=[
 ["all_hrrr_full25","hrrr_full_city_pool_0.25",null,null],
 ["high_hrrr_full25","hrrr_full_city_pool_0.25","UH",null],
 ["low_hrrr_half50","hrrr_half_city_pool_0.50","UL",null],
 ["low06_hrrr_half50","hrrr_half_city_pool_0.50","UL",6],
 ["low_daily_half25","daily_half_pooled_pool_0.25","UL",null],
 ["low00_daily_full50","daily_full_pooled_pool_0.50","UL",0],
];
const mean=a=>a.length?a.reduce((s,x)=>s+x,0)/a.length:null;
const group=(a,f)=>{const m=new Map();for(const r of a){const k=f(r);if(!m.has(k))m.set(k,[]);m.get(k).push(r)}return m};
const evt=r=>[r.city,r.day,r.kind,r.hour].join("|");
const dayKind=r=>[r.city,r.day,r.kind].join("|");
const key=r=>[r.contract,r.hour].join("|");
const ll=(p,y)=>-Math.log(Math.max(1e-6,y?p:1-p));
const market=new Map();
for(const r of rows.filter(r=>r.model==="market")){fail(!market.has(key(r)),"duplicate market row");market.set(key(r),r)}
if(cohort==="exposed")fail(market.size===180 && rows.length===8820,"unexpected archived cohort");
else fail(market.size>0 && rows.length===49*market.size && rows.every(r=>r.day===(cohort==="nov30"?"30":cohort==="nov29"?"29":"28")),"unexpected Nov28 cohort");
const roster=group(rows,key);for(const g of roster.values())fail(g.length===49&&new Set(g.map(r=>r.model)).size===49,"incomplete recipe roster");
const summary=[],ledger=[],scores=[],daily=[];
function metrics(a){
 const events=[...group(a,evt).values()].map(g=>({day:g[0].day,db:mean(g.map(r=>r.b-r.mb)),b:mean(g.map(r=>r.b)),mb:mean(g.map(r=>r.mb)),l:mean(g.map(r=>r.l)),ml:mean(g.map(r=>r.ml))}));
 const dates=[...group(events,r=>r.day).values()].map(g=>mean(g.map(r=>r.db)));
 // Descriptive exact sign-flip sensitivity on equal-weight date blocks; not independent confirmatory inference.
 const observed=mean(dates);let tail=0;
 for(let i=0;i<2**dates.length;i++){const x=mean(dates.map((v,j)=>i&(1<<j)?v:-v));if(Math.abs(x)>=Math.abs(observed)-1e-12)tail++}
 const b=mean(events.map(r=>r.b)),mb=mean(events.map(r=>r.mb));
 return {events:events.length,contracts:a.length,dates:dates.length,brier:b,market_brier:mb,brier_improvement:mb>0?1-b/mb:null,log_loss:mean(events.map(r=>r.l)),market_log_loss:mean(events.map(r=>r.ml)),date_wins:dates.filter(x=>x<0).length,date_signflip_p:dates.length?tail/2**dates.length:null};
}
function stats(chosen,dates){
 const d=dates.map(day=>({day,net:chosen.filter(r=>r.day===day).reduce((s,r)=>s+r.net,0)}));
 let cum=0,peak=0,dd=0;for(const r of d){cum+=r.net;peak=Math.max(peak,cum);dd=Math.max(dd,peak-cum)}
 const cost=chosen.reduce((s,r)=>s+r.cost,0),net=cum;
 return {signals:chosen.length,net,cost,roi:cost>0?net/cost:null,settlement_date_drawdown:dd,positive_dates:d.filter(r=>r.net>1e-12).length,negative_dates:d.filter(r=>r.net< -1e-12).length,signal_dates:new Set(chosen.map(r=>r.day)).size};
}
for(const [policy,model,kind,hour] of policies){
 const a=rows.filter(r=>r.model===model&&(!kind||r.kind===kind)&&(hour===null||+r.hour===hour)).map(r=>{
  const m=market.get(key(r)),p=+r.probability,q=+r.market,y=+r.outcome;
  fail(m&&+m.market===q&&+m.outcome===y&&m.city===r.city&&m.day===r.day&&m.kind===r.kind,"market join");
  fail(p>=0&&p<=1&&q>=0&&q<=1&&[0,1].includes(y),"probability");
  const stamp=Date.parse(r.mark_time)/1000,cut=Date.UTC(2026,10,+r.day,+r.hour+ (["miami","new_york_city"].includes(r.city)?5:8))/1000,age=cut-stamp;
  fail(Number.isFinite(stamp)&&age>=0&&age<=1800&&+r.feature_pub<=stamp&&+r.feature_pub<=cut-1800,"timing");
  fail(Math.abs((p-y)**2-+r.brier)<1e-10&&Math.abs(ll(p,y)-+r.log_loss)<1e-10,"score parity");
  return {...r,day:+r.day,hour:+r.hour,p,q,y,age,b:(p-y)**2,mb:(q-y)**2,l:ll(p,y),ml:ll(q,y)};
 });
 fail(new Set(a.map(key)).size===a.length,"policy coverage");
 if(!a.length){fail(cohort!=="exposed","missing exposed policy");continue}
 for(const fresh of [30,15,5]){
  const x=a.filter(r=>r.age<=fresh*60);
  if(!x.length)continue;
  for(const [scope,groups] of [["all",new Map([["all",x]])],["city_kind_hour",group(x,r=>[r.city,r.kind,r.hour].join("|"))]]){
   for(const [slice,g] of groups)scores.push({policy,fresh,scope,slice,...metrics(g)});
  }
  // Fee and adverse price adjustment assumptions, not exchange fee/fill estimates.
  for(const [fee,slip,min] of [[.02,0,.05],[0,0,.05],[.02,.02,.05],[.02,0,.10]]){
   // One position per city/day/kind within each separately reported policy.
   // First chronological cutoff with a qualifying signal; max EV at that cutoff.
   const chosen=[];
   for(const g of group(x,dayKind).values()){
    const opts=g.flatMap(r=>[["YES",r.p,r.q,r.y],["NO",1-r.p,1-r.q,1-r.y]].map(([side,prob,mark,payout])=>({...r,side,prob,mark,payout,cost:mark+slip+fee,ev:prob-mark-slip-fee,net:payout-mark-slip-fee}))).filter(r=>r.mark+slip<=1&&r.ev+1e-12>=min).sort((a,b)=>a.hour-b.hour||b.ev-a.ev||a.contract.localeCompare(b.contract)||a.side.localeCompare(b.side));
    if(opts.length)chosen.push(opts[0]);
   }
   const dates=[...new Set(x.map(r=>r.day))].sort((a,b)=>a-b);
   for(const [scope,slice,g,z] of [["all","all",x,chosen],...Array.from(group(x,r=>r.city+"|"+r.kind),([k,g])=>["city_kind",k,g,chosen.filter(r=>r.city+"|"+r.kind===k)])]){
    const ds=[...new Set(g.map(r=>r.day))].sort((a,b)=>a-b);
    summary.push({policy,fresh,fee,slip,min,scope,slice,eligible_city_day_kinds:group(g,dayKind).size,...stats(z,ds)});
   }
   for(const r of chosen)ledger.push({policy,fresh,fee,slip,min,city:r.city,day:r.day,kind:r.kind,hour:r.hour,contract:r.contract,side:r.side,mark_time:r.mark_time,age_seconds:r.age,mark:r.mark,prob:r.prob,payout:r.payout,cost:r.cost,ev:r.ev,net:r.net});
   for(const day of dates)daily.push({policy,fresh,fee,slip,min,day,...stats(chosen.filter(r=>r.day===day),[day])});
  }
 }
}
const csv=(a,fields=Object.keys(a[0]||{}))=>fields.join(",")+"\n"+a.map(r=>fields.map(k=>r[k]??"").join(",")).join("\n")+"\n";
mkdirSync(out,{recursive:true});
for(const [name,a] of Object.entries({summary,ledger,scores,daily}))writeFileSync(out+"/"+name+".csv",csv(a));
console.log(cohort==="exposed"?"Exploratory exposed Nov23–27 only;":"Additional historical replay only;",market.size,"marks;",scores.length,"score slices;",summary.length,"proxy summaries; zero executable positions.");
