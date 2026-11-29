// C022 fixed-candidate mark-price proxy, not a fill simulation.
// Usage: node proxy-sensitivity.mjs V1.csv NOV27.csv OUTPUT_DIR
import {readFileSync,writeFileSync,mkdirSync} from "node:fs";
import {join} from "node:path";
function evaluate(inputs){
 const picks={las_vegas:["daily",.5],los_angeles:["daily",.1],miami:["trend3",.1],new_york_city:["trend6",.1],san_francisco:["ridge72",.1]};
 const rows=[]; const ledgers=[];const mean=a=>a.reduce((s,v)=>s+v,0)/a.length;
 for(const [cohort,body] of inputs){
  const [header,...lines]=body.trim().split(/\r?\n/); const cols=header.split(",");
  const events=new Map(), contracts=new Set();
  for(const line of lines){
   const r=Object.fromEntries(line.split(",").map((v,i)=>[cols[i],v]));
   const [model,w]=picks[r.city];if(r.model!==model)continue;
   if(contracts.has(r.contract))throw Error("duplicate candidate contract");contracts.add(r.contract);
   const t=+r.target_utc_s,q=+r.market_yes,p=(1-w)*q+w*+r.yes_probability,y=+r.outcome;
   if(!(p>=0&&p<=1&&q>=0&&q<=1&&(y===0||y===1)))throw Error("bad probability/outcome");
   if(+r.latest_feature_pub>t-1800)throw Error("future predictor");
   const day=new Date((t-21600)*1000).toISOString().slice(0,10),key=r.city+"|"+t;
   if(!events.has(key))events.set(key,[]);
   events.get(key).push({city:r.city,t,day,contract:r.contract,p,q,y});
  }
  for(const fee of [0,.02])for(const min of [.05,.10]){
   for(const city of Object.keys(picks)){
    const ev=[...events.values()].filter(a=>a[0].city===city);
    const chosen=[];
    for(const a of ev){
     const options=a.flatMap(r=>[{...r,side:"YES",price:r.q,prob:r.p,payout:r.y},{...r,side:"NO",price:1-r.q,prob:1-r.p,payout:1-r.y}]).map(r=>({...r,ev:r.prob-r.price-fee})).filter(r=>r.ev+1e-12>=min).sort((a,b)=>b.ev-a.ev||a.contract.localeCompare(b.contract)||a.side.localeCompare(b.side));
     if(options.length){const x=options[0];chosen.push(x);ledgers.push({cohort,fee,min,...x,net:x.payout-x.price-fee});}
    }
    const net=chosen.reduce((s,r)=>s+r.payout-r.price-fee,0),cost=chosen.reduce((s,r)=>s+r.price+fee,0);
    rows.push({cohort,city,model:picks[city][0],weight:picks[city][1],fee,min,events:ev.length,contracts:ev.reduce((s,a)=>s+a.length,0),signals:chosen.length,net,cost,mean_ev:chosen.length?mean(chosen.map(r=>r.ev)):0,days:new Set(chosen.map(r=>r.day)).size});
   }
  }
 }
 const csv=(a,cols)=>cols.join(",")+"\n"+a.map(r=>cols.map(k=>typeof r[k]==="number"&&!Number.isInteger(r[k])?r[k].toFixed(10):r[k]).join(",")).join("\n")+"\n";
 return {rows,summary:csv(rows,Object.keys(rows[0])),ledger:csv(ledgers,Object.keys(ledgers[0]))};
}
const [a,b,out]=process.argv.slice(2);const r=evaluate([["exposed_23_26",readFileSync(a,"utf8")],["additional_27_non13",readFileSync(b,"utf8")]]);mkdirSync(out,{recursive:true});writeFileSync(join(out,"summary.csv"),r.summary);writeFileSync(join(out,"signals.csv"),r.ledger);
