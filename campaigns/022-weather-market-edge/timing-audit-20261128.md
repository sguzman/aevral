# C022 market timestamp alignment audit — 2026-11-28 CT

Use V1 previously fixed city candidates, not reselected on the filtered subsets. Historical transaction prints are not executable bid/ask quotes. Earlier forecast probabilities use all features published by the target-minus-30-minute cutoff; a market print can precede the latest feature. Compare only rows whose latest feature publication is at or before the print, then additionally cap print age relative to cutoff at 15 and 5 minutes. No retraining. Mark timestamps parsed to milliseconds (feature timestamps integer seconds); conservative truncation for the age boundary is immaterial at this resolution but not nanosecond exact. This is a diagnostic, not a claim that a blend using this mark was actually issued then or that the mark remained actionable. One hypothetical highest net-EV unit per eligible city-hour, fee .02, net EV threshold .05, price proxy from mark, same tie break as V1. Brier/logloss event weighted, paired identical subset; zero executable positions. Both cohorts separate. Source blobs:

- results/C022/temperature-zoo/market-probabilities.csv: 05446fce6152adeddad9de3116824d44127089c2
- results/C022/hourly-market-screen-v2/matched-marks.csv: 572bce57357a2802d4856559d487a598c2a4b2cc
- results/C022/nov27-check/scored/market-probabilities.csv: 18827201945a5cca3cda2103af4e9a88f9644471
- results/C022/nov27-check/matching/non13-marks.csv: ee70efe49cbeb3408308994594ed3dc5b0e2b156

## Numerical results

```csv
cohort,city,filter,contracts,events,market_brier,blend_brier,market_logloss,blend_logloss,signals,proxy_net,proxy_cost
exposed_23_26,las_vegas,original,206,65,0.1340221868,0.1236770898,0.4393126804,0.4064141277,60,3.9500000000,19.0500000000
exposed_23_26,las_vegas,known_at_mark,206,65,0.1340221868,0.1236770898,0.4393126804,0.4064141277,60,3.9500000000,19.0500000000
exposed_23_26,las_vegas,known_at_mark_age15,78,49,0.1600938776,0.1542744903,0.4999076300,0.4815999246,38,3.7000000000,14.3000000000
exposed_23_26,las_vegas,known_at_mark_age5,20,17,0.2077617647,0.1909322767,0.6177393206,0.5623998385,12,2.8100000000,5.1900000000
exposed_23_26,los_angeles,original,188,66,0.1238860678,0.1260093146,0.4057278490,0.4136817129,10,-0.9300000000,1.9300000000
exposed_23_26,los_angeles,known_at_mark,188,66,0.1238860678,0.1260093146,0.4057278490,0.4136817129,10,-0.9300000000,1.9300000000
exposed_23_26,los_angeles,known_at_mark_age15,87,58,0.1678537356,0.1690756774,0.5071946403,0.5119141607,5,0.9600000000,1.0400000000
exposed_23_26,los_angeles,known_at_mark_age5,35,31,0.1923274194,0.1945442241,0.5590195460,0.5647873773,1,0.7000000000,0.3000000000
exposed_23_26,miami,original,188,67,0.1380216560,0.1380002441,0.4479315671,0.4456753814,5,0.0700000000,0.9300000000
exposed_23_26,miami,known_at_mark,188,67,0.1380216560,0.1380002441,0.4479315671,0.4456753814,5,0.0700000000,0.9300000000
exposed_23_26,miami,known_at_mark_age15,71,48,0.1689795139,0.1711366438,0.5307605842,0.5341378212,2,0.6200000000,0.3800000000
exposed_23_26,miami,known_at_mark_age5,23,20,0.2192275000,0.2213959807,0.6892167436,0.6935454882,0,0,0
exposed_23_26,new_york_city,original,236,70,0.0931928061,0.0925090779,0.3316576466,0.3297409817,10,0.6400000000,1.3600000000
exposed_23_26,new_york_city,known_at_mark,236,70,0.0931928061,0.0925090779,0.3316576466,0.3297409817,10,0.6400000000,1.3600000000
exposed_23_26,new_york_city,known_at_mark_age15,89,53,0.1260500629,0.1300883375,0.4149329767,0.4255733287,8,-0.0800000000,1.0800000000
exposed_23_26,new_york_city,known_at_mark_age5,32,26,0.1368211538,0.1395749320,0.4515226174,0.4545954930,3,-0.5200000000,0.5200000000
exposed_23_26,san_francisco,original,179,68,0.1355880252,0.1354998777,0.4280901392,0.4253514557,4,0.3700000000,0.6300000000
exposed_23_26,san_francisco,known_at_mark,179,68,0.1355880252,0.1354998777,0.4280901392,0.4253514557,4,0.3700000000,0.6300000000
exposed_23_26,san_francisco,known_at_mark_age15,69,50,0.1672140000,0.1688561081,0.4971629777,0.5031033821,2,-0.2900000000,0.2900000000
exposed_23_26,san_francisco,known_at_mark_age5,25,23,0.1744434783,0.1779143296,0.5194928099,0.5272772381,0,0,0
additional_27_non13,las_vegas,original,89,17,0.1206573109,0.1005636971,0.4053835454,0.3399450283,14,2.2200000000,7.7800000000
additional_27_non13,las_vegas,known_at_mark,89,17,0.1206573109,0.1005636971,0.4053835454,0.3399450283,14,2.2200000000,7.7800000000
additional_27_non13,las_vegas,known_at_mark_age15,7,7,0.2502428571,0.2464985415,0.7025191736,0.6880260718,0,0,0
additional_27_non13,las_vegas,known_at_mark_age5,3,3,0.1285333333,0.1230892451,0.4276142888,0.4078017813,0,0,0
additional_27_non13,los_angeles,original,58,18,0.1909426852,0.1841821456,0.5543486549,0.5414975029,9,-0.5600000000,1.5600000000
additional_27_non13,los_angeles,known_at_mark,58,18,0.1909426852,0.1841821456,0.5543486549,0.5414975029,9,-0.5600000000,1.5600000000
additional_27_non13,los_angeles,known_at_mark_age15,18,13,0.2192269231,0.2074480636,0.6166727998,0.5925379460,1,-0.0700000000,0.0700000000
additional_27_non13,los_angeles,known_at_mark_age5,9,7,0.2255642857,0.2188519512,0.6255778645,0.6123551094,1,-0.0700000000,0.0700000000
additional_27_non13,miami,original,64,18,0.1406518519,0.1392862458,0.4523031914,0.4504323396,4,-0.7700000000,0.7700000000
additional_27_non13,miami,known_at_mark,64,18,0.1406518519,0.1392862458,0.4523031914,0.4504323396,4,-0.7700000000,0.7700000000
additional_27_non13,miami,known_at_mark_age15,18,10,0.1609750000,0.1550163708,0.5040360309,0.4885279202,2,-0.3800000000,0.3800000000
additional_27_non13,miami,known_at_mark_age5,7,6,0.1109833333,0.1175390723,0.3932680564,0.4087354190,1,-0.1900000000,0.1900000000
additional_27_non13,new_york_city,original,75,18,0.1333645767,0.1343131080,0.4288793355,0.4293241113,2,1.5800000000,0.4200000000
additional_27_non13,new_york_city,known_at_mark,75,18,0.1333645767,0.1343131080,0.4288793355,0.4293241113,2,1.5800000000,0.4200000000
additional_27_non13,new_york_city,known_at_mark_age15,21,11,0.1482386364,0.1589891132,0.4647143500,0.4903718171,1,-0.1900000000,0.1900000000
additional_27_non13,new_york_city,known_at_mark_age5,8,7,0.1909785714,0.1898229293,0.5660014672,0.5658461380,0,0,0
additional_27_non13,san_francisco,original,64,20,0.1032425119,0.1022567852,0.3606007015,0.3608703411,1,-0.0800000000,0.0800000000
additional_27_non13,san_francisco,known_at_mark,64,20,0.1032425119,0.1022567852,0.3606007015,0.3608703411,1,-0.0800000000,0.0800000000
additional_27_non13,san_francisco,known_at_mark_age15,11,10,0.1563750000,0.1510506739,0.4976198099,0.4889106361,0,0,0
additional_27_non13,san_francisco,known_at_mark_age5,4,3,0.1760166667,0.1820558223,0.5438478427,0.5588893980,0,0,0
```

## Reproduction (Node standard library, no packages)

Save the following as a local .mjs and invoke with the four source file paths in order listed above. The numerical function was executed in JS before persistence; standalone wrapper not independently tested.

```js
import {readFileSync} from "node:fs";
function timingAudit(inputs){
 const parse=s=>{let [h,...ls]=s.trim().split(/\r?\n/);h=h.split(",");return ls.map(l=>Object.fromEntries(l.split(",").map((v,i)=>[h[i],v])))};
 const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
 const picks={las_vegas:["daily",.5],los_angeles:["daily",.1],miami:["trend3",.1],new_york_city:["trend6",.1],san_francisco:["ridge72",.1]};
 const output=[];
 for(const [cohort,probs,marks] of inputs){
  const index=new Map();
  for(const r of parse(marks).filter(x=>x.lead_minutes==="30")){
   if(index.has(r.contract))throw Error("duplicate mark");
   index.set(r.contract,r);
  }
  const rows=parse(probs).filter(r=>r.model===picks[r.city][0]).map(r=>{
   const m=index.get(r.contract);if(!m||m.city!==r.city||m.target_utc_s!==r.target_utc_s||+m.yes_mark!==+r.market_yes||+m.yes_outcome!==+r.outcome)throw Error("mark parity");
   const t=+r.target_utc_s,cut=t-1800,stamp=Date.parse(m.mark_time)/1000,pub=+r.latest_feature_pub;
   if(!(stamp<=cut&&stamp>=cut-1800&&pub<=cut))throw Error("timestamp out of bounds");
   const q=+r.market_yes,p=(1-picks[r.city][1])*q+picks[r.city][1]*+r.yes_probability,y=+r.outcome;
   return {city:r.city,contract:r.contract,t,stamp,pub,age:cut-stamp,q,p,y};
  });
  for(const city of Object.keys(picks)){
   const all=rows.filter(r=>r.city===city);
   for(const [filter,fn] of [["original",r=>true],["known_at_mark",r=>r.pub<=r.stamp],["known_at_mark_age15",r=>r.pub<=r.stamp&&r.age<=900],["known_at_mark_age5",r=>r.pub<=r.stamp&&r.age<=300]]){
    const a=all.filter(fn),ev=new Map();
    for(const r of a){if(!ev.has(r.t))ev.set(r.t,[]);ev.get(r.t).push(r)}
    const groups=[...ev.values()];
    const brier=k=>groups.length?mean(groups.map(g=>mean(g.map(r=>(r[k]-r.y)**2)))):null;
    const logloss=k=>groups.length?mean(groups.map(g=>mean(g.map(r=>-Math.log(Math.max(1e-6,r.y?r[k]:1-r[k])))))):null;
    let count=0,net=0,cost=0;
    for(const g of groups){
     const options=g.flatMap(r=>[{contract:r.contract,side:"YES",price:r.q,p:r.p,y:r.y},{contract:r.contract,side:"NO",price:1-r.q,p:1-r.p,y:1-r.y}]).map(r=>({...r,ev:r.p-r.price-.02})).filter(r=>r.ev+1e-12>=.05).sort((a,b)=>b.ev-a.ev||a.contract.localeCompare(b.contract)||a.side.localeCompare(b.side));
     if(options.length){let r=options[0];count++;net+=r.y-r.price-.02;cost+=r.price+.02;}
    }
    output.push({cohort,city,filter,contracts:a.length,events:groups.length,market_brier:brier("q"),blend_brier:brier("p"),market_logloss:logloss("q"),blend_logloss:logloss("p"),signals:count,proxy_net:net,proxy_cost:cost});
   }
  }
 }
 return output;
}
const [a,b,c,d]=process.argv.slice(2).map(p=>readFileSync(p,"utf8"));
console.log(JSON.stringify(timingAudit([["exposed_23_26",a,b],["additional_27_non13",c,d]]),null,2));
```

Expanded temporal model run 46214327673 remained queued when work began; no new CI experiment launched for this audit.
