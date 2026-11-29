// C022 exploratory all-hour physical screen. Standard Node.js only; no npm dependencies.
// Usage: node campaigns/022-weather-market-edge/hourly-screen.mjs results/C022/cohort/observations.csv > /tmp/physical-metrics.csv
// Fixed November 2026 CT cohort; UTC-06:00 is valid only for these dates.
import { readFileSync } from "node:fs";

function hourlyScreen(csvText){
 const [h,...lines]=csvText.trim().split(/\r?\n/),cols=h.split(",");
 const obs=lines.map(l=>Object.fromEntries(l.split(",").map((v,i)=>[cols[i],v])));
 const cities=[...new Set(obs.map(r=>r.city))].sort();
 const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
 const fit=(a,t)=>{const x=mean(a.map(r=>r.t)),y=mean(a.map(r=>r.y));return y+a.reduce((s,r)=>s+(r.t-x)*(r.y-y),0)/a.reduce((s,r)=>s+(r.t-x)**2,0)*(t-x)};
 const round=x=>Math.sign(x)*Math.floor(Math.abs(x)+.5);
 const models=["persistence","trend3","trend6"];
 const metrics=[],allPred=[];
 for(let hour=0;hour<24;hour++){
  const cases=[];
  for(const city of cities){
   const rs=obs.filter(r=>r.city===city).map(r=>({t:+r.valid_utc_s,p:+r.published_utc_s,y:+r.F_rounded})).sort((a,b)=>a.t-b.t);
   for(let d=17;d<=26;d++){
    const t=Date.UTC(2026,10,d,hour+6)/1000;
    const ys=rs.filter(r=>r.t===t),a=rs.filter(r=>r.t<t&&r.p<=t-1800);
    if(ys.length!==1||a.length<6)throw Error(`missing ${city} ${d} ${hour}`);
    cases.push({city,d,hour,actual:ys[0].y,points:{persistence:a.at(-1).y,trend3:fit(a.slice(-3),t),trend6:fit(a.slice(-6),t)}});
   }
  }
  for(const model of models){
   const train=cases.filter(c=>c.d<=19).map(c=>c.actual-c.points[model]);
   const cal=cases.filter(c=>c.d>=20&&c.d<=22).map(c=>c.actual-c.points[model]);
   for(const variant of ["base","calibrated"]){
    const shift=variant==="base"?0:mean(cal)-mean(train);
    for(const c of cases.filter(c=>c.d>=23)){
     const draws=train.map(r=>round(c.points[model]+r+shift)),p=mean(draws);
     const crps=mean(draws.map(x=>Math.abs(x-c.actual)))-.5*mean(draws.flatMap(x=>draws.map(y=>Math.abs(x-y))));
     allPred.push({city:c.city,hour,day:c.d,model,variant,ae:Math.abs(p-c.actual),crps});
    }
    for(const city of cities){
     const a=allPred.filter(r=>r.city===city&&r.hour===hour&&r.model===model&&r.variant===variant);
     metrics.push({city,hour,model,variant,n:a.length,mae:mean(a.map(r=>r.ae)),crps:mean(a.map(r=>r.crps))});
    }
   }
  }
 }
 return "city,hour_ct,model,variant,test_city_days,mae_f,crps_f\n"+metrics.map(r=>[r.city,r.hour,r.model,r.variant,r.n,r.mae.toFixed(8),r.crps.toFixed(8)].join(",")).join("\n")+"\n";
}

process.stdout.write(hourlyScreen(readFileSync(process.argv[2], "utf8")));
