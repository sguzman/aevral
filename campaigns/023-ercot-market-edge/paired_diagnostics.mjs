// Reproduce archived exploratory diagnostics using Node or compatible JS runtime.
import fs from 'node:fs';
const dir=process.argv[2]??'results/C023/weather-baselines';
const rows=fs.readFileSync(dir+'/predictions.csv','utf8').trim().split('\n').slice(1).map(l=>l.split(','));
const by={};for(const x of rows)(by[x[0]]??=[]).push({d:x[1],y:+x[2],p:+x[3],lo:+x[4],hi:+x[5],c:+x[6]});
const names=Object.keys(by);
if(rows.length!==2208||names.length!==12||!names.every(n=>by[n].length===184&&by[n].every((x,i)=>x.d===by.lag2[i].d&&x.y===by.lag2[i].y)))throw Error('cohort mismatch');
const avg=x=>x.reduce((a,b)=>a+b,0)/x.length;
let seed=20261202;const rand=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
const results=[];
for(const n of names.filter(n=>n.startsWith('weather')))for(const b of ['ridge1','weekday_lag2'])for(const metric of ['crps','mae']){
 const diff=by[n].map((x,i)=>metric==='crps'?by[b][i].c-x.c:Math.abs(by[b][i].p-x.y)-Math.abs(x.p-x.y));
 for(const L of [7,14,28]){
  const boot=[];for(let k=0;k<10000;k++){let sum=0,count=0;while(count<184){const st=Math.floor(rand()*184);for(let j=0;j<L&&count<184;j++,count++)sum+=diff[(st+j)%184]}boot.push(sum/184)}
  boot.sort((a,b)=>a-b);results.push([n,b,metric,L,avg(diff),boot[249],boot[9749]]);
 }
}
const bias=names.map(n=>[n,avg(by[n].map(x=>x.p-x.y)),avg(by[n].map(x=>(x.lo+x.hi)/2-x.y)),avg(by[n].map(x=>x.hi-x.lo))]);
const outputs={'paired-block-bootstrap.csv':'model,control,metric,block_days,mean_improvement_mw,lo95_mw,hi95_mw\n'+results.map(x=>x.join(',')).join('\n')+'\n','bias-diagnostics.csv':'model,point_bias_mw,interval_midpoint_bias_mw,mean_interval_width_mw\n'+bias.map(x=>x.join(',')).join('\n')+'\n'};
for(const [file,expected] of Object.entries(outputs)){if(fs.readFileSync(dir+'/'+file,'utf8')!==expected)throw Error('reproduction mismatch: '+file);console.log('Exact reproduction:',file);}
