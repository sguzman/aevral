//! C022 temperature-only adaptations, frozen short-horizon benchmark.
use aevral::{Mlp,dense::Dense,adam::Adam,recurrent::{Recurrent,Kind as RKind},convolution::{Temporal,Kind as CKind},attention::Attention,features::tournament::p13::{P13,CalibrationOrigin}};
use std::{collections::{BTreeMap,BTreeSet},fs,io::{BufWriter,Write},path::Path};
const START:i64=1792368000;
const TRAIN:i64=1792627200;
const CAL:i64=1793836800;
const TEST:i64=1794268800;
const END:i64=1794787200;
const DST_END:i64=1793516400;
const LEAD:i64=1800;
const NAMES:[&str;16]=["persistence","daily","trend3","trend6","ridge8","ridge24","ridge72","mlp24","dense72","rnn72","gru72","lstm72","cnn72","tcn72","attention72","p13_temporal_adapted"];
#[derive(Clone,Copy,Debug)]
struct Obs{pubtime:i64,temp:f64,label:f64}
type Series=BTreeMap<i64,Obs>;
type Data=BTreeMap<String,Series>;
#[derive(Clone,Debug)]
struct Case{t:i64,origin:i64,latest_pub:i64,target_pub:i64,history:Vec<f64>,daily:f64,actual:f64}
fn load(path:&Path,data:&mut Data,official:bool){
    let text=fs::read_to_string(path).unwrap();
    let mut lines=text.lines();
    let header:Vec<_>=lines.next().unwrap().split(',').collect();
    let ix=|s:&str|header.iter().position(|x|*x==s).unwrap();
    let (ci,ti,pi,ki,yi)=(ix("city"),ix("valid_utc_s"),ix(if official{"published_utc_s"}else{"available_no_earlier_than_utc_s"}),ix(if official{"kelvin_cent"}else{"kelvin"}),ix("F_rounded"));
    for l in lines{
        let r:Vec<_>=l.split(',').collect();
        let t:i64=r[ti].parse().unwrap();let pubtime:i64=r[pi].parse().unwrap();
        let k:f64=r[ki].parse::<f64>().unwrap()/if official{100.}else{1.};
        let temp=(k-273.15)*1.8+32.;
        let label:f64=r[yi].parse().unwrap();
        let num=9*((k*100.).round() as i64-27315)+16000;
        let rounded=num.signum()*((num.abs()+250)/500);
        assert!(pubtime>=t && temp.is_finite() && rounded as f64==label);
        assert!(data.entry(r[ci].into()).or_default().insert(t,Obs{pubtime,temp,label}).is_none());
    }
}
fn case(s:&Series,t:i64)->Option<Case>{
    let y=s.get(&t)?;
    let cutoff=t-LEAD;
    let (&origin,_)=s.range(..t).rev().find(|(_,v)|v.pubtime<=cutoff)?;
    let mut h=Vec::new();let mut latest_pub=i64::MIN;
    for lag in (0..72).rev(){
        let v=s.get(&(origin-lag*3600))?;
        if v.pubtime>cutoff{return None}
        latest_pub=latest_pub.max(v.pubtime);h.push(v.temp);
    }
    let d=s.get(&(t-86400))?;
    if d.pubtime>cutoff{return None}
    latest_pub=latest_pub.max(d.pubtime);
    Some(Case{t,origin,latest_pub,target_pub:y.pubtime,history:h,daily:d.temp,actual:y.label})
}
fn features(c:&Case,n:usize)->Vec<f64>{
    let last=*c.history.last().unwrap();
    let mut x:Vec<_>=c.history[72-n..].iter().map(|v|(v-last)/10.).collect();
    let off=if c.t<DST_END{5*3600}else{6*3600};
    let phase=std::f64::consts::TAU*((c.t-off).rem_euclid(86400) as f64)/86400.;
    x.extend([last/100.,phase.sin(),phase.cos(),(c.t-c.origin) as f64/3600.,1.]);
    x
}
fn trend(c:&Case,n:usize)->f64{
    let h=&c.history[72-n..];let mean=h.iter().sum::<f64>()/n as f64;
    let mid=(n-1) as f64/2.;
    let slope=h.iter().enumerate().map(|(i,y)|(i as f64-mid)*(y-mean)).sum::<f64>()/(0..n).map(|i|(i as f64-mid).powi(2)).sum::<f64>();
    mean+slope*(mid+(c.t-c.origin) as f64/3600.)
}
fn ridge(train:&[Case],n:usize)->Vec<f64>{
    let k=n+5;let mut a=vec![vec![0.;k+1];k];
    for c in train{
        let x=features(c,n);let y=(c.actual-c.history[71])/10.;
        for i in 0..k{for j in 0..k{a[i][j]+=x[i]*x[j];}a[i][k]+=x[i]*y;}
    }
    for i in 0..k-1{a[i][i]+=5.;}
    for i in 0..k{
        let p=(i..k).max_by(|&u,&v|a[u][i].abs().total_cmp(&a[v][i].abs())).unwrap();a.swap(i,p);
        let pivot=a[i][i];assert!(pivot.abs()>1e-12);
        for j in i..=k{a[i][j]/=pivot;}
        for row in 0..k{if row!=i{let f=a[row][i];for j in i..=k{let v=a[i][j];a[row][j]-=f*v;}}}
    }
    a.iter().map(|v|v[k]).collect()
}
// These 80 inputs are an explicitly new temperature-only schema, not the
// original station covariate schema. All features are from the origin or earlier.
fn sequence_features(c:&Case)->Vec<f64>{
    let last=c.history[71];
    let off=if c.origin<DST_END{5*3600}else{6*3600};
    let phase=std::f64::consts::TAU*((c.origin-off).rem_euclid(86400) as f64)/86400.;
    let week=std::f64::consts::TAU*(c.origin.rem_euclid(7*86400) as f64)/(7.*86400.);
    let mut x:Vec<_>=c.history.iter().map(|v|(v-last)/10.).collect();
    x.extend([last/100.,phase.sin(),phase.cos(),week.sin(),week.cos(),
        (last-c.history[47])/10.,(last-c.history[65])/10.,(last-c.history[70])/10.]);
    assert_eq!(x.len(),80);x
}
fn sequence_targets(c:&Case,s:&Series,fit_cutoff:i64)->Option<[f64;24]>{
    let mut y=[0.;24];
    for (j,v) in y.iter_mut().enumerate(){
        let o=s.get(&(c.origin+(j as i64+1)*3600))?;
        if o.pubtime>fit_cutoff{return None}
        *v=(o.label-c.history[71])/10.;
    }
    Some(y)
}
fn lead_index(c:&Case)->usize{
    let d=c.t-c.origin;assert!(d%3600==0 && (3600..=86400).contains(&d));(d/3600-1) as usize
}
enum Model{Baseline(usize),Ridge(usize,Vec<f64>),Mlp(Mlp),Dense(Dense),Rnn(Recurrent),Conv(Temporal),Attention(Attention),P13Adapted{tree:P13,members:Box<[Model;4]>}}
impl Model{
 fn predict(&self,c:&Case)->f64{
    let last=c.history[71];
    match self{
      Self::Baseline(0)=>last,Self::Baseline(1)=>c.daily,Self::Baseline(2)=>trend(c,3),Self::Baseline(3)=>trend(c,6),
      Self::Baseline(_)=>unreachable!(),
      Self::Ridge(n,w)=>last+10.*features(c,*n).iter().zip(w).map(|(x,w)|x*w).sum::<f64>(),
      Self::Mlp(m)=>last+10.*m.predict(&features(c,24))[0],
      Self::Dense(m)=>last+10.*m.predict(&features(c,72))[0],
      Self::Rnn(m)=>last+10.*m.predict(&sequence_features(c))[lead_index(c)],
      Self::Conv(m)=>last+10.*m.predict(&sequence_features(c))[lead_index(c)],
      Self::Attention(m)=>last+10.*m.predict(&sequence_features(c))[lead_index(c)],
      Self::P13Adapted{members,..}=>members.iter().map(|m|m.predict(c)).sum::<f64>()/4.,
    }
 }
}
fn models(train:&[Case],s:&Series)->Vec<Model>{
    let mut v:Vec<_>=(0..4).map(Model::Baseline).collect();
    for n in [8,24,72]{v.push(Model::Ridge(n,ridge(train,n)));}
    let mut m=Mlp::new(29,16,1,42);
    let mut d=Dense::new(&[77,24,12,1],42);let mut opt=Adam::new(d.parameters(),0.001);
    for _ in 0..40{
        for c in train{
            let y=[(c.actual-c.history[71])/10.];
            assert!(m.train_step(&features(c,24),&y,0.005).is_finite());
            assert!(d.adam_step(&features(c,72),&y,&mut opt).0.is_finite());
        }
    }
    v.push(Model::Mlp(m));v.push(Model::Dense(d));
    let mut seen=BTreeSet::new();
    let seq:Vec<_>=train.iter().filter_map(|c|{
        if !seen.insert(c.origin){return None}
        Some((sequence_features(c),sequence_targets(c,s,CAL-LEAD)?))
    }).collect();
    assert!(seq.len()>=290,"insufficient complete 24-hour training labels: {}",seq.len());
    for kind in [RKind::Rnn,RKind::Gru,RKind::Lstm]{
        let mut m=Recurrent::c009(kind,6,42);let mut opt=Adam::new(m.parameters(),0.001);
        for _ in 0..20{for (x,y) in &seq{assert!(m.adam_step(x,y,&mut opt).0.is_finite());}}
        v.push(Model::Rnn(m));
    }
    for kind in [CKind::Cnn,CKind::Tcn]{
        let mut m=Temporal::c009(kind,6,42);let mut opt=Adam::new(m.parameters(),0.001);
        for _ in 0..20{for (x,y) in &seq{assert!(m.adam_step(x,y,&mut opt).0.is_finite());}}
        v.push(Model::Conv(m));
    }
    let mut m=Attention::new(42);let mut opt=Adam::new(m.parameters(),0.001);
    for _ in 0..20{for (x,y) in &seq{assert!(m.adam_step(x,y,&mut opt).0.is_finite());}}
    v.push(Model::Attention(m));v
}
// Reuse the exact P13 calibrator, not its original station/member pipeline.
// Fixed alternate members: RNN, GRU, LSTM, TCN, all fit on the V2 training split.
fn member_sequence(m:&Model,c:&Case)->[f64;24]{
    let x=sequence_features(c);let last=c.history[71];
    let pred=match m{
        Model::Rnn(m)=>m.predict(&x),
        Model::Conv(m)=>m.predict(&x),
        _=>panic!("unexpected adapted member")
    };
    pred.map(|p|last+10.*p)
}
fn copy_member(m:&Model)->Model{
    match m{Model::Rnn(m)=>Model::Rnn(m.clone()),Model::Conv(m)=>Model::Conv(m.clone()),_=>panic!("unexpected adapted member")}
}
fn p13_adapted(zoo:&[Model],cal:&[Case],s:&Series)->(Model,Vec<CalibrationOrigin>){
    let members=Box::new([9,10,11,13].map(|i|copy_member(&zoo[i])));
    let mut seen=BTreeSet::new();
    // P13 uses integer UTC minutes since 2000, not Unix seconds.
    let minute=|t:i64|{assert_eq!(t%60,0);(t-946684800)/60};
    let rows:Vec<_>=cal.iter().filter_map(|c|{
        if c.origin<CAL || !seen.insert(c.origin){return None}
        sequence_targets(c,s,TEST-LEAD)?;
        let target=std::array::from_fn(|h|s[&(c.origin+(h as i64+1)*3600)].label);
        let predictions=std::array::from_fn(|i|member_sequence(&members[i],c));
        Some(CalibrationOrigin{origin:minute(c.origin),fit_cutoff:minute(CAL),target,members:predictions})
    }).collect();
    assert!(rows.len()>=80 && rows.len()<256,"calibration origins {}",rows.len());
    let tree=P13::fit(&rows,minute(TEST)).unwrap();
    let bytes=tree.model_bytes().unwrap();
    let restored=P13::from_model_bytes(&bytes).unwrap();
    assert_eq!(restored.model_bytes().unwrap(),bytes);
    assert_eq!(tree.support(&rows[0].members).unwrap(),restored.support(&rows[0].members).unwrap());
    (Model::P13Adapted{tree:restored,members},rows)
}
fn mean(x:&[f64])->f64{x.iter().sum::<f64>()/x.len() as f64}
fn quant(x:&[f64],p:f64)->f64{x[((p*x.len() as f64).ceil() as usize).saturating_sub(1).min(x.len()-1)]}
fn draws(m:&Model,c:&Case,res:&[f64])->Vec<f64>{
    if let Model::P13Adapted{tree,members}=m{
        let v=std::array::from_fn(|i|member_sequence(&members[i],c));
        let a=tree.support(&v).unwrap()[lead_index(c)].map(f64::round).to_vec();
        assert!(a.windows(2).all(|w|w[0]<=w[1]));return a
    }
    let p=m.predict(c);assert!(p.is_finite());
    let mut a:Vec<_>=res.iter().map(|r|(p+r).round()).collect();a.sort_by(f64::total_cmp);a
}
fn main(){
    let args:Vec<_>=std::env::args().collect();assert_eq!(args.len(),5,"history-dir official.csv matched-marks.csv out");
    let mut data=Data::new();
    for shard in ["oct19-25","oct26-nov01","nov02-08","nov09-15"]{load(&Path::new(&args[1]).join(shard).join("observations.csv"),&mut data,false);}
    assert_eq!(data.len(),5);for s in data.values(){assert_eq!(s.len(),672);assert_eq!(s.keys().copied().collect::<Vec<_>>(),(START..END).step_by(3600).collect::<Vec<_>>());}
    let mut official=Data::new();load(Path::new(&args[2]),&mut official,true);
    let marks=fs::read_to_string(&args[3]).unwrap();let mut lines=marks.lines();
    let header:Vec<_>=lines.next().unwrap().split(',').collect();let ix=|s:&str|header.iter().position(|x|*x==s).unwrap();
    let idx=(ix("contract"),ix("city"),ix("target_utc_s"),ix("strike_f"),ix("lead_minutes"),ix("yes_mark"),ix("yes_outcome"));
    let marks:Vec<_>=lines.map(|l|l.split(',').collect::<Vec<_>>()).filter(|r|r[idx.4]=="30").collect();
    let out=Path::new(&args[4]);fs::create_dir_all(out).unwrap();
    let mut scores=BufWriter::new(fs::File::create(out.join("physical-predictions.csv")).unwrap());
    let mut probs=BufWriter::new(fs::File::create(out.join("market-probabilities.csv")).unwrap());
    let mut coverage=BufWriter::new(fs::File::create(out.join("cohort.csv")).unwrap());
    let mut residuals=BufWriter::new(fs::File::create(out.join("calibration-residuals.csv")).unwrap());
    writeln!(scores,"city,target_utc_s,origin_utc_s,latest_feature_pub,model,actual_f,point_f,mae_f,crps_f,covered80").unwrap();
    writeln!(probs,"city,target_utc_s,origin_utc_s,latest_feature_pub,contract,model,yes_probability,market_yes,outcome").unwrap();
    writeln!(coverage,"city,train,calibration,test,market_contracts,market_events").unwrap();
    writeln!(residuals,"city,model,target_utc_s,residual_f").unwrap();
    let mut p13_evidence=BufWriter::new(fs::File::create(out.join("p13-calibration.csv")).unwrap());
    writeln!(p13_evidence,"city,origin_utc_minutes_since_2000,fit_cutoff,lead,target_f,rnn_f,gru_f,lstm_f,tcn_f").unwrap();
    for (city,s) in &data{
        let train:Vec<_>=(TRAIN..CAL).step_by(3600).filter_map(|t|case(s,t)).filter(|c|c.target_pub<=CAL-LEAD).collect();
        let cal:Vec<_>=(CAL..TEST).step_by(3600).filter_map(|t|case(s,t)).filter(|c|c.target_pub<=TEST-LEAD).collect();
        let test:Vec<_>=(TEST..END).step_by(3600).filter_map(|t|case(s,t)).collect();
        assert!(train.len()>=330 && cal.len()>=115 && test.len()>=140);
        let mut zoo=models(&train,s);
        let (adapted,rows)=p13_adapted(&zoo,&cal,s);
        if let Model::P13Adapted{tree,..}=&adapted{
            fs::write(out.join(format!("{city}-p13-calibrator.aev")),tree.model_bytes().unwrap()).unwrap();
        }
        for row in &rows{for h in 0..24{
            writeln!(p13_evidence,"{city},{},{},{},{:.8},{:.8},{:.8},{:.8},{:.8}",
                row.origin,row.fit_cutoff,h+1,row.target[h],row.members[0][h],row.members[1][h],row.members[2][h],row.members[3][h]).unwrap();
        }}
        println!("p13-adapted calibration origins {city}: {}; per-lead tree cannot split below 256",rows.len());
        zoo.push(adapted);
        let mut mk=0;let mut events=BTreeSet::new();
        for (name,m) in NAMES.iter().zip(zoo.iter()){
            let res:Vec<_>=cal.iter().map(|c|c.actual-m.predict(c)).collect();
            for (c,r) in cal.iter().zip(&res){writeln!(residuals,"{city},{name},{},{:.10}",c.t,r).unwrap();}
            for c in &test{
                let a=draws(m,c,&res);let point=mean(&a);
                let crps=mean(&a.iter().map(|x|(x-c.actual).abs()).collect::<Vec<_>>())-
                    a.iter().enumerate().map(|(i,x)|(2.*i as f64-a.len() as f64+1.)*x).sum::<f64>()/(a.len()*a.len()) as f64;
                let covered=c.actual>=quant(&a,0.1)&&c.actual<=quant(&a,0.9);
                writeln!(scores,"{city},{},{},{},{name},{},{point:.8},{:.8},{crps:.8},{}",c.t,c.origin,c.latest_pub,c.actual,(point-c.actual).abs(),u8::from(covered)).unwrap();
            }
            for r in marks.iter().filter(|r|r[idx.1]==city){
                let t:i64=r[idx.2].parse().unwrap();let strike:f64=r[idx.3].parse().unwrap();let y:f64=r[idx.6].parse().unwrap();
                let Some(c)=case(&official[city],t) else{continue};
                assert_eq!(y,if c.actual>strike{1.}else{0.});
                let a=draws(m,&c,&res);let p=a.iter().filter(|&&v|v>strike).count() as f64/a.len() as f64;
                if *name==NAMES[0]{mk+=1;events.insert(t);}
                writeln!(probs,"{city},{t},{},{},{},{name},{p:.10},{},{}",c.origin,c.latest_pub,r[idx.0],r[idx.5],r[idx.6]).unwrap();
            }
        }
        writeln!(coverage,"{city},{},{},{},{mk},{}",train.len(),cal.len(),test.len(),events.len()).unwrap();
    }
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn cutoff_and_gap(){
    let t=START+100*3600;let mut s=Series::new();
    for i in 0..=100{let v=START+i*3600;s.insert(v,Obs{pubtime:v+2700,temp:60.,label:60.});}
    let c=case(&s,t).unwrap();assert_eq!(c.origin,t-7200);assert!(c.latest_pub<=t-LEAD);
    s.remove(&(t-10*3600));assert!(case(&s,t).is_none());
 }
 #[test]fn sequence_label_cutoff(){
    let t=START+100*3600;let mut s=Series::new();
    for i in 0..=125{let v=START+i*3600;s.insert(v,Obs{pubtime:v+2700,temp:60.,label:60.});}
    let c=case(&s,t).unwrap();assert_eq!(lead_index(&c),1);
    assert_eq!(sequence_features(&c).len(),80);
    assert!(sequence_targets(&c,&s,c.origin+24*3600+2699).is_none());
    assert_eq!(sequence_targets(&c,&s,c.origin+24*3600+2700),Some([0.;24]));
 }
 #[test]fn trend_exact(){let c=Case{t:7200,origin:0,latest_pub:0,target_pub:9000,history:(0..72).map(|x|x as f64).collect(),daily:0.,actual:73.};assert!((trend(&c,6)-73.).abs()<1e-10);}
}
