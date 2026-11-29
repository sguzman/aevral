#[path="../src/adam.rs"] mod adam;
#[path="../src/features/tournament/neural/residual.rs"] mod residual;
#[path="../src/features/tournament/neural/structured.rs"] mod structured;
use structured::Structured;
fn row(label:&str,v:&[f64]){print!("{label}");for x in v{print!(" {:.17e}",x);}println!();}
fn main(){
 let x:Vec<_>=(0..80).map(|i|((i%17) as f64-8.)/32.).collect();
 let x2:Vec<_>=x.iter().map(|v|-v).collect();
 for label in ["nbeats-w64-b2","nbeats-w128-b2","nbeats-w64-b4","nhits-w64","nhits-w128","dlinear-k7","dlinear-k25","nlinear-direct","nlinear-lead-bias","tide-w64","tide-w128"]{
  for seed in [42,123,2026]{
   let mut m=Structured::new(label,seed).unwrap();let mut a=adam::Adam::new(m.parameters(),0.001);let name=format!("{label}-{seed}");
   row(&format!("{name}-parameters"),&[m.parameters() as f64]);
   for step in 0..5{row(&format!("{name}-pred-{step}"),&m.predict(&x));if step==4{break}
    let y=[if step==1{100.}else{0.1};24];let (loss,clip)=m.step(&x,&y,&mut a);row(&format!("{name}-loss-{step}"),&[loss,if clip{1.}else{0.}]);}
  }
 }
 for label in ["nhits-w64","dlinear-k7","tide-w64"]{
  let mut m=Structured::new(label,42).unwrap();let mut a=adam::Adam::new(m.parameters(),0.001);let name=format!("batch-{label}");
  row(&format!("{name}-parameters"),&[m.parameters() as f64]);
  for step in 0..5{row(&format!("{name}-pred-{step}"),&m.predict(&x));if step==4{break}
   let y=[0.4;24];let y2=[-0.2;24];let (loss,clip)=m.optimization_mae_batch(&[(&x,&y),(&x2,&y2)],&mut a,0.0001);row(&format!("{name}-loss-{step}"),&[loss,if clip{1.}else{0.}]);}
 }
}
