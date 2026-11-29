#[path="../src/adam.rs"] mod adam;
#[path="../src/dense.rs"] mod dense;
#[path="../src/recurrent.rs"] mod recurrent;
#[path="../src/convolution.rs"] mod convolution;
#[path="../src/attention.rs"] mod attention;
#[path="../src/architecture.rs"] mod architecture;
#[path="../src/features/tournament/neural/residual.rs"] mod residual;
#[path="../src/features/tournament/neural/encoder.rs"] mod encoder;
#[path="../src/features/tournament/neural/seq2seq.rs"] mod seq2seq;
#[path="../src/features/tournament/neural/state_mixture.rs"] mod state_mixture;
#[path="../src/features/tournament/neural/structured.rs"] mod structured;
use adam::Adam;use dense::Dense;use recurrent::{Recurrent,Kind};use convolution::{Temporal,Kind as CKind};
use residual::Residual;use encoder::Encoder;use seq2seq::Seq2Seq;use state_mixture::{StateSpace,Mixture};use structured::Structured;use std::time::Instant;
const D:usize=80;const Y:usize=24;const GUARD:f64=1400.;
struct OriginInput{x:[f64;D]}
struct TrainingRow{input:OriginInput,normalized_target:[f64;Y]}
include!(concat!(env!("AEVRAL_ORACLE_DIR"),"/registry.rs"));
fn row(label:&str,v:&[f64]){print!("{label}");for x in v{print!(" {:.17e}",x);}println!();}
fn main(){
 let rows:Vec<_>=(0..8).map(|i|TrainingRow{input:OriginInput{x:std::array::from_fn(|j|(((j+i)%17)as f64-8.)/32.)},normalized_target:std::array::from_fn(|j|(j as f64-12.)/32.+i as f64/16.)}).collect();
 let refs:Vec<_>=rows.iter().collect();let x=&rows[0].input.x;
 for label in ["mlp-w128","mlp-w256","mlp-128x64","resmlp-w64-b2","resmlp-w128-b2","resmlp-w64-b4","rnn-p6-h16","rnn-p3-h16","rnn-p1-h16","gru-p6-h16","gru-p3-h16","gru-p1-h16","lstm-p6-h16","lstm-p3-h16","lstm-p1-h16","cnn-p6-c8","cnn-p3-c8","tcn-p6-c8","tcn-p3-c8","seq2seq-h16","seq2seq-h32","patchtst-p6-d16","patchtst-p3-d16","attention-p6-d8","attention-p3-d8","attention-p6-d16","ssm-h16","ssm-h32","moe-e2-w64","moe-e4-w64","moe-e4-w32","nbeats-w64-b2","nbeats-w128-b2","nbeats-w64-b4","nhits-w64","nhits-w128","dlinear-k7","dlinear-k25","nlinear-direct","nlinear-lead-bias","tide-w64","tide-w128"]{
  let mut m=Model::new(label,42).unwrap();row(&format!("{label}-parameters"),&[m.parameters() as f64]);row(&format!("{label}-initial"),&m.predict(x).unwrap());
  let clips=train(&mut m,&refs,2,42,Instant::now(),None).unwrap();row(&format!("{label}-clips"),&[clips as f64]);row(&format!("{label}-trained"),&m.predict(x).unwrap());
 }
 for label in ["mlp32","mlp64","mlp32x32","rnn","cnn","attention"]{
  let mut m=architecture::Model::new(label,42).unwrap();let name=format!("legacy-{label}");let y=[100.;24];
  row(&format!("{name}-parameters"),&[m.parameters() as f64]);row(&format!("{name}-initial"),&m.predict(x));
  let (loss,clip)=m.train_step(x,&y,0.005);row(&format!("{name}-sgd"),&[loss,if clip{1.}else{0.}]);row(&format!("{name}-after-sgd"),&m.predict(x));
  let mut opt=Adam::new(m.parameters(),0.001);let (loss,clip)=m.adam_step(x,&y,&mut opt);row(&format!("{name}-adam"),&[loss,if clip{1.}else{0.}]);row(&format!("{name}-after-adam"),&m.predict(x));
 }
}
