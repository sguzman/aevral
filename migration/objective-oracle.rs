#[path="../src/features/tournament/neural/strategy/objectives.rs"] mod objectives;
use objectives::Objective;
fn main(){
 for (name,o,extra) in [("mse",Objective::Mse,0),("mae",Objective::Mae,0),("huber",Objective::Huber(0.4),0),("median",Objective::Median,0),("quantiles",Objective::Quantiles,48),("early",Objective::Early,0),("late",Objective::Late,0),("aux-mean",Objective::AuxMean,1),("aux-change",Objective::AuxChange(0.7),2),("bound",Objective::Bound(-0.5,0.5),0),("slope",Objective::Slope,0),("curvature",Objective::Curvature,0)]{
  let t:Vec<_>=(0..24).map(|i|(i as f64-12.)/16.).collect();
  let p:Vec<_>=(0..24+extra).map(|i|((i%17) as f64-8.)/8.).collect();
  let (v,g)=o.value_grad(&p,&t);print!("{name} {:.17e}",v);for x in g{print!(" {:.17e}",x);}println!();
 }
}
