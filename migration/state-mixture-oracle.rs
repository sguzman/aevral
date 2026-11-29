#[path="../src/adam.rs"] mod adam;
#[path="../src/features/tournament/neural/residual.rs"] mod residual;
#[path="../src/features/tournament/neural/state_mixture.rs"] mod state_mixture;
use state_mixture::{StateSpace,Mixture};
fn row(label:&str,v:&[f64]){print!("{label}");for x in v{print!(" {:.17e}",x);}println!();}
fn main(){
    let x:Vec<_>=(0..80).map(|i|((i%17) as f64-8.)/32.).collect();
    macro_rules! check {($m:expr,$name:expr)=>{{
        let mut m=$m;let name=$name;let mut a=adam::Adam::new(m.parameters(),0.001);
        row(&format!("{name}-parameters"),&[m.parameters() as f64]);
        for step in 0..5{
            row(&format!("{name}-pred-{step}"),&m.predict(&x));
            if step==4{break}
            let y=[if step==1{100.}else{0.1};24];
            let (loss,clip)=m.step(&x,&y,&mut a);
            row(&format!("{name}-loss-{step}"),&[loss,if clip{1.}else{0.}]);
        }
    }}}
    for w in [16,32]{for seed in [42,123,2026]{check!(StateSpace::new(w,seed),format!("ssm-{w}-{seed}"));}}
    for (e,w) in [(2,64),(4,64),(4,32)]{for seed in [42,123,2026]{check!(Mixture::new(e,w,seed),format!("moe-{e}-{w}-{seed}"));}}
}
