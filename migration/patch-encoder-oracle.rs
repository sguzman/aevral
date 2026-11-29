#[path="../src/adam.rs"] mod adam;
#[path="../src/features/tournament/neural/residual.rs"] mod residual;
#[path="../src/features/tournament/neural/encoder.rs"] mod encoder;
use encoder::Encoder;
fn row(label:&str,v:&[f64]){print!("{label}");for x in v{print!(" {:.17e}",x);}println!();}
fn main(){
    let x:Vec<_>=(0..80).map(|i|((i%17) as f64-8.)/32.).collect();
    for (p,d,pt) in [(6,16,true),(3,16,true),(6,8,false),(3,8,false),(6,16,false)]{
        for seed in [42,123,2026]{
            let mut m=Encoder::new(p,d,pt,seed);
            let mut a=adam::Adam::new(m.parameters(),0.001);
            let name=format!("case-{p}-{d}-{}-{seed}",if pt{1}else{0});
            row(&format!("{name}-parameters"),&[m.parameters() as f64]);
            for step in 0..5{
                row(&format!("{name}-pred-{step}"),&m.predict(&x));
                if step==4{break}
                let y=[if step==1{100.}else{0.1};24];
                let (loss,clip)=m.step(&x,&y,&mut a);
                row(&format!("{name}-loss-{step}"),&[loss,if clip{1.}else{0.}]);
            }
        }
    }
}
