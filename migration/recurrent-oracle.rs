#[path="../src/adam.rs"] mod adam;
#[path="../src/recurrent.rs"] mod recurrent;
use recurrent::{Kind,Recurrent};
fn row(label:&str,v:&[f64]){print!("{label}");for x in v{print!(" {:.17e}",x);}println!();}
fn main(){
    let x:Vec<_>=(0..80).map(|i|((i%17) as f64-8.)/32.).collect();
    for (label,kind) in [("rnn",Kind::Rnn),("gru",Kind::Gru),("lstm",Kind::Lstm)]{
        for patch in [0,1,3,6]{
            for mode in ["adam","sgd"]{
                let mut m=if patch==0{Recurrent::new(kind,42)}else{Recurrent::c009(kind,patch,42)};
                let mut a=adam::Adam::new(m.parameters(),0.001);
                let name=format!("{label}-{patch}-{mode}");
                row(&format!("{name}-parameters"),&[m.parameters() as f64]);
                for step in 0..5{
                    row(&format!("{name}-pred-{step}"),&m.predict(&x));
                    if step==4{break}
                    let y=[if step==1{100.}else{0.1};24];
                    let (loss,clip)=if mode=="adam"{m.adam_step(&x,&y,&mut a)}else{m.train_step(&x,&y,0.005)};
                    row(&format!("{name}-loss-{step}"),&[loss,if clip{1.}else{0.}]);
                }
            }
        }
    }
}
