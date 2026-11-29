// Temporary CPU reference only; compile standalone against frozen source.
#[path="../src/adam.rs"] mod adam;
#[path="../src/dense.rs"] mod dense;
use dense::Dense;
fn row(label:&str,v:&[f64]) {print!("{}",label);for x in v {print!(" {:.17e}",x);}println!();}
fn main(){
    let x=[0.2,-0.7];let y=[0.3,-0.4];
    for (name,dims) in [("linear",vec![2,2]),("deep",vec![2,3,2,2])]{
        let mut m=Dense::new(&dims,42);
        let mut a=adam::Adam::new(m.parameters(),0.001);
        for i in 0..=10{
            row(&format!("{}-adam-{}",name,i),&m.predict(&x));
            if i<10{row(&format!("{}-loss-{}",name,i),&[m.adam_step(&x,&y,&mut a).0]);}
        }
        let mut m=Dense::new(&dims,42);
        for i in 0..=10{
            row(&format!("{}-sgd-{}",name,i),&m.predict(&x));
            if i<10{row(&format!("{}-sgdloss-{}",name,i),&[m.train_step(&x,&y,0.005)]);}
        }
    }
}
