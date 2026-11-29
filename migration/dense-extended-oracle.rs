#[path="../src/adam.rs"] mod adam;
#[path="../src/dense.rs"] mod dense;
use dense::Dense;
fn row(label:&str,v:&[f64]) {print!("{}",label);for x in v {print!(" {:.17e}",x);}println!();}
fn main(){
    let dir=std::env::args().nth(1).unwrap();
    let x=[0.2,-0.7];let y=[0.3,-0.4];let x2=[-0.1,0.9];let y2=[0.5,0.1];
    let rows=[(&x[..],&y[..]),(&x2[..],&y2[..])];
    let masks=[vec![0.,2.,2.],vec![2.,0.,2.]];
    let mut m=Dense::new(&[2,3,2],42);let mut a=adam::Adam::new(m.parameters(),0.001);
    for i in 0..8{
        if i==4{a.set_lr(0.0003);}
        let loss=m.optimization_batch(&rows,&mut a,0.0001,Some(&masks));
        row(&format!("loss-{}",i),&[loss]);row(&format!("pred-{}",i),&m.predict(&x));
    }
    let bytes=m.to_bytes().unwrap();std::fs::write(format!("{}/rust-model.bin",dir),&bytes).unwrap();
    let reload=Dense::from_bytes(&bytes,&[2,3,2]).unwrap();row("reload",&reload.predict(&x));
    let lisp=Dense::from_bytes(&std::fs::read(format!("{}/lisp-initial.bin",dir)).unwrap(),&[2,3,2]).unwrap();
    assert_eq!(lisp.to_bytes().unwrap(),Dense::new(&[2,3,2],42).to_bytes().unwrap());
}
