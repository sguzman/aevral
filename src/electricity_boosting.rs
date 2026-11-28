//! C021 native boosting, adapted from the tested upstream adapters without
//! changing existing weather recipes. One scalar residual model per lead.
use crate::electricity_fit::{Row,Recipe};
use std::{ffi::{c_char,c_int,c_void,CStr,CString},io::{BufWriter,Write},path::Path,process::Command,time::Instant};
const D:usize=176;
const GUARD:f64=2700.;
type Handle=*mut c_void;

#[link(name="dl")]
extern "C"{fn dlopen(name:*const c_char,flags:c_int)->Handle;fn dlsym(h:Handle,name:*const c_char)->Handle;fn dlclose(h:Handle)->c_int;}
struct Library(Handle);
impl Library{
    fn open(path:&str)->Result<Self,String>{let p=CString::new(path).map_err(|e|e.to_string())?;let h=unsafe{dlopen(p.as_ptr(),2)};if h.is_null(){Err("cannot load pinned XGBoost library".into())}else{Ok(Self(h))}}
    fn sym<T:Copy>(&self,name:&str)->Result<T,String>{let n=CString::new(name).unwrap();let p=unsafe{dlsym(self.0,n.as_ptr())};if p.is_null(){return Err(format!("missing XGBoost symbol {name}"))}assert_eq!(std::mem::size_of::<T>(),std::mem::size_of::<Handle>());Ok(unsafe{std::mem::transmute_copy(&p)})}
}
impl Drop for Library{fn drop(&mut self){unsafe{dlclose(self.0);}}}
struct Owned{h:Handle,free:unsafe extern "C" fn(Handle)->c_int}
impl Drop for Owned{fn drop(&mut self){unsafe{(self.free)(self.h);}}}
struct Xgb{lib:Library}
impl Xgb{
    fn new()->Result<Self,String>{let lib=Library::open(&std::env::var("AEVRAL_XGBOOST_LIB").map_err(|_|"use locked boosting shell")?)?;let ver:unsafe extern "C" fn(*mut c_int,*mut c_int,*mut c_int)=lib.sym("XGBoostVersion")?;let(mut a,mut b,mut c)=(0,0,0);unsafe{ver(&mut a,&mut b,&mut c)}if(a,b,c)!=(3,0,5){return Err(format!("wrong XGBoost version {a}.{b}.{c}"))}Ok(Self{lib})}
    fn check(&self,code:c_int)->Result<(),String>{if code==0{return Ok(())}let f:unsafe extern "C" fn()->*const c_char=self.lib.sym("XGBGetLastError")?;let p=unsafe{f()};Err(if p.is_null(){"unknown XGBoost error".into()}else{unsafe{CStr::from_ptr(p)}.to_string_lossy().into_owned()})}
    fn matrix(&self,x:&[[f64;D]])->Result<Owned,String>{
        let create:unsafe extern "C" fn(*const f32,u64,u64,f32,*mut Handle,c_int)->c_int=self.lib.sym("XGDMatrixCreateFromMat_omp")?;
        let free=self.lib.sym("XGDMatrixFree")?;let vals:Vec<f32>=x.iter().flat_map(|r|r.iter().map(|v|*v as f32)).collect();let mut h=std::ptr::null_mut();
        self.check(unsafe{create(vals.as_ptr(),x.len()as u64,D as u64,f32::NAN,&mut h,1)})?;Ok(Owned{h,free})
    }
    fn fit(&self,train:&Owned,eval:&Owned,y:&[f64],n_eval:usize,rounds:usize,seed:u64,now:Instant,model_path:&Path)->Result<(Vec<f64>,usize,usize),String>{
        let info:unsafe extern "C" fn(Handle,*const c_char,*const f32,u64)->c_int=self.lib.sym("XGDMatrixSetFloatInfo")?;
        let yy:Vec<f32>=y.iter().map(|v|*v as f32).collect();self.check(unsafe{info(train.h,b"label\0".as_ptr().cast(),yy.as_ptr(),yy.len()as u64)})?;
        let create:unsafe extern "C" fn(*const Handle,u64,*mut Handle)->c_int=self.lib.sym("XGBoosterCreate")?;
        let free=self.lib.sym("XGBoosterFree")?;let mut h=std::ptr::null_mut();
        self.check(unsafe{create(&train.h,1,&mut h)})?;let model=Owned{h,free};
        let set:unsafe extern "C" fn(Handle,*const c_char,*const c_char)->c_int=self.lib.sym("XGBoosterSetParam")?;
        let seed=seed.to_string();
        for(k,v)in [("objective","reg:squarederror"),("booster","gbtree"),("tree_method","hist"),("device","cpu"),("max_depth","4"),("eta","0.05"),("subsample","1"),("colsample_bytree","1"),("nthread","1"),("seed",&seed),("verbosity","0")]{
            let k=CString::new(k).unwrap();let v=CString::new(v).unwrap();self.check(unsafe{set(model.h,k.as_ptr(),v.as_ptr())})?;
        }
        let update:unsafe extern "C" fn(Handle,c_int,Handle)->c_int=self.lib.sym("XGBoosterUpdateOneIter")?;
        for i in 0..rounds{guard(now)?;self.check(unsafe{update(model.h,i as c_int,train.h)})?}
        let predict:unsafe extern "C" fn(Handle,Handle,*const c_char,*mut *const u64,*mut u64,*mut *const f32)->c_int=self.lib.sym("XGBoosterPredictFromDMatrix")?;
        let json=CString::new(r#"{"type":0,"training":false,"iteration_begin":0,"iteration_end":0,"strict_shape":true}"#).unwrap();
        let(mut shape,mut dim,mut out)=(std::ptr::null(),0,std::ptr::null());
        self.check(unsafe{predict(model.h,eval.h,json.as_ptr(),&mut shape,&mut dim,&mut out)})?;
        if dim!=2||shape.is_null()||out.is_null(){return Err("unexpected XGBoost prediction shape".into())}
        let sh=unsafe{std::slice::from_raw_parts(shape,2)};if sh!=[n_eval as u64,1]{return Err(format!("unexpected XGBoost shape {sh:?}"))}
        let values=unsafe{std::slice::from_raw_parts(out,n_eval)}.iter().map(|v|*v as f64).collect();
        let dump:unsafe extern "C" fn(Handle,*const c_char,c_int,*const c_char,*mut u64,*mut *const *const c_char)->c_int=self.lib.sym("XGBoosterDumpModelEx")?;
        let(mut len,mut arr)=(0,std::ptr::null());self.check(unsafe{dump(model.h,b"\0".as_ptr().cast(),0,b"text\0".as_ptr().cast(),&mut len,&mut arr)})?;
        if len==0||arr.is_null(){return Err("empty XGBoost model dump".into())}
        let leaves=unsafe{std::slice::from_raw_parts(arr,len as usize)}.iter().map(|&p|unsafe{CStr::from_ptr(p)}.to_string_lossy().matches("leaf=").count()).sum();
        let save:unsafe extern "C" fn(Handle,*const c_char)->c_int=self.lib.sym("XGBoosterSaveModel")?;
        let path=CString::new(model_path.to_str().ok_or("non-UTF8 model path")?).map_err(|e|e.to_string())?;
        self.check(unsafe{save(model.h,path.as_ptr())})?;
        Ok((values,len as usize,leaves))
    }
}
fn guard(now:Instant)->Result<(),String>{if now.elapsed().as_secs_f64()>=GUARD{Err("fit elapsed guard".into())}else{Ok(())}}
fn command(bin:&str,args:&[String],dir:&Path,now:Instant)->Result<(),String>{
    guard(now)?;let seconds=(GUARD-now.elapsed().as_secs_f64()).floor().max(1.)as u64;
    let o=Command::new("timeout").arg(seconds.to_string()).arg(bin).args(args).current_dir(dir).output().map_err(|e|e.to_string())?;
    if o.status.code()==Some(124){return Err("fit elapsed guard".into())}
    if !o.status.success(){let s=String::from_utf8_lossy(&o.stderr);let t=String::from_utf8_lossy(&o.stdout);return Err(format!("backend command failed {}: {} {}",o.status,s.chars().take(3000).collect::<String>(),t.chars().take(3000).collect::<String>()))}Ok(())
}

fn write_rows(path:&Path,x:&[[f64;D]],y:Option<&[f64]>)->Result<(),String>{
    let mut w=BufWriter::new(std::fs::File::create(path).map_err(|e|e.to_string())?);
    for(i,r)in x.iter().enumerate(){if let Some(y)=y{write!(w,"{}\t",y[i]).map_err(|e|e.to_string())?}for(j,v)in r.iter().enumerate(){if j>0{write!(w,"\t").map_err(|e|e.to_string())?}write!(w,"{v}").map_err(|e|e.to_string())?}writeln!(w).map_err(|e|e.to_string())?}w.flush().map_err(|e|e.to_string())
}
fn parse_predictions(s:&str,n:usize,header:bool)->Result<Vec<f64>,String>{
    let mut lines=s.lines();
    let mut sample_column=None;let mut pred_column=0;let mut width=1;
    if header{
        let first=lines.next().ok_or("missing CatBoost prediction header")?;
        let fields:Vec<_>=first.trim_end_matches('\r').split('\t').collect();
        width=fields.len();
        let pred:Vec<_>=fields.iter().enumerate().filter(|(_,v)|**v=="RawFormulaVal").map(|(i,_)|i).collect();
        let sample:Vec<_>=fields.iter().enumerate().filter(|(_,v)|**v=="SampleId").map(|(i,_)|i).collect();
        if width!=2||pred.len()!=1||sample.len()!=1{return Err(format!("unexpected CatBoost prediction header: {first:?}"))}
        pred_column=pred[0];sample_column=Some(sample[0]);
    }
    let mut v=Vec::with_capacity(n);
    for (i,line) in lines.enumerate(){
        let fields:Vec<_>=line.split('\t').collect();
        if fields.len()!=width{return Err(format!("prediction width mismatch at row {i}"))}
        if let Some(c)=sample_column{if fields[c].trim().parse::<usize>().ok()!=Some(i){return Err(format!("prediction row identity mismatch at row {i}"))}}
        let p=fields[pred_column].trim().parse::<f64>().map_err(|_|"invalid prediction".to_string())?;
        if !p.is_finite(){return Err("nonfinite prediction".into())}v.push(p)
    }
    if v.len()!=n{return Err("prediction count mismatch".into())}Ok(v)
}
fn read_predictions(path:&Path,n:usize,header:bool)->Result<Vec<f64>,String>{
    let s=std::fs::read_to_string(path).map_err(|e|e.to_string())?;parse_predictions(&s,n,header)
}

fn cli_fit(id:&str,x:&[[f64;D]],y:&[f64],eval:&[[f64;D]],dir:&Path,now:Instant)->Result<(Vec<f64>,usize,usize),String>{
    write_rows(&dir.join("train.tsv"),x,Some(y))?;
    write_rows(&dir.join("eval.tsv"),eval,None)?;
    if id=="T02"{
        if std::env::var("AEVRAL_LIGHTGBM_VERSION").as_deref()!=Ok("4.6.0"){return Err("use pinned LightGBM 4.6.0 boosting shell".into())}
        let bin=std::env::var("AEVRAL_LIGHTGBM").map_err(|_|"use locked boosting shell")?;
        command(&bin,&["task=train","data=train.tsv","output_model=model.txt","objective=regression","boosting=gbdt","num_iterations=100","num_leaves=15","max_depth=4","learning_rate=0.05","num_threads=1","seed=42","deterministic=true","force_col_wise=true","verbosity=-1"].map(String::from),dir,now)?;
        command(&bin,&["task=predict","data=eval.tsv","input_model=model.txt","output_result=pred.txt","num_threads=1","verbosity=-1"].map(String::from),dir,now)?;
        let s=std::fs::read_to_string(dir.join("model.txt")).map_err(|e|e.to_string())?;
        let counts=s.lines().filter_map(|l|l.strip_prefix("num_leaves=")).map(|v|v.parse::<usize>().map_err(|_|"invalid LightGBM leaf count".to_string())).collect::<Result<Vec<_>,_>>()?;
        if !s.lines().any(|l|l=="max_feature_idx=175")||counts.is_empty()||counts.len()>100||counts.iter().any(|&n|n==0||n>15){return Err("invalid LightGBM model".into())}
        Ok((read_predictions(&dir.join("pred.txt"),eval.len(),false)?,counts.len(),counts.iter().sum()))
    }else{
        let bin=std::env::var("AEVRAL_CATBOOST").map_err(|_|"use locked boosting shell")?;
        // The immutable flake lock supplies the backend; CI records its version.
        if !bin.starts_with("/nix/store/"){return Err("use locked CatBoost boosting shell".into())}
        let mut cd=String::from("0\tLabel\n");for i in 0..D{cd.push_str(&format!("{}\tNum\n",i+1))}
        std::fs::write(dir.join("train.cd"),cd).map_err(|e|e.to_string())?;
        let cd=(0..D).map(|i|format!("{i}\tNum\n")).collect::<String>();std::fs::write(dir.join("eval.cd"),cd).map_err(|e|e.to_string())?;
        command(&bin,&["fit","--learn-set","train.tsv","--column-description","train.cd","--loss-function","RMSE","--iterations","100","--depth","4","--learning-rate","0.05","--grow-policy","SymmetricTree","--task-type","CPU","--thread-count","1","--random-seed","42","--logging-level","Silent","--model-file","model.json","--model-format","json"].map(String::from),dir,now)?;
        command(&bin,&["calc","--input-path","eval.tsv","--column-description","eval.cd","--model-file","model.json","--model-format","json","--output-path","pred.txt","--output-columns","SampleId,RawFormulaVal","--prediction-type","RawFormulaVal","--thread-count","1"].map(String::from),dir,now)?;
        let s=std::fs::read_to_string(dir.join("model.json")).map_err(|e|e.to_string())?;
        let counts:Vec<usize>=s.split("\"leaf_values\"").skip(1).map(|p|{let a=p.split_once('[').ok_or("invalid CatBoost leaf array")?.1.split_once(']').ok_or("invalid CatBoost leaf array")?.0;Ok::<usize,String>(a.split(',').filter(|v|!v.trim().is_empty()).count())}).collect::<Result<_,_>>()?;
        if counts.is_empty()||counts.len()>100||counts.iter().any(|&n|n==0||n>16){return Err("invalid CatBoost model".into())}
        Ok((read_predictions(&dir.join("pred.txt"),eval.len(),true)?,counts.len(),counts.iter().sum()))
    }
}
pub struct BoostResult{pub predictions:Vec<[f64;24]>,pub trees:usize,pub leaves:usize,pub bytes:u64}
pub fn fit(r:Recipe,rows:&[Row],eval:&[Vec<f64>],out:&Path,now:Instant)->Result<BoostResult,String>{
    if !["T01","T02","T03"].contains(&r.id)||r.width!=D||!r.residual||rows.is_empty()||eval.is_empty(){return Err("invalid C021 boosting recipe or data".into())}
    let convert=|x:&[f64]|->Result<[f64;D],String>{if x.iter().any(|v|!v.is_finite()){return Err("nonfinite tree input".into())}x.try_into().map_err(|_|"tree input shape".into())};
    let x=rows.iter().map(|r|convert(&r.x)).collect::<Result<Vec<_>,_>>()?;
    let e=eval.iter().map(|r|convert(r)).collect::<Result<Vec<_>,_>>()?;
    let modeldir=out.join("models");std::fs::create_dir_all(&modeldir).map_err(|e|e.to_string())?;
    let scratch=out.join("scratch");std::fs::create_dir_all(&scratch).map_err(|e|e.to_string())?;
    let xgb=if r.id=="T01"{Some(Xgb::new()?)}else{None};
    let matrices=if let Some(xgb)=&xgb{Some((xgb.matrix(&x)?,xgb.matrix(&e)?))}else{None};
    let mut result=BoostResult{predictions:vec![[0.;24];e.len()],trees:0,leaves:0,bytes:0};
    let mut log=BufWriter::new(std::fs::File::create(out.join("tree-counts.csv")).map_err(|e|e.to_string())?);
    writeln!(log,"lead,trees,leaves,model_bytes,seconds").map_err(|e|e.to_string())?;
    for h in 0..24{
        guard(now)?;let timer=Instant::now();
        let y=rows.iter().map(|r|r.y[h]).collect::<Vec<_>>();
        let ext=if r.id=="T02"{"txt"}else{"json"};
        let model=modeldir.join(format!("lead-{:02}.{ext}",h+1));
        let (v,trees,leaves)=if let(Some(xgb),Some((tr,ev)))=(&xgb,&matrices){xgb.fit(tr,ev,&y,e.len(),100,42,now,&model)?}
        else{let result=cli_fit(r.id,&x,&y,&e,&scratch,now)?;std::fs::rename(scratch.join(format!("model.{ext}")),&model).map_err(|e|e.to_string())?;result};
        if v.len()!=e.len()||v.iter().any(|p|!p.is_finite())||trees==0||trees>100||leaves<trees{return Err("invalid tree predictions/counts".into())}
        for(i,p)in v.into_iter().enumerate(){result.predictions[i][h]=p;}
        let bytes=std::fs::metadata(&model).map_err(|e|e.to_string())?.len();if bytes==0{return Err("empty model file".into())}
        result.trees+=trees;result.leaves+=leaves;result.bytes+=bytes;
        writeln!(log,"{},{trees},{leaves},{bytes},{:.6}",h+1,timer.elapsed().as_secs_f64()).map_err(|e|e.to_string())?;log.flush().map_err(|e|e.to_string())?;
        println!("tree-lead,{},{},{trees},{leaves},{bytes},{:.6}",r.id,h+1,timer.elapsed().as_secs_f64());
    }
    std::fs::remove_dir_all(&scratch).map_err(|e|e.to_string())?;
    Ok(result)
}
/// Inference from the persisted CatBoost JSONs; no fitting, no target data.
pub fn predict_catboost(eval:&[Vec<f64>],modeldir:&Path,scratch:&Path,now:Instant)->Result<Vec<[f64;24]>,String>{
    if eval.is_empty(){return Err("empty CatBoost query".into())}
    let bin=std::env::var("AEVRAL_CATBOOST").map_err(|_|"use locked boosting shell")?;
    if !bin.starts_with("/nix/store/"){return Err("use locked CatBoost boosting shell".into())}
    let x=eval.iter().map(|r|{if r.iter().any(|v|!v.is_finite()){return Err("nonfinite input".to_string())}<[f64;D]>::try_from(r.as_slice()).map_err(|_|"input shape".to_string())}).collect::<Result<Vec<_>,_>>()?;
    std::fs::create_dir(scratch).map_err(|e|e.to_string())?;
    let result=(||{
      write_rows(&scratch.join("eval.tsv"),&x,None)?;
      std::fs::write(scratch.join("eval.cd"),(0..D).map(|i|format!("{i}\tNum\n")).collect::<String>()).map_err(|e|e.to_string())?;
      let mut out=vec![[0.;24];x.len()];
      for h in 0..24{
        let model=modeldir.join(format!("lead-{:02}.json",h+1)).canonicalize().map_err(|e|e.to_string())?;
        let path=model.to_str().ok_or("invalid model path")?;
        command(&bin,&["calc","--input-path","eval.tsv","--column-description","eval.cd","--model-file",path,"--model-format","json","--output-path","pred.txt","--output-columns","SampleId,RawFormulaVal","--prediction-type","RawFormulaVal","--thread-count","1"].map(String::from),scratch,now)?;
        for(i,p)in read_predictions(&scratch.join("pred.txt"),x.len(),true)?.into_iter().enumerate(){out[i][h]=p;}
      }
      Ok(out)
    })();
    let cleanup=std::fs::remove_dir_all(scratch);
    match result{Err(e)=>Err(e),Ok(out)=>{cleanup.map_err(|e|e.to_string())?;Ok(out)}}
}

#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn prediction_parsing(){assert_eq!(parse_predictions("SampleId\tRawFormulaVal\n0\t1.5\n1\t-2\n",2,true).unwrap(),vec![1.5,-2.]);assert!(parse_predictions("SampleId\tRawFormulaVal\n1\t1.5\n",1,true).is_err());assert!(parse_predictions("NaN\n",1,false).is_err());}
}
