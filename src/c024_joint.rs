//! C024 P08 deterministic rank dependence primitives.
pub const H:usize=24;
pub const N:usize=99;
pub type Vector=[f64;H];
pub type Ranks=[[usize;N];H];
pub type Matrix=[[f64;H];H];
pub struct Rng(pub u64);
impl Rng{
 pub fn next(&mut self)->u64{self.0=self.0.wrapping_add(0x9e3779b97f4a7c15);let mut z=self.0;z=(z^(z>>30)).wrapping_mul(0xbf58476d1ce4e5b9);z=(z^(z>>27)).wrapping_mul(0x94d049bb133111eb);z^(z>>31)}
 pub fn index(&mut self,n:usize)->usize{assert!(n>0);let n=n as u64;let threshold=n.wrapping_neg()%n;loop{let x=self.next();if x>=threshold{return (x%n)as usize}}}
 pub fn normal(&mut self)->f64{let u=((self.next()>>11)as f64+0.5)/9007199254740992.;let v=((self.next()>>11)as f64+0.5)/9007199254740992.;(-2.*u.ln()).sqrt()*(std::f64::consts::TAU*v).cos()}
}
pub fn seed(site:usize,year:u64,origin:i64,method:u64,lead:usize)->u64{
 let mut r=Rng(42);for x in [site as u64,year,origin as u64,method,lead as u64]{r.0^=x;r.0=r.next();}r.0
}
pub fn independent(site:usize,year:u64,origin:i64)->Ranks{
 std::array::from_fn(|h|{let mut r=Rng(seed(site,year,origin,1,h));let mut p=std::array::from_fn(|i|i);for j in (1..N).rev(){p.swap(j,r.index(j+1));}p})
}
pub fn rank_paths(v:&[Vector;N])->Result<Ranks,String>{
 if v.iter().flatten().any(|x|!x.is_finite()){return Err("nonfinite rank input".into())}
 Ok(std::array::from_fn(|h|{let mut order:[usize;N]=std::array::from_fn(|i|i);order.sort_unstable_by(|&a,&b|v[a][h].partial_cmp(&v[b][h]).unwrap().then(a.cmp(&b)));let mut p=[0;N];for (rank,i)in order.into_iter().enumerate(){p[i]=rank;}p}))
}
pub fn historical(library:&[Vector],rng:&mut Rng)->Result<Ranks,String>{
 if library.len()<N{return Err("insufficient history".into())}
 let mut ids:Vec<_>=(0..library.len()).collect();for i in 0..N{let j=i+rng.index(ids.len()-i);ids.swap(i,j);}
 rank_paths(&std::array::from_fn(|i|library[ids[i]]))
}
pub fn gaussian_fit(v:&[Vector])->Result<(Matrix,Matrix),String>{
 if v.len()<N||v.iter().flatten().any(|x|!x.is_finite()){return Err("invalid residual library".into())}
 let n=v.len();let mut z:Vec<Vec<f64>>=Vec::with_capacity(H);
 for h in 0..H{let mut ids:Vec<_>=(0..n).collect();ids.sort_unstable_by(|&a,&b|v[a][h].partial_cmp(&v[b][h]).unwrap().then(a.cmp(&b)));
 let mut ranks=vec![0.;n];let mut i=0;while i<n{let mut j=i+1;while j<n&&v[ids[j]][h]==v[ids[i]][h]{j+=1;}let rank=(i+j-1)as f64/2.;for &k in &ids[i..j]{ranks[k]=rank;}i=j;}
 let mean=(n-1)as f64/2.;for x in &mut ranks{*x-=mean;}let norm=ranks.iter().map(|x|x*x).sum::<f64>().sqrt();if norm>0.{for x in &mut ranks{*x/=norm;}}z.push(ranks);}
 let r:Matrix=std::array::from_fn(|i|std::array::from_fn(|j|if i==j{1.}else{0.9*z[i].iter().zip(&z[j]).map(|(a,b)|a*b).sum::<f64>()}));
 let l=cholesky(&r)?;Ok((r,l))
}
pub fn cholesky(r:&Matrix)->Result<Matrix,String>{
 let mut l=[[0.;H];H];for i in 0..H{for j in 0..=i{let s=r[i][j]-(0..j).map(|k|l[i][k]*l[j][k]).sum::<f64>();if !s.is_finite()||i==j&&s<=0.{return Err("nonpositive covariance".into())}l[i][j]=if i==j{s.sqrt()}else{s/l[j][j]};}}Ok(l)
}
pub fn gaussian(l:&Matrix,rng:&mut Rng)->Result<Ranks,String>{
 let v=std::array::from_fn(|_|{let z:Vector=std::array::from_fn(|_|rng.normal());std::array::from_fn(|i|(0..=i).map(|j|l[i][j]*z[j]).sum())});rank_paths(&v)
}
pub fn paths(s:&[[f64;N];H],r:&Ranks)->Result<[Vector;N],String>{
 for h in 0..H{let mut seen=[false;N];for &k in &r[h]{if k>=N||seen[k]{return Err("invalid permutation".into())}seen[k]=true;}if s[h].iter().any(|x|!x.is_finite())||s[h].windows(2).any(|w|w[0]>w[1]){return Err("invalid marginal".into())}}
 Ok(std::array::from_fn(|i|std::array::from_fn(|h|s[h][r[h][i]])))
}
#[cfg(test)]mod tests{
 use super::*;
 #[test]fn rng_reference(){assert_eq!(Rng(0).next(),0xe220a8397b1dcdaf);}
 #[test]fn tied_ranks(){let p=rank_paths(&[[0.;H];N]).unwrap();assert_eq!(p,[[0;N];H].map(|_|std::array::from_fn(|i|i)));}
 #[test]fn exact_marginals(){let s=std::array::from_fn(|h|std::array::from_fn(|i|h as f64+i as f64/16.));let r=independent(0,2025,60);assert_eq!(r,independent(0,2025,60));let p=paths(&s,&r).unwrap();for h in 0..H{let mut v=p.map(|x|x[h]);v.sort_by(f64::total_cmp);assert_eq!(v.map(f64::to_bits),s[h].map(f64::to_bits));}let mut bad=r;bad[0][0]=bad[0][1];assert!(paths(&s,&bad).is_err());}
 #[test]fn covariance(){let v:Vec<Vector>=(0..N).map(|i|std::array::from_fn(|h|if h==2{0.}else if h==1{-(i as f64)}else{i as f64})).collect();let(r,l)=gaussian_fit(&v).unwrap();assert!((r[0][1]+0.9).abs()<1e-12);assert_eq!(r[0][2],0.);for i in 0..H{for j in 0..H{assert!(((0..H).map(|k|l[i][k]*l[j][k]).sum::<f64>()-r[i][j]).abs()<1e-12);}}assert!(paths(&[[0.;N];H],&gaussian(&l,&mut Rng(42)).unwrap()).is_ok());}
 #[test]fn historical_bounds(){assert!(historical(&[[0.;H];98],&mut Rng(42)).is_err());assert!(paths(&[[0.;N];H],&historical(&[[0.;H];N],&mut Rng(42)).unwrap()).is_ok());}
}

pub type AnalogFeatures=[f64;52];
/// Prior issued forecasts only; the residual vectors are used only after neighbor selection.
pub struct AnalogLibrary{origins:Vec<i64>,features:Vec<AnalogFeatures>,residuals:Vec<Vector>,mean:[f64;48],sd:[f64;48]}
impl AnalogLibrary{
 pub fn new(origins:Vec<i64>,raw:Vec<AnalogFeatures>,residuals:Vec<Vector>,cutoff:i64)->Result<Self,String>{
 let n=origins.len();if n<N||raw.len()!=n||residuals.len()!=n||origins.windows(2).any(|w|w[0]>=w[1])||origins.iter().any(|&t|t<0||t%60!=0||t.checked_add(1440).map_or(true,|end|end>=cutoff))||raw.iter().flatten().chain(residuals.iter().flatten()).any(|x|!x.is_finite()){return Err("invalid analog library".into())}
 let mean=std::array::from_fn(|h|raw.iter().map(|x|x[h]).sum::<f64>()/n as f64);
 let sd=std::array::from_fn(|h|{let v=(raw.iter().map(|x|(x[h]-mean[h]).powi(2)).sum::<f64>()/n as f64).sqrt();if v==0.{1.}else{v}});
 if mean.iter().chain(sd.iter()).any(|x|!x.is_finite()){return Err("invalid analog moments".into())}
 let features=raw.iter().map(|v|Self::normalize(v,&mean,&sd)).collect();
 Ok(Self{origins,features,residuals,mean,sd})
 }
 fn normalize(x:&AnalogFeatures,mean:&[f64;48],sd:&[f64;48])->AnalogFeatures{
 std::array::from_fn(|h|if h<48{(x[h]-mean[h])/sd[h]}else{x[h]})
 }
 pub fn moments(&self)->(&[f64;48],&[f64;48]){(&self.mean,&self.sd)}
 pub fn neighbors(&self,query:&AnalogFeatures)->Result<[usize;N],String>{
 if query.iter().any(|x|!x.is_finite()){return Err("nonfinite issued analog query".into())}
 let q=Self::normalize(query,&self.mean,&self.sd);
 // A sorted fixed-size best list; exact early abandonment of nonnegative sums.
 // Iterate chronologically, so equal distances keep the earlier origin.
 let mut best:Vec<(f64,usize)>=Vec::with_capacity(N+1);
 for (i,v) in self.features.iter().enumerate(){
 let mut d=0.;let limit=if best.len()==N{best[N-1].0}else{f64::INFINITY};
 for h in 0..52{let e=q[h]-v[h];d+=if h<48{e*e/24.}else{e*e};if d>limit{break;}}
 if !d.is_finite(){return Err("nonfinite analog distance".into())}
 if best.len()==N&&d>=limit{continue;}
 let pos=best.partition_point(|&(a,j)|a<d||a==d&&self.origins[j]<self.origins[i]);
 best.insert(pos,(d,i));if best.len()>N{best.pop();}
 }
 if best.len()!=N{return Err("incomplete analog search".into())}
 Ok(std::array::from_fn(|i|best[i].1))
 }
 pub fn ranks(&self,query:&AnalogFeatures)->Result<Ranks,String>{let ids=self.neighbors(query)?;rank_paths(&std::array::from_fn(|i|self.residuals[ids[i]]))}
}
#[cfg(test)]mod analog_tests{
 use super::*;
 #[test]fn exhaustive_and_ties(){
 let n=137;let times:Vec<_>=(0..n).map(|i|60*i as i64).collect();
 let raw:Vec<AnalogFeatures>=(0..n).map(|i|std::array::from_fn(|h|if h<48{((i*17+h*13)%31)as f64}else{0.})).collect();
 let lib=AnalogLibrary::new(times.clone(),raw.clone(),vec![[0.;H];n],20000).unwrap();
 let query=raw[110];let q=AnalogLibrary::normalize(&query,&lib.mean,&lib.sd);
 let mut expected:Vec<_>=(0..n).collect();let dist=|i:usize|lib.features[i].iter().zip(q).enumerate().map(|(h,(&x,y))|if h<48{(x-y).powi(2)/24.}else{(x-y).powi(2)}).sum::<f64>();
 expected.sort_by(|&a,&b|dist(a).total_cmp(&dist(b)).then(a.cmp(&b)));assert_eq!(&lib.neighbors(&query).unwrap()[..],&expected[..N]);
 let tied=AnalogLibrary::new(times.clone(),vec![[0.;52];n],vec![[0.;H];n],20000).unwrap();assert_eq!(tied.neighbors(&[0.;52]).unwrap(),std::array::from_fn(|i|i));
 assert!(AnalogLibrary::new(times,raw,vec![[0.;H];n],1440).is_err());
 }
}
