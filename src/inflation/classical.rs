//! Deterministic classical inflation reference forecasts.
//! Input slots newest first: index 0 is origin month - 2.
//! Calendar gaps are retained as None. No fitting or file I/O.
pub const RECIPES: [&str; 12] = [
    "zero", "fixed_0p2", "latest", "seasonal",
    "mean3", "mean6", "mean12", "median3", "median6", "median12",
    "trimmed12", "drift12",
];

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Prediction {
    pub value: f64,
    pub fallback: bool,
}

fn average(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n/2] } else { (v[n/2-1] + v[n/2])/2.0 }
}
fn window(history: &[Option<f64>], n: usize) -> Vec<f64> {
    history.iter().take(n).filter_map(|v| *v).collect()
}

/// h=1 predicts origin month, h=24 predicts origin month + 23.
/// History must contain at least one finite observation in the first 12 slots.
/// For seasonal matching a longer same-vintage calendar history may be passed.
pub fn references(history: &[Option<f64>], h: usize) -> Option<Vec<Prediction>> {
    if ![1,3,6,12,24].contains(&h) || history.len() < 12 ||
        history.iter().flatten().any(|x| !x.is_finite()) { return None; }
    let (first, latest) = history.iter().take(12).enumerate()
        .find_map(|(i,x)| x.map(|v|(i,v)))?;
    let ok = |value| Prediction { value, fallback: false };
    let fb = || Prediction { value: latest, fallback: true };
    let mut result = vec![ok(0.0), ok(0.2), ok(latest)];
    // Target relative to history[0] is h+1 months in the future.
    // A seasonal predecessor satisfies (h+1+i) % 12 == 0.
    let seasonal = history.iter().enumerate()
        .filter(|(i,_)| (h+1+i)%12==0)
        .find_map(|(_,v)| *v);
    result.push(seasonal.map(ok).unwrap_or_else(fb));
    for n in [3,6,12] {
        let v = window(history,n);
        result.push(if v.is_empty(){fb()}else{ok(average(&v))});
    }
    for n in [3,6,12] {
        let v = window(history,n);
        result.push(if v.is_empty(){fb()}else{ok(median(v))});
    }
    let mut v = window(history,12);
    v.sort_by(f64::total_cmp);
    // Trim floor(10% of valid values) per tail.
    let trim = v.len()/10;
    result.push(ok(average(&v[trim..v.len()-trim])));
    let last = history.iter().take(12).enumerate().rev()
        .find_map(|(i,x)|x.map(|v|(i,v))).unwrap();
    result.push(if last.0==first {fb()} else {
        let slope=(latest-last.1)/(last.0-first) as f64;
        ok(latest+slope*(h+1+first) as f64)
    });
    assert_eq!(result.len(), RECIPES.len());
    if result.iter().any(|p|!p.value.is_finite()) { return None; }
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn constant_series() {
        let hist=vec![Some(0.3);36];
        for h in [1,3,6,12,24] {
            let r=references(&hist,h).unwrap();
            for p in &r[2..] { assert!((p.value-0.3).abs()<1e-12 && !p.fallback); }
        }
    }
    #[test]
    fn calendar_alignment_and_drift() {
        let hist=(0..36).map(|i|Some(1.0-i as f64*0.1)).collect::<Vec<_>>();
        let r=references(&hist,1).unwrap();
        assert!((r[3].value-hist[10].unwrap()).abs()<1e-12);
        assert!((r[11].value-1.2).abs()<1e-12);
        let r=references(&hist,24).unwrap();
        assert!((r[3].value-hist[11].unwrap()).abs()<1e-12);
        assert!((r[11].value-3.5).abs()<1e-12);
    }
    #[test]
    fn missing_slots_no_backfill() {
        let mut hist=vec![None;36];hist[5]=Some(0.4);hist[13]=Some(99.0);
        let r=references(&hist,1).unwrap();
        assert_eq!(r[2],Prediction{value:0.4,fallback:false});
        assert_eq!(r[4],Prediction{value:0.4,fallback:true});
        assert_eq!(r[5],Prediction{value:0.4,fallback:false});
        assert_eq!(r[11],Prediction{value:0.4,fallback:true});
    }
    #[test]
    fn reject_invalid() {
        assert!(references(&[None;12],1).is_none());
        assert!(references(&[Some(f64::NAN);12],1).is_none());
        assert!(references(&[Some(1.0);12],2).is_none());
        assert!(references(&[Some(1.0);11],1).is_none());
    }
}
