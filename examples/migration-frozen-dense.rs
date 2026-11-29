// Migration-only oracle. No fitting, no new observations, no market evaluation.
use aevral::{dense::Dense,features::tournament::{artifact::Artifact,station::{StationBins,ConflictPolicy}},weather};
use std::path::{Path,PathBuf};
fn main(){
    let args:Vec<_>=std::env::args().collect();
    let a=Artifact::load(Path::new(&args[1])).unwrap();
    let dir=Path::new(&args[3]);
    let issue=weather::minute("2026-11-28 14:00").unwrap();
    assert_eq!(a.cutoff,issue);
    assert_eq!(a.station.as_str(),"LAX");
    let data=StationBins::load(a.station.clone(),&[PathBuf::from(&args[2])],
        issue-71*60,issue,ConflictPolicy::LaxLive2026).unwrap();
    assert!(data.quarantined.is_empty());
    let x=a.scales.encode(&data.origin(issue).unwrap()).unwrap();
    assert_eq!(x.origin,issue);
    let mut text=format!("origin {}\ninput",issue);
    for v in x.x {text+=&format!(" {:.17e}",v);}
    text+="\n";
    for id in ["I","M"]{
        let bytes=&a.components.iter().find(|(k,_)|k==id).unwrap().1;
        assert_eq!(&bytes[..9],b"AEVDENSE\x01");
        let n=u32::from_le_bytes(bytes[9..13].try_into().unwrap()) as usize;
        assert!((2..=64).contains(&n));
        let dims:Vec<_>=(0..n).map(|i|u32::from_le_bytes(bytes[13+4*i..17+4*i].try_into().unwrap()) as usize).collect();
        assert_eq!(dims[0],80);assert_eq!(*dims.last().unwrap(),24);
        let model=Dense::from_bytes(bytes,&dims).unwrap();
        assert_eq!(model.to_bytes().unwrap(),*bytes);
        std::fs::write(dir.join(format!("{id}.bin")),bytes).unwrap();
        text+=&format!("{id}-dims {n}");
        for d in &dims{text+=&format!(" {d}");}
        text+="\n";text+=&format!("{id}-prediction");
        for v in model.predict(&x.x){text+=&format!(" {:.17e}",v);}
        text+="\n";
    }
    std::fs::write(dir.join("reference.txt"),text).unwrap();
}
