use parakeet_rs::{ExecutionConfig,ParakeetTDT,TimestampMode,Transcriber};
use std::{env,fs,time::Instant};
fn main()->Result<(),Box<dyn std::error::Error>>{
    let a:Vec<_>=env::args().collect();
    if a.len()!=5{return Err("usage: model pcm width output".into());}
    let data=fs::read(&a[2])?;
    if data.is_empty()||data.len()%4!=0{return Err("invalid PCM".into());}
    let audio:Vec<f32>=data.chunks_exact(4).map(|c|f32::from_le_bytes(c.try_into().unwrap())).collect();
    if audio.iter().any(|v|!v.is_finite()){return Err("nonfinite PCM".into());}
    let width:usize=a[3].parse::<usize>()?*16000;
    if width<6*16000{return Err("window too small".into());}
    let start=Instant::now();
    let env=parakeet_rs::ort::init().build()?;
    let mut model=ParakeetTDT::from_pretrained(&a[1],Some(ExecutionConfig::new().with_environment(env)))?;
    let load=start.elapsed().as_secs_f64();
    let mut rows=Vec::new();let mut left=0;
    while left<audio.len(){
        let right=(left+width).min(audio.len());
        let r=model.transcribe_samples(audio[left..right].to_vec(),16000,1,Some(TimestampMode::Words))?;
        let offset=left as f64/16000.0;
        let words:Vec<_>=r.tokens.iter().map(|w|serde_json::json!({"start":w.start as f64+offset,"end":w.end as f64+offset,"text":w.text})).collect();
        rows.push(serde_json::json!({"left":offset,"right":right as f64/16000.0,"text":r.text,"words":words}));
        if right==audio.len(){break;}left=right-3*16000;
    }
    fs::write(&a[4],serde_json::to_vec(&serde_json::json!({"windows":rows,"modelLoadSeconds":load,"nativeSeconds":start.elapsed().as_secs_f64()}))?)?;
    Ok(())
}
