use parakeet_rs::{ExecutionConfig, MultitalkerTDT,MultitalkerTDTConfig};
use std::{env,fs,time::Instant};
fn main() -> Result<(),Box<dyn std::error::Error>>{
    let a:Vec<_>=env::args().collect();
    if a.len()!=7{return Err("usage: model-dir diarizer pcm output chunk min_speech".into());}
    let bytes=fs::read(&a[3])?;
    if bytes.is_empty()||bytes.len()%4!=0{return Err("bad PCM".into());}
    let audio:Vec<f32>=bytes.chunks_exact(4).map(|c|f32::from_le_bytes(c.try_into().unwrap())).collect();
    if audio.iter().any(|v|!v.is_finite()){return Err("non-finite samples".into());}
    let chunk:f32=a[5].parse()?;let minimum:f32=a[6].parse()?;
    if !(6.0..=45.0).contains(&chunk)|| !(0.0..=0.5).contains(&minimum){return Err("invalid config".into());}
    let start=Instant::now();
    let ort=parakeet_rs::ort::init().build()?;
    let mut model=MultitalkerTDT::from_pretrained(&a[1],&a[2],Some(ExecutionConfig::new().with_environment(ort)))?
        .with_config(MultitalkerTDTConfig{chunk_seconds:chunk,min_speech_seconds:minimum,..Default::default()});
    let load=start.elapsed().as_secs_f64();
    let utterances=model.transcribe(&audio,16000,1)?;
    let rows:Vec<_>=utterances.iter().map(|u|{
        let words:Vec<_>=u.words.iter().map(|w|serde_json::json!({"text":w.text,"start":w.start,"end":w.end})).collect();
        serde_json::json!({"start":u.start,"end":u.end,"speaker":u.speaker_id,"text":u.text,"words":words})
    }).collect();
    fs::write(&a[4],serde_json::to_vec(&serde_json::json!({"seconds":start.elapsed().as_secs_f64(),"modelLoadSeconds":load,"segments":rows,"chunk":chunk,"minSpeech":minimum}))?)?;
    Ok(())
}
