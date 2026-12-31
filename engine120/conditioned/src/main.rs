use parakeet_rs::{ExecutionConfig, MultitalkerTDT};
use std::{env,fs,io,time::Instant};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = env::args().collect();
    if a.len() != 5 {return Err("usage: model-dir diarizer pcm output".into());}
    let data=fs::read(&a[3])?;
    if data.len()%4!=0 || data.is_empty(){return Err("bad PCM".into());}
    let audio:Vec<f32>=data.chunks_exact(4).map(|c|f32::from_le_bytes(c.try_into().unwrap())).collect();
    if audio.iter().any(|x| !x.is_finite()){return Err("bad sample".into());}
    let start=Instant::now();
    let env=parakeet_rs::ort::init().build()?;
    let config=ExecutionConfig::new().with_environment(env);
    let mut model=MultitalkerTDT::from_pretrained(&a[1],&a[2],Some(config))?;
    let load_seconds=start.elapsed().as_secs_f64();
    let utterances=model.transcribe(&audio,16000,1)?;
    let rows: Vec<_>=utterances.iter().map(|u|serde_json::json!({"start":u.start,"end":u.end,"speaker":u.speaker_id,"text":u.text})).collect();
    let output=serde_json::json!({"seconds":start.elapsed().as_secs_f64(),"modelLoadSeconds":load_seconds,"segments":rows});
    fs::write(&a[4],serde_json::to_vec(&output)?)?;
    let _=io::stdout();
    Ok(())
}
