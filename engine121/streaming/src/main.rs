use parakeet_rs::{ExecutionConfig, MultitalkerASR};
use std::{env,fs,time::Instant};
fn main() -> Result<(),Box<dyn std::error::Error>> {
    let a:Vec<_>=env::args().collect();
    if a.len()!=5 {return Err("usage: model-dir diarizer pcm output".into());}
    let data=fs::read(&a[3])?;
    if data.is_empty()||data.len()%4!=0 {return Err("bad PCM".into());}
    let audio:Vec<f32>=data.chunks_exact(4).map(|c|f32::from_le_bytes(c.try_into().unwrap())).collect();
    if audio.iter().any(|v| !v.is_finite()) {return Err("non-finite PCM".into());}
    let start=Instant::now();
    let env=parakeet_rs::ort::init().build()?;
    let mut model=MultitalkerASR::from_pretrained(&a[1],&a[2],Some(ExecutionConfig::new().with_environment(env)))?;
    let load_seconds=start.elapsed().as_secs_f64();
    let talks=model.transcribe_audio_multitalker(&audio)?;
    let mut words:Vec<_>=talks.iter().flat_map(|talk|talk.words.iter().map(move |w|
        (w.start_secs,w.end_secs,talk.speaker_id,w.word.clone()))).collect();
    words.sort_by(|a,b|a.0.total_cmp(&b.0).then(a.2.cmp(&b.2)));
    let rows:Vec<_>=words.iter().map(|w|serde_json::json!({"start":w.0,"end":w.1,"speaker":w.2,"text":w.3})).collect();
    fs::write(&a[4],serde_json::to_vec(&serde_json::json!({"seconds":start.elapsed().as_secs_f64(),"modelLoadSeconds":load_seconds,"words":rows}))?)?;
    Ok(())
}
