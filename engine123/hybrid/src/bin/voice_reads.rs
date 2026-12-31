// Research-only batch speech reads. Load one native model per group of
// local PCM windows, never reinitialize for each extracted speaker segment.
use parakeet_rs::{ExecutionConfig,ParakeetTDT,TimestampMode,Transcriber};
use std::{env,fs,time::Instant};
fn main()->Result<(),Box<dyn std::error::Error>>{
 let args:Vec<_>=env::args().collect();if args.len()<4{return Err("usage: model-dir output-json pcm [pcm...]".into());}
 let tick=Instant::now();
 let env=parakeet_rs::ort::init().build()?;
 let cfg=ExecutionConfig::new().with_environment(env);
 let mut model=ParakeetTDT::from_pretrained_with_joint_config(&args[1],Some(cfg.clone().with_intra_threads(2)),Some(cfg.with_intra_threads(1)))?;
 let loaded=tick.elapsed().as_secs_f64();let mut results=Vec::new();
 for p in &args[3..]{
  let t=Instant::now();let data=fs::read(p)?;
  if data.is_empty()||data.len()%4!=0||data.len()>180*16000*4{return Err("bad PCM length".into());}
  let x:Vec<f32>=data.chunks_exact(4).map(|c|f32::from_le_bytes(c.try_into().unwrap())).collect();
  if x.iter().any(|z|!z.is_finite()){return Err("nonfinite PCM".into());}
  let duration=x.len()as f64/16000.;
  let result=model.transcribe_samples(x,16000,1,Some(TimestampMode::Words))?;
  let words:Vec<_>=result.tokens.iter().map(|w|serde_json::json!({"text":w.text,"start":w.start,"end":w.end})).collect();
  results.push(serde_json::json!({"text":result.text,"words":words,"seconds":t.elapsed().as_secs_f64(),"duration":duration}));
 }
 fs::write(&args[2],serde_json::to_vec(&serde_json::json!({"modelLoadSeconds":loaded,"seconds":tick.elapsed().as_secs_f64(),"results":results}))?)?;
 Ok(())
}
