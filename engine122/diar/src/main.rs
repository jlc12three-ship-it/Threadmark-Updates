use parakeet_rs::ExecutionConfig;
use parakeet_rs::sortformer::{Sortformer,DiarizationConfig};
use std::{env,fs,time::Instant};
fn main()->Result<(),Box<dyn std::error::Error>>{
 let args:Vec<_>=env::args().collect();
 if args.len()!=4{return Err("usage: model pcm output".into());}
 let start=Instant::now();
 let bytes=fs::read(&args[2])?;
 if bytes.is_empty()||bytes.len()%4!=0{return Err("invalid PCM".into());}
 let samples:Vec<f32>=bytes.chunks_exact(4).map(|c|f32::from_le_bytes(c.try_into().unwrap())).collect();
 if samples.iter().any(|s|!s.is_finite()){return Err("nonfinite PCM".into());}
 let env=parakeet_rs::ort::init().build()?;
 let mut model=Sortformer::with_config(&args[1],Some(ExecutionConfig::new().with_environment(env).with_intra_threads(2)),DiarizationConfig::default())?;
 let load=start.elapsed().as_secs_f64();
 let (pred,n)=model.predict_raw(samples,16000,1)?;
 let infer=start.elapsed().as_secs_f64();
 let configs=[("default",0.5,0.5,0.,0.),("sensitive",0.4,0.35,0.,0.),("extra-sensitive",0.3,0.25,0.,0.),
              ("strict",0.6,0.5,0.,0.),("hysteresis",0.5,0.35,0.,0.),("edge-pad",0.45,0.40,0.08,0.08)];
 let mut results=Vec::new();
 for (name,onset,offset,pad_onset,pad_offset) in configs{
     let c=DiarizationConfig{onset,offset,pad_onset,pad_offset,min_duration_on:0.,min_duration_off:0.,..Default::default()};
     let segments=Sortformer::post_process(&c,&pred,n);
     let rows:Vec<_>=segments.iter().map(|s|serde_json::json!({"start":s.start as f64/16000.0,"end":s.end as f64/16000.0,"speaker":s.speaker_id})).collect();
     results.push(serde_json::json!({"name":name,"onset":onset,"offset":offset,"padOnset":pad_onset,"padOffset":pad_offset,"segments":rows}));
 }
 fs::write(&args[3],serde_json::to_vec(&serde_json::json!({"loadSeconds":load,"inferenceDoneSeconds":infer,"seconds":start.elapsed().as_secs_f64(),"variants":results}))?)?;
 Ok(())
}
