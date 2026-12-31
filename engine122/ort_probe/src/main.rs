use parakeet_rs::{ExecutionConfig,ParakeetTDT,TimestampMode,Transcriber};
use parakeet_rs::ort::session::builder::GraphOptimizationLevel;
use std::{env,fs,time::Instant};
fn main()->Result<(),Box<dyn std::error::Error>>{
 let a:Vec<_>=env::args().collect();
 if a.len()!=6{return Err("usage: model pcm output optimization_level threads".into());}
 let data=fs::read(&a[2])?;
 if data.is_empty()||data.len()%4!=0{return Err("invalid PCM".into());}
 let audio:Vec<f32>=data.chunks_exact(4).map(|c|f32::from_le_bytes(c.try_into().unwrap())).collect();
 if audio.iter().any(|v|!v.is_finite()){return Err("nonfinite PCM".into());}
 let level=a[4].parse::<usize>()?;let threads=a[5].parse::<usize>()?;
 if ![1,2,4].contains(&threads){return Err("invalid thread count".into());}
 let start=Instant::now();let env=parakeet_rs::ort::init().build()?;
 let mut cfg=ExecutionConfig::new().with_environment(env).with_intra_threads(threads);
 cfg=cfg.with_custom_configure(move |s|s.with_optimization_level(match level{1=>GraphOptimizationLevel::Level1,2=>GraphOptimizationLevel::Level2,_=>GraphOptimizationLevel::Level3}).map_err(Into::into));
 let mut model=ParakeetTDT::from_pretrained(&a[1],Some(cfg))?;
 let load=start.elapsed().as_secs_f64();
 let r=model.transcribe_samples(audio.clone(),16000,1,Some(TimestampMode::Words))?;
 fs::write(&a[3],serde_json::to_vec(&serde_json::json!({"text":r.text,"words":r.tokens.iter().map(|w|serde_json::json!({"start":w.start,"end":w.end,"text":w.text})).collect::<Vec<_>>(),"modelLoadSeconds":load,"seconds":start.elapsed().as_secs_f64(),"avx2":is_x86_feature_detected!("avx2"),"avx512f":is_x86_feature_detected!("avx512f"),"avx512vnni":is_x86_feature_detected!("avx512vnni")}))?)?;
 Ok(())
}