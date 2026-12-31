// Native timestamps only. Global diarization is run once per cold variant.
use parakeet_rs::{ExecutionConfig,ParakeetTDT,MultitalkerTDT,MultitalkerTDTConfig,TimestampMode,Transcriber};
use parakeet_rs::sortformer::{Sortformer,DiarizationConfig};
use std::{env,fs,time::Instant};
fn main()->Result<(),Box<dyn std::error::Error>>{
 let a:Vec<_>=env::args().collect();
 if a.len()!=8{return Err("usage: draft conditioned diarizer pcm output batch joint_threads".into());}
 let batch:usize=a[6].parse()?;let joint:usize=a[7].parse()?;
 if ![1,2,4].contains(&batch)||![1,2,4].contains(&joint){return Err("invalid config".into());}
 let start=Instant::now();let data=fs::read(&a[4])?;
 if data.is_empty()||data.len()%4!=0{return Err("bad PCM".into());}
 let audio:Vec<f32>=data.chunks_exact(4).map(|c|f32::from_le_bytes(c.try_into().unwrap())).collect();
 if audio.iter().any(|v|!v.is_finite())||audio.len()>180*16000{return Err("bad or overlong PCM".into());}
 let env=parakeet_rs::ort::init().build()?;
 let cfg=ExecutionConfig::new().with_environment(env);
 let mut draft=ParakeetTDT::from_pretrained(&a[1],Some(cfg.clone()))?;
 let dr=draft.transcribe_samples(audio.clone(),16000,1,Some(TimestampMode::Words))?;
 let draft_seconds=start.elapsed().as_secs_f64();
 drop(draft);
 let mut diar=Sortformer::with_config(&a[3],Some(cfg.clone()),DiarizationConfig::default())?;
 let segments=diar.diarize(audio.clone(),16000,1)?;
 let diar_seconds=start.elapsed().as_secs_f64();
 let cond=ParakeetTDT::from_pretrained_with_joint_config(&a[2],
     Some(cfg.clone().with_max_batch_size(batch)),Some(cfg.clone().with_max_batch_size(batch).with_intra_threads(joint)))?;
 let mut multi=MultitalkerTDT::new(cond,diar).with_config(MultitalkerTDTConfig{chunk_seconds:20.0,min_speech_seconds:0.08,..Default::default()});
 let out=multi.transcribe_with_segments(&audio,&segments)?;
 let native_seconds=start.elapsed().as_secs_f64();
 let words:Vec<_>=out.iter().flat_map(|u|u.words.iter().map(move |w|serde_json::json!({"start":w.start,"end":w.end,"text":w.text,"speaker":u.speaker_id}))).collect();
 let draft_words:Vec<_>=dr.tokens.iter().map(|w|serde_json::json!({"start":w.start,"end":w.end,"text":w.text})).collect();
 let turns:Vec<_>=segments.iter().map(|s|serde_json::json!({"start":s.start as f64/16000.,"end":s.end as f64/16000.,"speaker":s.speaker_id})).collect();
 fs::write(&a[5],serde_json::to_vec(&serde_json::json!({"words":words,"utterances":out.iter().map(|u|serde_json::json!({"text":u.text,"speaker":u.speaker_id})).collect::<Vec<_>>(),
    "draft":draft_words,"draftText":dr.text,"diarization":turns,"batch":batch,"jointThreads":joint,"draftSeconds":draft_seconds,
    "diarizationDoneSeconds":diar_seconds,"nativeSeconds":native_seconds}))?)?;
 Ok(())
}
