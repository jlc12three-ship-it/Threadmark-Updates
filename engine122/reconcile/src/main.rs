// Research only: two bounded CPU lanes and one raw diarizer inference.
use parakeet_rs::{ExecutionConfig,ParakeetTDT,MultitalkerTDT,MultitalkerTDTConfig,TimestampMode,Transcriber};
use parakeet_rs::sortformer::{Sortformer,DiarizationConfig};
use std::{env,fs,time::Instant,collections::BTreeSet};
fn main()->Result<(),Box<dyn std::error::Error>>{
 let a:Vec<_>=env::args().collect();
 if a.len()!=9{return Err("usage: draft conditioned diarizer pcm output batch joint_threads strategy".into());}
 let batch:usize=a[6].parse()?;let joint:usize=a[7].parse()?;
 let mode=a[8].as_str();
 if ![1,2,4].contains(&batch)||![1,2,4].contains(&joint)||!["serial","parallel","adaptive"].contains(&mode){return Err("invalid config".into());}
 let start=Instant::now();let data=fs::read(&a[4])?;
 if data.is_empty()||data.len()%4!=0{return Err("bad PCM".into());}
 let audio:Vec<f32>=data.chunks_exact(4).map(|c|f32::from_le_bytes(c.try_into().unwrap())).collect();
 if audio.iter().any(|v|!v.is_finite())||audio.len()>180*16000{return Err("bad or overlong PCM".into());}
 let env=parakeet_rs::ort::init().build()?;
 let cfg=ExecutionConfig::new().with_environment(env);
 let run_draft=||{
     let mut draft=ParakeetTDT::from_pretrained(&a[1],Some(cfg.clone().with_intra_threads(2))).map_err(|e|e.to_string())?;
     let dr=draft.transcribe_samples(audio.clone(),16000,1,Some(TimestampMode::Words)).map_err(|e|e.to_string())?;
     Ok::<_,String>((dr,start.elapsed().as_secs_f64()))
 };
 let run_diar=||{
     let baseline=DiarizationConfig{onset:0.5,offset:0.5,pad_onset:0.,pad_offset:0.,min_duration_on:0.,min_duration_off:0.,..Default::default()};
     let mut diar=Sortformer::with_config(&a[3],Some(cfg.clone().with_intra_threads(2)),baseline.clone()).map_err(|e|e.to_string())?;
     let (raw,n)=diar.predict_raw(audio.clone(),16000,1).map_err(|e|e.to_string())?;
     let mut segments=Sortformer::post_process(&baseline,&raw,n);
     let count=segments.iter().map(|s|s.speaker_id).collect::<BTreeSet<_>>().len();
     let adapted=mode=="adaptive" && count>=3;
     if adapted{
         let c=DiarizationConfig{onset:0.45,offset:0.40,pad_onset:0.08,pad_offset:0.08,min_duration_on:0.,min_duration_off:0.,..Default::default()};
         segments=Sortformer::post_process(&c,&raw,n);
     }
     Ok::<_,String>((diar,segments,start.elapsed().as_secs_f64(),count,adapted))
 };
 let ((dr,draft_seconds),(diar,segments,diar_seconds,count,adapted))=if mode=="serial"{
     (run_draft()?,run_diar()?)
 }else{
     std::thread::scope(|scope|{
         let handle=scope.spawn(run_draft);
         let di=run_diar();
         let dr=handle.join().map_err(|_|"draft worker panicked".to_string())?;
         Ok::<_,String>((dr?,di?))
     })?
 };
 let prefills_done=start.elapsed().as_secs_f64();
 let cond=ParakeetTDT::from_pretrained_with_joint_config(&a[2],
     Some(cfg.clone().with_max_batch_size(batch)),Some(cfg.clone().with_max_batch_size(batch).with_intra_threads(joint)))?;
 let mut multi=MultitalkerTDT::new(cond,diar).with_config(MultitalkerTDTConfig{chunk_seconds:20.0,min_speech_seconds:0.08,..Default::default()});
 let out=multi.transcribe_with_segments(&audio,&segments)?;
 let native_seconds=start.elapsed().as_secs_f64();
 let words:Vec<_>=out.iter().flat_map(|u|u.words.iter().map(move |w|serde_json::json!({"start":w.start,"end":w.end,"text":w.text,"speaker":u.speaker_id}))).collect();
 if words.is_empty(){return Err("native conditioned decoder returned empty output".into());}
 let draft_words:Vec<_>=dr.tokens.iter().map(|w|serde_json::json!({"start":w.start,"end":w.end,"text":w.text})).collect();
 let turns:Vec<_>=segments.iter().map(|s|serde_json::json!({"start":s.start as f64/16000.,"end":s.end as f64/16000.,"speaker":s.speaker_id})).collect();
 fs::write(&a[5],serde_json::to_vec(&serde_json::json!({"words":words,"utterances":out.iter().map(|u|serde_json::json!({"text":u.text,"speaker":u.speaker_id})).collect::<Vec<_>>(),
    "draft":draft_words,"draftText":dr.text,"diarization":turns,"batch":batch,"jointThreads":joint,"draftSeconds":draft_seconds,
    "diarizationDoneSeconds":diar_seconds,"nativeSeconds":native_seconds,"prefillsDoneSeconds":prefills_done,
    "mode":mode,"detectedSpeakers":count,"adaptiveApplied":adapted}))?)?;
 Ok(())
}
