// Research-only cascade: fast timed draft, global diarization, bounded
// speaker-conditioned reads of competing-speech regions. No oracle labels.
use parakeet_rs::{ExecutionConfig,ParakeetTDT,MultitalkerTDT,MultitalkerTDTConfig,TimestampMode,Transcriber};
use parakeet_rs::sortformer::{Sortformer,DiarizationConfig,SpeakerSegment};
use std::{env,fs,time::Instant};
const RATE:usize=16000;
#[derive(Clone,Copy,Debug)]
struct Span(usize,usize);
fn merge(mut spans:Vec<Span>)->Vec<Span>{
    spans.sort_by_key(|s|s.0);
    let mut out:Vec<Span>=Vec::new();
    for s in spans{
        if s.1<=s.0{continue;}
        if let Some(last)=out.last_mut(){if s.0<=last.1{last.1=last.1.max(s.1);continue;}}
        out.push(s);
    }
    out
}
fn total(sp:&[Span])->usize{sp.iter().map(|s|s.1-s.0).sum()}
fn intersect(a:Span,b:Span)->usize{a.1.min(b.1).saturating_sub(a.0.max(b.0))}
fn overlap_spans(segs:&[SpeakerSegment])->Vec<Span>{
    let mut out=Vec::new();
    for (i,a) in segs.iter().enumerate(){for b in &segs[i+1..]{
        if a.speaker_id!=b.speaker_id {
            let s=Span(a.start.max(b.start) as usize,a.end.min(b.end) as usize);
            if s.1>s.0{out.push(s);}
        }
    }}
    merge(out)
}
fn plan(segs:&[SpeakerSegment],length:usize,budget:f32)->(Vec<Span>,Vec<Span>){
    let overlap=overlap_spans(segs);
    let cap=(length as f64*budget as f64).floor() as usize;
    let mut candidates=Vec::new();
    for a in (0..length).step_by(2*RATE){
        let b=(a+2*RATE).min(length);
        let core=Span(a,b);
        let contested:usize=overlap.iter().map(|&s|intersect(s,core)).sum();
        if contested>=RATE/20{candidates.push((contested,core));}
    }
    candidates.sort_by(|a,b|b.0.cmp(&a.0).then(a.1.0.cmp(&b.1.0)));
    let mut cores=Vec::new();let mut decode=Vec::new();
    for (_,core) in candidates{
        let context=Span(core.0.saturating_sub(RATE),(core.1+RATE).min(length));
        let mut trial=decode.clone();trial.push(context);trial=merge(trial);
        if total(&trial)<=cap{decode=trial;cores.push(core);}
    }
    (merge(cores),decode)
}
fn main()->Result<(),Box<dyn std::error::Error>>{
    let a:Vec<_>=env::args().collect();
    if a.len()!=8{return Err("usage: draft conditioned diarizer pcm output budget onset".into());}
    let budget:f32=a[6].parse()?;let onset:f32=a[7].parse()?;
    if !(0.05..=0.5).contains(&budget)||!(0.3..=0.7).contains(&onset){return Err("bad config".into());}
    let start=Instant::now();
    let data=fs::read(&a[4])?;
    if data.is_empty()||data.len()%4!=0{return Err("bad PCM".into());}
    let audio:Vec<f32>=data.chunks_exact(4).map(|c|f32::from_le_bytes(c.try_into().unwrap())).collect();
    if audio.iter().any(|v|!v.is_finite())||audio.len()>180*RATE{return Err("bad or overlong research PCM".into());}
    let env=parakeet_rs::ort::init().build()?;
    let cfg=ExecutionConfig::new().with_environment(env);
    let mut draft=ParakeetTDT::from_pretrained(&a[1],Some(cfg.clone()))?;
    let doc=draft.transcribe_samples(audio.clone(),16000,1,Some(TimestampMode::Words))?;
    let first_pass=start.elapsed().as_secs_f64();
    let words:Vec<_>=doc.tokens.iter().map(|w|serde_json::json!({"text":w.text,"start":w.start,"end":w.end})).collect();
    drop(draft); // Don't hold two recognition models simultaneously.
    let diar_config=DiarizationConfig{onset,offset:onset,min_duration_on:0.0,min_duration_off:0.0,..Default::default()};
    let mut diar=Sortformer::with_config(&a[3],Some(cfg.clone()),diar_config)?;
    let segs=diar.diarize(audio.clone(),16000,1)?;
    let diar_done=start.elapsed().as_secs_f64();
    let (cores,decode)=plan(&segs,audio.len(),budget);
    let mut selected=Vec::new();
    if !decode.is_empty(){
        let cond=ParakeetTDT::from_pretrained(&a[2],Some(cfg))?;
        let mut model=MultitalkerTDT::new(cond,diar).with_config(MultitalkerTDTConfig{chunk_seconds:12.,min_speech_seconds:0.08,..Default::default()});
        for p in &decode{
            let local:Vec<_>=segs.iter().filter_map(|s|{
                let lo=(s.start as usize).max(p.0);let hi=(s.end as usize).min(p.1);
                if hi<=lo{None}else{Some(SpeakerSegment{start:(lo-p.0) as u64,end:(hi-p.0) as u64,speaker_id:s.speaker_id})}
            }).collect();
            let rows=model.transcribe_with_segments(&audio[p.0..p.1],&local)?;
            let offset=p.0 as f64/RATE as f64;
            for u in rows{
                for w in u.words{
                    let t=(w.start as f64+w.end as f64)/2.0+offset;
                    if cores.iter().any(|c|c.0 as f64/RATE as f64<=t && t<c.1 as f64/RATE as f64){
                        selected.push(serde_json::json!({"text":w.text,"start":w.start as f64+offset,"end":w.end as f64+offset,"speaker":u.speaker_id}));
                    }
                }
            }
        }
    }
    let intervals:Vec<_>=segs.iter().map(|s|serde_json::json!({"start":s.start as f64/RATE as f64,"end":s.end as f64/RATE as f64,"speaker":s.speaker_id})).collect();
    let pairs=|xs:&[Span]|->Vec<_>{xs.iter().map(|s|[s.0 as f64/RATE as f64,s.1 as f64/RATE as f64]).collect()};
    fs::write(&a[5],serde_json::to_vec(&serde_json::json!({"draftText":doc.text,"draft":words,"conditioned":selected,"diarization":intervals,
    "core":pairs(&cores),"decode":pairs(&decode),"decodeSeconds":total(&decode) as f64/RATE as f64,"firstPassSeconds":first_pass,
    "diarizationDoneSeconds":diar_done,"seconds":start.elapsed().as_secs_f64(),"budget":budget,"onset":onset}))?)?;
    Ok(())
}
