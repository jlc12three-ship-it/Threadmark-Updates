#[path="packed_worker191.rs"] mod packed_worker;
// Bounded two-lane hybrid. Audio not modified; conditioned reads only
// contested speaker or uncovered-activity regions, with real native clocks.
use parakeet_rs::{ExecutionConfig,ParakeetTDT,MultitalkerTDT,MultitalkerTDTConfig,TimestampMode,Transcriber};
use parakeet_rs::sortformer::{Sortformer,DiarizationConfig,SpeakerSegment};
use std::{env,fs,time::Instant,collections::BTreeSet};
const RATE:usize=16000;
#[derive(Clone,Copy,Debug)]
struct Span(usize,usize);
fn merge(mut spans:Vec<Span>)->Vec<Span>{
 spans.sort_by_key(|s|s.0);let mut out:Vec<Span>=Vec::new();
 for s in spans{if s.1<=s.0{continue;}if let Some(last)=out.last_mut(){if s.0<=last.1{last.1=last.1.max(s.1);continue;}}out.push(s);}out
}
fn total(sp:&[Span])->usize{sp.iter().map(|s|s.1-s.0).sum()}
fn intersects(a:Span,b:Span)->usize{a.1.min(b.1).saturating_sub(a.0.max(b.0))}
fn overlaps(segs:&[SpeakerSegment])->Vec<Span>{
 let mut out=Vec::new();for(i,a)in segs.iter().enumerate(){for b in &segs[i+1..]{
  if a.speaker_id!=b.speaker_id{let s=Span(a.start.max(b.start)as usize,a.end.min(b.end)as usize);if s.1>s.0{out.push(s);}}
 }}merge(out)
}
fn plan(segs:&[SpeakerSegment],words:&[(usize,usize)],length:usize,budget:f32)->(Vec<Span>,Vec<Span>,usize,usize){
 let ov=overlaps(segs);let cap=(length as f64*budget as f64).floor()as usize;
 let mut uncertain=Vec::new();
 for &(a,b) in words{
  let w=Span(a,b.max(a+1));let mut support=std::collections::BTreeMap::new();
  for t in segs{let d=intersects(w,Span(t.start as usize,t.end as usize));if d>0{*support.entry(t.speaker_id).or_insert(0usize)+=d;}}
  let mut levels:Vec<_>=support.values().copied().collect();levels.sort_unstable_by(|a,b|b.cmp(a));
  let span=(w.1-w.0)as f64;let top=levels.first().copied().unwrap_or(0)as f64/span;let second=levels.get(1).copied().unwrap_or(0)as f64/span;
  if top<0.6||top-second<0.35{uncertain.push(w);}
 }
 let mut gaps=Vec::new();
 for t in segs{
  let a=t.start as usize;let b=t.end as usize;
  if b.saturating_sub(a)<RATE/5{continue;}
  // Evidence of a voiced turn not represented by draft words. This is a
  // risk signal only; it may also be non-lexical sound.
  let buffered=Span(a.saturating_sub(RATE/6),(b+RATE/6).min(length));
  if !words.iter().any(|&(x,y)|intersects(buffered,Span(x,y.max(x+1)))>0){gaps.push(Span(a,b));}
 }
 let mut candidates=Vec::new();
 for a in (0..length).step_by(2*RATE){
  let b=(a+2*RATE).min(length);let core=Span(a,b);
  let overlap:usize=ov.iter().map(|&s|intersects(s,core)).sum();
  let unclear=uncertain.iter().filter(|&&s|intersects(s,core)>0).count();
  let missing:usize=gaps.iter().map(|&s|intersects(s,core)).sum();
  let risk=overlap as f64+unclear as f64*0.16*RATE as f64+0.6*missing.min(RATE)as f64;
  if risk>=RATE as f64*0.045{candidates.push((risk,core));}
 }
 candidates.sort_by(|a,b|b.0.total_cmp(&a.0).then(a.1.0.cmp(&b.1.0)));
 let mut cores=Vec::new();let mut decode=Vec::new();
 for (_,core) in candidates{
  let ctx=Span(core.0.saturating_sub(RATE),(core.1+RATE).min(length));let mut trial=decode.clone();trial.push(ctx);trial=merge(trial);
  if total(&trial)<=cap{decode=trial;cores.push(core);}
 }
 (merge(cores),decode,uncertain.len(),gaps.len())
}
// Coverage-aware planner: measure voiced gaps inside turns, not merely complete
// turns without tokens. Each core is charged for its actual context union.
fn plan_coverage(segs:&[SpeakerSegment], words:&[(usize,usize)], length:usize,budget:f32)->(Vec<Span>,Vec<Span>,usize,usize){
 let frame=RATE/40; // 25 ms; bounded at 7,200 frames per supported viewport.
 let bins=(length+frame-1)/frame;
 let mut speech=vec![0usize;bins];let mut voices=vec![0u64;bins];
 for t in segs{
  let a=(t.start as usize).min(length);let b=(t.end as usize).min(length);
  if b<=a||t.speaker_id>=64{continue;}
  let mask=1u64<<t.speaker_id;
  for i in a/frame..((b+frame-1)/frame).min(bins){voices[i]|=mask;}
 }
 for(i,m)in voices.iter().enumerate(){speech[i]=m.count_ones()as usize;}
 let mut cover=vec![false;bins];
 let mut unclear=vec![0usize;bins];
 let mut uncertain_words=0;
 for &(a,b) in words{
  let a=a.min(length);let b=b.max(a+1).min(length);
  if b<=a{continue;}
  let pad=RATE*7/100;
  for i in a.saturating_sub(pad)/frame..((b+pad+frame-1)/frame).min(bins){cover[i]=true;}
  let mut support=std::collections::BTreeMap::new();
  for t in segs{let d=intersects(Span(a,b),Span(t.start as usize,t.end as usize));if d>0{*support.entry(t.speaker_id).or_insert(0usize)+=d;}}
  let mut v:Vec<_>=support.values().copied().collect();v.sort_unstable_by(|a,b|b.cmp(a));
  let denom=(b-a)as f64;
  if (v.first().copied().unwrap_or(0)as f64/denom)<0.6 || (v.first().copied().unwrap_or(0).saturating_sub(v.get(1).copied().unwrap_or(0))as f64/denom)<0.35{
   uncertain_words+=1;unclear[(a/frame).min(bins-1)]+=1;
  }
 }
 // Discard tiny normal interword gaps; count contiguous uncovered voiced runs,
 // including silence-separated subregions of long continuous speaker turns.
 let mut missing=vec![false;bins];let mut start=None;let mut gap_runs=0;
 for i in 0..=bins{
  let gap=i<bins&&speech[i]>0&&!cover[i];
  if gap&&start.is_none(){start=Some(i);}
  if !gap{if let Some(a)=start.take(){if i-a>=7{
   gap_runs+=1;missing[a..i].fill(true);
  }}}
 }
 let cap=(length as f64*budget as f64).floor()as usize;
 let mut candidates=Vec::new();
 for a in (0..length).step_by(2*RATE){
  let b=(a+2*RATE).min(length);let core=Span(a,b);
  let mut risk=0.;
  for i in a/frame..((b+frame-1)/frame).min(bins){
   let dt=frame as f64/RATE as f64;
   if missing[i]{risk+=2.2*dt;}
   if speech[i]>=2{risk+=(0.8+0.25*(speech[i]-2)as f64)*dt;}
   risk+=0.09*unclear[i]as f64;
  }
  if risk>=0.12{candidates.push((risk,core));}
 }
 let mut cores=Vec::new();let mut decode=Vec::new();
 loop{
  let mut best=None;
  for (i,(risk,core)) in candidates.iter().enumerate(){
   let ctx=Span(core.0.saturating_sub(RATE),(core.1+RATE).min(length));
   let mut trial=decode.clone();trial.push(ctx);trial=merge(trial);
   let cost=total(&trial);
   if cost>cap{continue;}
   let marginal=(cost-total(&decode))as f64/RATE as f64;
   // Favor contiguous high-risk cores, but don't privilege low-value regions
   // purely because their context has already been selected.
   let priority=*risk/(0.75+marginal).powf(0.6);
   if best.as_ref().map_or(true,|(v,_,_)|priority>*v){best=Some((priority,i,trial));}
  }
  if let Some((_,i,next))=best{decode=next;cores.push(candidates.remove(i).1);}else{break;}
 }
 (merge(cores),decode,uncertain_words,gap_runs)
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]
 fn missing_inside_long_turn(){
  let segments=[SpeakerSegment{start:0,end:(10*RATE)as u64,speaker_id:0}];
  let words:Vec<_>=(0..10).filter(|x|*x!=4&&*x!=5).map(|x|(x*RATE,x*RATE+9*RATE/10)).collect();
  let(core,decode,_,g)=plan_coverage(&segments,&words,10*RATE,0.4);
  assert!(g>=1);
  assert!(core.iter().any(|s|intersects(*s,Span(4*RATE,6*RATE))>=RATE));
  assert!(total(&decode)<=4*RATE);
 }
 #[test]
 fn no_speech_no_work(){
  let(c,d,_,g)=plan_coverage(&[],&[],10*RATE,0.2);
  assert!(c.is_empty()&&d.is_empty()&&g==0);
 }
}

// Research sidecar: local-only fixed model, actual additional wall time.
// Accept only valid intervals of pre-existing identities and preserve every
// original padded interval. No network or reference labels in this path.
fn refine_segments(pcm:&str,out:&str,python:&str,script:&str,local_model:&str,default:&serde_json::Value,padded:&[SpeakerSegment],length:usize)->Result<Vec<SpeakerSegment>,Box<dyn std::error::Error>>{
 let known=padded.iter().map(|s|s.speaker_id).collect::<BTreeSet<_>>();
 let input=std::path::Path::new(out).with_extension("repair-input.json");
 let output=std::path::Path::new(out).with_extension("repair-output.json");
 let rows:Vec<_>=padded.iter().map(|s|serde_json::json!([s.start,s.end,s.speaker_id])).collect();
 fs::write(&input,serde_json::to_vec(&serde_json::json!({"schema":1,"default":default,"padded":rows,"samples":length}))?)?;
 let r=std::process::Command::new(python).arg(script).arg(pcm).arg(&input).arg(&output).arg(local_model).output()?;
 if !r.status.success(){return Err(format!("local overlap repair failed: {}",String::from_utf8_lossy(&r.stderr).chars().take(350).collect::<String>()).into());}
 let body:serde_json::Value=serde_json::from_slice(&fs::read(&output)?)?;
 if body["schema"].as_u64()!=Some(1)||body["samples"].as_u64()!=Some(length as u64){return Err("repair schema mismatch".into());}
 let mut result=Vec::new();
 for v in body["segments"].as_array().ok_or("missing repair segments")?{
  let q=v.as_array().ok_or("bad segment")?;if q.len()!=3{return Err("invalid segment".into());}
  let start=q[0].as_u64().ok_or("noninteger start")?;let end=q[1].as_u64().ok_or("noninteger end")?;
  let speaker_id=q[2].as_u64().ok_or("noninteger speaker")?.try_into()?;
  if end<=start||end>length as u64||!known.contains(&speaker_id){return Err("repair interval or identity outside baseline".into());}
  result.push(SpeakerSegment{start,end,speaker_id});
 }
 for old in padded{
  if !result.iter().any(|s|s.speaker_id==old.speaker_id&&s.start<=old.start&&s.end>=old.end){return Err("repair removed baseline speaker activity".into());}
 }
 result.sort_by_key(|s|(s.start,s.end,s.speaker_id));
 Ok(result)
}

fn native(a:&[String],cache:&mut Option<ParakeetTDT>,draft_cache:&mut Option<ParakeetTDT>,retain_draft:bool,config:&ExecutionConfig)->Result<serde_json::Value,Box<dyn std::error::Error>>{
 if a.len()!=9{return Err("usage: draft conditioned diarizer pcm output budget coverage scratch".into());}
 let root=fs::canonicalize(&a[8])?;let input=fs::canonicalize(&a[4])?;let output=std::path::Path::new(&a[5]);
 if !root.is_dir()||!input.starts_with(&root)||!fs::canonicalize(output.parent().ok_or("missing output parent")?)?.starts_with(&root)||output.exists(){return Err("invalid scratch paths".into());}
 let method=a.get(7).map(String::as_str).unwrap_or("original");if method!="coverage"&&method!="original"{return Err("unknown planner".into());}
 let budget:f32=a[6].parse()?;if !(0.0..=0.5).contains(&budget){return Err("invalid budget".into());}
 let start=Instant::now();let data=fs::read(&a[4])?;
 if data.is_empty()||data.len()%4!=0{return Err("invalid PCM".into());}
 let audio:Vec<f32>=data.chunks_exact(4).map(|c|f32::from_le_bytes(c.try_into().unwrap())).collect();
 if audio.iter().any(|x|!x.is_finite())||audio.len()>180*RATE{return Err("bad or overlong PCM".into());}
 let cfg=config.clone();
 eprintln!("NATIVE191_PHASE PCM_OK");
 let draft_cached=draft_cache.is_some();
 let draft_lane=||{
  let mut model=match draft_cache.take(){
   Some(model)=>model,
   None=>ParakeetTDT::from_pretrained_with_joint_config(&a[1],Some(cfg.clone().with_intra_threads(2)),Some(cfg.clone().with_intra_threads(1))).map_err(|e|e.to_string())?
  };
  model.set_speaker_targets(None);
  let doc=model.transcribe_samples(audio.clone(),16000,1,Some(TimestampMode::Words)).map_err(|e|e.to_string())?;
  model.set_speaker_targets(None);
  if retain_draft{*draft_cache=Some(model);}
  Ok::<_,String>((doc,start.elapsed().as_secs_f64()))
 };
 let diar_lane=||{
  let baseline=DiarizationConfig{onset:0.5,offset:0.5,pad_onset:0.,pad_offset:0.,min_duration_on:0.,min_duration_off:0.,..Default::default()};
  let mut model=Sortformer::with_config(&a[3],Some(cfg.clone().with_intra_threads(2)),baseline.clone()).map_err(|e|e.to_string())?;
  let (raw,n)=model.predict_raw(audio.clone(),16000,1).map_err(|e|e.to_string())?;
  let mut segments=Sortformer::post_process(&baseline,&raw,n);
  let count=segments.iter().map(|s|s.speaker_id).collect::<BTreeSet<_>>().len();
  let default_rows=serde_json::Value::Array(segments.iter().map(|s|serde_json::json!([s.start,s.end,s.speaker_id])).collect());
  if count>=3{let config=DiarizationConfig{onset:0.45,offset:0.40,pad_onset:0.08,pad_offset:0.08,min_duration_on:0.,min_duration_off:0.,..Default::default()};segments=Sortformer::post_process(&config,&raw,n);}
  let probabilities=if std::env::var("TM_RAW_ACTIVITY").ok().as_deref()==Some("1"){Some(raw.outer_iter().map(|r|r.to_vec()).collect::<Vec<_>>())}else{None};
  Ok::<_,String>((model,segments,start.elapsed().as_secs_f64(),count,default_rows,probabilities))
 };
 eprintln!("NATIVE191_PHASE LANES_START");
 let ((doc,draft_time),(diar,mut segments,diar_time,count,default_rows,probabilities))=std::thread::scope(|scope|{
  let handle=scope.spawn(draft_lane);let di=diar_lane();let dr=handle.join().map_err(|_|"draft worker panic".to_string())?;
  Ok::<_,String>((dr?,di?))
 })?;
 eprintln!("NATIVE191_PHASE LANES_OK");
 if !doc.text.chars().any(|c|c.is_alphanumeric()){return Err("native draft produced no lexical speech".into());}
 let draft_words:Vec<_>=doc.tokens.iter().map(|w|serde_json::json!({"text":w.text,"start":w.start,"end":w.end})).collect();
 let anchors:Vec<_>=doc.tokens.iter().filter(|w|w.text.chars().any(|c|c.is_alphanumeric())).map(|w|((w.start as f64*RATE as f64).max(0.)as usize,(w.end as f64*RATE as f64).max(0.)as usize)).collect();
 let repair_started=Instant::now();let mut repair_applied=false;
 if a.len()==11&&count>=3{segments=refine_segments(&a[4],&a[5],&a[8],&a[9],&a[10],&default_rows,&segments,audio.len())?;repair_applied=true;}
 let repair_seconds=repair_started.elapsed().as_secs_f64();
 let (cores,decode,uncertain,gaps)=if method=="coverage"{plan_coverage(&segments,&anchors,audio.len(),budget)}else{plan(&segments,&anchors,audio.len(),budget)};
 eprintln!("NATIVE191_PHASE PLAN_OK");
 let prefill=start.elapsed().as_secs_f64();let mut selected=Vec::new();let cached=cache.is_some();let mut retained=cache.take();
 if !decode.is_empty(){
  let mut cond=match retained.take(){Some(model)=>model,None=>ParakeetTDT::from_pretrained_with_joint_config(&a[2],Some(cfg.clone().with_intra_threads(4)),Some(cfg.clone().with_intra_threads(1)))?};
  cond.set_speaker_targets(None);
  let mut model=MultitalkerTDT::new(cond,diar).with_config(MultitalkerTDTConfig{chunk_seconds:12.,min_speech_seconds:0.08,..Default::default()});
  for p in &decode{
   let local:Vec<_>=segments.iter().filter_map(|s|{
    let lo=(s.start as usize).max(p.0);let hi=(s.end as usize).min(p.1);
    if hi<=lo{None}else{Some(SpeakerSegment{start:(lo-p.0)as u64,end:(hi-p.0)as u64,speaker_id:s.speaker_id})}
   }).collect();
   let rows=model.transcribe_with_segments(&audio[p.0..p.1],&local)?;
   let offset=p.0 as f64/RATE as f64;
   for u in rows{for w in u.words{
    let t=(w.start as f64+w.end as f64)/2.+offset;
    if cores.iter().any(|c|c.0 as f64/RATE as f64<=t&&t<c.1 as f64/RATE as f64){
     selected.push(serde_json::json!({"text":w.text,"start":w.start as f64+offset,"end":w.end as f64+offset,"speaker":u.speaker_id}));
    }
   }}
  }
  retained=Some(model.threadmark_into_model());
 }
 eprintln!("NATIVE191_PHASE CONDITIONED_OK");
 let turns:Vec<_>=segments.iter().map(|s|serde_json::json!({"start":s.start as f64/RATE as f64,"end":s.end as f64/RATE as f64,"speaker":s.speaker_id})).collect();
 let ranges=|xs:&[Span]|->Vec<_>{xs.iter().map(|s|[s.0 as f64/RATE as f64,s.1 as f64/RATE as f64]).collect()};
 fs::write(&a[5],serde_json::to_vec(&serde_json::json!({"draftText":doc.text,"draft":draft_words,"conditioned":selected,"diarization":turns,
 "core":ranges(&cores),"decode":ranges(&decode),"decodeSeconds":total(&decode)as f64/RATE as f64,"draftSeconds":draft_time,
 "diarizationDoneSeconds":diar_time,"prefillSeconds":prefill,"seconds":start.elapsed().as_secs_f64(),"budget":budget,"planner":method,"repairApplied":repair_applied,"repairSeconds":repair_seconds,"detectedSpeakers":count,
 "uncertainWords":uncertain,"uncoveredTurns":gaps,"rawActivity10ms":probabilities}))?)?;
 let reused=!decode.is_empty();
 let mut model=match retained{Some(model)=>model,None=>ParakeetTDT::from_pretrained_with_joint_config(&a[2],Some(cfg.clone().with_intra_threads(4)),Some(cfg.clone().with_intra_threads(1)))?};
 model.set_speaker_targets(None);
 *cache=Some(model);
 eprintln!("NATIVE191_PHASE NATIVE_OK");
 Ok(serde_json::json!({"ready":true,"reusedConditioned":reused,"reusedAcrossRecordings":cached,"reusedDraft":draft_cached,"draftRetained":retain_draft,"nativeSeconds":start.elapsed().as_secs_f64()}))
}
// Read actual isolated target windows with the already retained draft.
// Same model, configuration and timestamp path as cold voice_reads.
fn draft_read(model:&mut ParakeetTDT,root:&std::path::Path,req:&serde_json::Value)->Result<serde_json::Value,Box<dyn std::error::Error>>{
 let paths=req["paths"].as_array().ok_or("missing draft PCM list")?;
 if paths.is_empty()||paths.len()>64{return Err("draft request count".into());}
 let tick=Instant::now();let mut results=Vec::new();let mut total=0usize;
 for path in paths {
  let p=packed_worker::permitted(root,path)?;let size=fs::metadata(&p)?.len();
  if size==0||size%4!=0||size>18*RATE as u64*4{return Err("draft PCM length".into());}
  total=total.checked_add((size/4)as usize).ok_or("draft PCM overflow")?;
  if total>90*RATE{return Err("draft request total length".into());}
  let t=Instant::now();let data=fs::read(p)?;
  if data.len() as u64!=size{return Err("draft PCM changed".into());}
  let x:Vec<f32>=data.chunks_exact(4).map(|c|f32::from_le_bytes(c.try_into().unwrap())).collect();
  if x.iter().any(|z|!z.is_finite()){return Err("nonfinite draft PCM".into());}
  let duration=x.len()as f64/RATE as f64;
  model.set_speaker_targets(None);
  let result=model.transcribe_samples(x,16000,1,Some(TimestampMode::Words))?;
  model.set_speaker_targets(None);
  let words:Vec<_>=result.tokens.iter().map(|w|serde_json::json!({"text":w.text,"start":w.start,"end":w.end})).collect();
  results.push(serde_json::json!({"text":result.text,"words":words,"seconds":t.elapsed().as_secs_f64(),"duration":duration}));
 }
 Ok(serde_json::json!({"modelLoadSeconds":0.,"seconds":tick.elapsed().as_secs_f64(),"results":results}))
}
fn main()->Result<(),Box<dyn std::error::Error>>{
 use std::io::{self,BufRead};
 use std::path::Path;
 let a:Vec<_>=env::args().collect();
 if a.len()!=6||a[4]!="--queue"{return Err("usage: warm_native211 draft conditioned diarizer --queue scratch".into());}
 let root=fs::canonicalize(&a[5])?;if !root.is_dir(){return Err("invalid queue scratch".into());}
 let env=parakeet_rs::ort::init().build()?;let config=ExecutionConfig::new().with_environment(env);
 let retain_draft=env::var("TM_RETAIN_DRAFT").ok().as_deref()==Some("1");
 let mut draft_cache:Option<ParakeetTDT>=None;let mut cache:Option<ParakeetTDT>=None;let mut last=0_u64;let mut current=false;
 packed_worker::reply(serde_json::json!({"ready":true}))?;
 for line in io::stdin().lock().lines(){
  let line=line?;if line.len()>16384{return Err("queue request size".into());}
  let req:serde_json::Value=serde_json::from_str(&line)?;
  if req["command"].as_str()==Some("stop"){break;}
  let id=req["id"].as_u64().ok_or("missing request id")?;
  if id<=last{return Err("nonmonotone request".into());}last=id;
  let result=(||->Result<serde_json::Value,Box<dyn std::error::Error>>{
   match req["command"].as_str(){
    Some("native")=>{
     let pcm=packed_worker::permitted(&root,&req["pcm"])?;
     let output=Path::new(req["output"].as_str().ok_or("missing output")?);
     if output.exists()||!fs::canonicalize(output.parent().ok_or("missing output parent")?)?.starts_with(&root){return Err("output outside queue root or exists".into());}
     let args=vec![a[0].clone(),a[1].clone(),a[2].clone(),a[3].clone(),pcm.to_str().ok_or("nonunicode PCM")?.into(),output.to_str().ok_or("nonunicode output")?.into(),".20".into(),"coverage".into(),a[5].clone()];
     current=false;eprintln!("NATIVE191_PHASE REQUEST_NATIVE");let v=native(&args,&mut cache,&mut draft_cache,retain_draft,&config)?;current=true;Ok(v)
    },
    Some("read")=>{
     if !current{return Err("packed read without a successful current recording".into());}
     let pcm=packed_worker::permitted(&root,&req["pcm"])?;let plan=packed_worker::permitted(&root,&req["plan"])?;
     let side=plan.with_extension("f32");if side.exists()&&!fs::canonicalize(&side)?.starts_with(&root){return Err("sidecar outside scratch".into());}
     let model=cache.as_mut().ok_or("no conditioned model")?;
     eprintln!("NATIVE191_PHASE PACKED_START");let v=packed_worker::run(model,&pcm,&plan,req["mode"].as_str().ok_or("missing mode")?)?;
     model.set_speaker_targets(None);eprintln!("NATIVE191_PHASE PACKED_OK");Ok(v)
    },
    Some("draft-read")=>{
     if !current||!retain_draft{return Err("draft read without current retained state".into());}
     let model=draft_cache.as_mut().ok_or("no retained draft model")?;
     draft_read(model,&root,&req)
    },
    _=>Err("unknown queue command".into())
   }
  })();
  match result{
   Ok(v)=>packed_worker::reply(serde_json::json!({"id":id,"ok":true,"result":v}))?,
   Err(e)=>{let name=e.to_string().to_lowercase();let category=if name.contains("environment"){"ENVIRONMENT"}else if name.contains("scratch")||name.contains("outside"){"PATH"}else if name.contains("model"){"MODEL"}else if name.contains("state"){"STATE"}else{"OTHER"};eprintln!("NATIVE191_PHASE ERROR_{}",category);if let Some(m)=cache.as_mut(){m.set_speaker_targets(None);}if let Some(m)=draft_cache.as_mut(){m.set_speaker_targets(None);}
    packed_worker::reply(serde_json::json!({"id":id,"ok":false,"error":"queue command failed"}))?;return Err("queue state discarded".into());}
  }
 }
 Ok(())
}
