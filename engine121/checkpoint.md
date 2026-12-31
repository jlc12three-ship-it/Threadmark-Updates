# Threadmark 12.1 English multi-speaker research checkpoint
Goal remains ACTIVE. Released version is still 12.0, signed and live-verified
(52904947938). Do not change Astropatch, UI, user data or other languages.
Target >=5.0x full processing and <10% raw corpus WER on independently heldout
real conversations including interruptions and overlap; no silent speech
omissions or speaker accuracy regressions. No new release this turn.

## Breakthrough: speaker-conditioned Ultra dynamic INT8
Run 52906378799, commit 99f421fee731cc44ee692b3ee99d146938ee883a.
On the same Windows hosted CPU runner, 3 real two-minute AMI development
excerpts, 1343 human reference tokens:
- 12.0 end-to-end: 2.942x, raw WER 22.785%, cpWER 51.303%.
- FP32 conditioned research: 2.200x, cpWER 18.392%.
- INT8 conditioned research: 4.9967x (360s/72.047s), cpWER 17.424% (234/1343).
- Easy ES2004a: 5.577x, cpWER 12.71%; hard ES2011a: 4.700x, cpWER 22.41%;
  fresh ES2009a: 4.800x, cpWER 17.20%. Segment-order WER is NOT raw native
  word chronological WER. Native words present but not emitted in previous
  harness (public crate SpeakerUtterance.words Vec<TimedToken>, confirmed).
- Quantize only constant-weight MatMul, per-channel QInt8, preserve FP32
  attention/conditioning and decoder. 269 MatMulInteger nodes; ~964 MB quant
  model folder plus 402 MB Sortformer; ~27.2s one-time conversion on runner.
  User should not be asked to download research or install manually.
- Native model default min_speech_seconds=0.5, which can skip very brief voices.
  Default is diagnostic only, not production acceptance. New comparison uses
  .08 seconds, multiple chunk lengths. No manufactured word confidence.
- Native word-time run 52907956207, commit 1138b6b93b22c47625947e4b4ef19fa2449e39d8
  in progress, two jobs AMI and MapTask. Check TIMED121 rows. Compare native
  chronological WER, cpWER, timed matched attribution and exact raw edits;
  no final marketing claim until product queue and holdout gates pass.
  Candidate code engine121/ultra_timed/src/main.rs, ultra_timed_trial.py.
  Use actual raw word time, not segment order. **Do not claim 5.0 target as met
  on rounded 4.9967 or cpWER**, and don't confuse an isolated engine harness
  with production end-to-end.

## Other research results
- Streaming INT8 52906103705 (commit 56856c7ea254bc9532c3122f79779bd113eeeeec):
  3 AMI cases 1.876x, WER25.09%, cpWER16.53%, 779 correctly attributed out of
  813 time-matched words vs released 834/1051. More accurate matched subset
  but fewer correct recognized/attributed words overall. Reject replacement.
  MapTask q2nc1 12.0: 2.864x, 7.95% raw WER (19/239), 189/221 timed matches;
  stream: 2.306x, 17.99% raw WER, cpWER11.72%, 135/138 timed matches.
  Only 4 overlapped reference words; not broad marketing proof. q1ec1 invalid
  fixture (insufficient second-speaker speech) before inference.
- Verification budget 52906625911, commit 6030a4ebfb64a863d02080e2259b825d571d7e47:
  combined risk (actual detector overlap, gaps, confidence, unclear voice,
  turn transitions) covers 82/306 errors at 10% max context-inclusive budget,
  114/306 at 20%, 164/306 at 30%. Optimistic residual WER 16.68%,14.30%,10.57%.
  Oracle coverage only; NOT actually corrected accuracy. Need stronger first pass.
  MapTask job stopped on invalid q1ec1; revised dev fixtures q2nc1/q3ec4/q4nc4.
- CPU lane 52907246690 (commit 72550a4d1f9de01c06459585f5e592693134c29a):
  same-runner paired 4 clips, exact transcript digests/attribution on all variants.
  2+2 lanes 2.798x vs 3+1 2.266x, 4+1 2.065x. Reject both. Keep existing lane
  policy, no performance regression. Windows CPU example AMD EPYC 9V74 VM
  with 2 physical cores/4 logical; runners can differ, compare paired jobs only.
- Compact Ultra single-pass draft 52907711177, commit 3708f0d72599646e990269619fdfaacb211dbc9e
  in progress AMI and MapTask. Native word times, no fake confidence, no diarization
  or product speed claims. Inspect DRAFT121 rows. Pinned SHA-256 files from
  converter model card, runtime records actual repo revision.

## Independent qualification reference plan
engine121/holdout.json. Reference-only preflights, no model predictions.
MapTask 4 valid heldout: q5ec2, q6nc3, q7ec4, q8nc5, 90s start, 120s each,
distinct quadrants/participants from development. Official two close mic stereo
equal-gain fold into mono, NOT room mic. Archive/audio SHA logged and frozen.
AMI 3 valid heldout: ES2014a, IS1009a, TS3007a, 600s start, 180s each, distinct
official evaluation groups never used in earlier development. Genuine original
mono mix headset. Strict lexical annotations and native timing. TS3003a invalid
(insufficient reference speech); ICSI Bmr013,Bmr018,Bro021 invalid (untimed
lexical annotation may fall inside window). Report invalid samples, not quietly
replace or remove valid underperforming clips. Total 1020s / 2630 reference
tokens / 358 overlap tokens (check holdout.json exact sum). Need separate long
recording and actual queue end-to-end. Candidate freeze BEFORE any inference on
these seven qualification recordings. Upstream checkpoint training exposure
cannot independently verify; disclose. No corpus data committed or logged.
 
## Next action
1. Inspect 52907956207 and 52907711177. If native timed Ultra improves raw WER
   and speed, tune only dev AMI / MapTask. Optimize speaker conditioning to
   retain short interjections; examine diarizer actual native segments, report
   true DER where human speaker activity reference available, otherwise matched
   timed-word attribution and cpWER clearly distinguished.
2. If still short on accuracy, consider source-aware targeted verification
   (strong INT8 Ultra draft + conditional model or same-model selective
   context). Need avoid whole extra pass; use budgeted uncertainty scheduler.
   No dropping existing words to artificially improve WER, no invented speakers.
3. For real production candidate integrate verified native word/time/speaker
   transport, graceful fallback on missing dependency, model download opt-in
   or automatic authorized provisioning, integrity, licensing/attribution,
   bounded memory long recordings and recovery. Keep Rapid 12.0 for other
   languages and fallback, no Astropatch change. Measure actual queue.
4. Freeze configuration and models; verify holdout audio/annotation hashes,
   run paired same hardware repeats, per-clip failures, report CPU, GPU,
   WER/overlap and speaker accuracy. Only sign/publish once quality, Windows
   install/update/recovery/live launch gates pass; retain 12.0 rollback.
