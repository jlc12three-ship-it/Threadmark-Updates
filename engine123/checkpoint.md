# Threadmark 12.3 research continuation — goal ACTIVE
No release promotion. Signed live 12.0 remains stable. Astropatch, user data,
approved UI and other languages untouched. Executor remains disconnected;
meaningful independent Windows CI work continued. No held-out inference yet.
Previous frozen corpus engine121/holdout.json. Target >=5.0x *actual queue
end-to-end* plus <10% raw chronological corpus WER with independently heldout
conversations and no speaker accuracy regression. Do not claim recognition
only, cpWER, or selected easy clip as marketing qualification.

## Breakthrough: AVX2-only CPU inference repaired in research
- 52912433522 repeated identical 1/2/4 thread tests demonstrated CPU not
  thread-count issue. Intel Xeon 8573C VNNI all signed runs returned exact
  digest across thread counts; AMD EPYC 7763 non-VNNI all returned zero
  words (100% WER) even at graph optimization levels 1/3. Previous silent
  native trials are failures, not speed gains.
- ONNX Runtime documents signed-weight unsigned-activation saturation on
  older x86 without VNNI and suggests U8U8 or reduced-range weights:
  https://onnxruntime.ai/docs/performance/quantization.html
- Implemented exact q_u=q_s+128, z_u=z_s+128 recoding of constant weights
  in MatMulInteger / QLinearMatMul; scales/tokenizer unchanged; verified
  actual signed quant data and graph, no model distribution. Converted
  265 encoder + 3 decoder compact MatMuls, 269 conditioned encoder.
- 52913683063 modern AMD EPYC 9V74 and 9V45: exact transcript digest
  across signed/unsigned on 2 fixed samples, unsigned slower. 52914571902
  non-VNNI EPYC 7763 actual: original/repeat 0 words on both. Unsigned AMI
  ES2004a 422 tokens, WER17.37%, 10.0x recognition-only; q2nc1 238, WER7.95%,
  10.909x recognition-only. One of 4 runner replicas non-VNNI; remaining 3
  intentionally skipped because hardware not target. No transcript logs.
- Full unsigned speaker-conditioned path confirmed on older AMD by
  52914491988 and 52915209680. All three signed AMI cases returned empty
  conditioned decoder; U8 returned real speech. Aggregate older AMD AMI
  2.413x isolated cold native, WER19.81%, cpWER17.27%, correct matched
  speaker words1112/1133 vs same-runner released 2.402x, WER22.26%,
  correct848/1058. Old CPU speed target not met; choose signed native on
  verified VNNI, safe unsigned or stable fallback on AVX2-only, mandatory
  nonempty lexical guard and speech coverage fallback. No universal speed
  claim. Further consider 7-bit reduce_range if older CPU speed is needed.

## Speed, speaker identity, lexical fusion
- 52912004225 Intel Xeon8573C AMI fixed 3 dev clips, native full condition
  + compact draft + diarization: 1/4 batch/joint ~4.0x, 2/1 ~4.36-4.56x,
  4/1 ~4.23-4.57x. Retiming improved chronological WER for nearly all
  variants; actual word and speaker order conserved. Both batch variants
  modestly outperform original decoder thread count; no guarantee across
  CPU. AMD7763 counterpart all empty or 100% WER; reject.
- 52912650405 modern AMD 9V45 MapTask: 2+2 parallel prefill 9.5–10.0x
  cold isolated compared with serial 8.96–9.34x. Adaptive variant same
  because 2 speakers. Retimed WER9.21%,19.21%,18.23%; q2 only <10. Full
  AMI job on AMD7763 all failed signed empty. No broad target claim.
- 52914491988 MapTask 3 fixed, 360s/1161 reference words, same runner
  12.0 full pipeline 3.093x, raw WER17.23%, cpWER51.34%, correct771/970.
  Signed full conditioned retimed 6.079x WER16.62%, cpWER13.44%, correct989/998.
  Original conservative fusion 6.047x WER14.38%, cpWER34.88% correct887/1009.
  New lattice-overlap 6.071x WER15.07%, cpWER26.18%, correct929/999.
  Gap variant identical; no extra exclusive additions. Individual lattice
  WER8.37/12.91/18.71. Same exact raw metrics for unsigned but slower
  3.67x, modern CPU. Choose balanced approach, do not regress attribution
  versus released. Four-person AMI unsigned lattice worse than conditioned
  raw (21.74 vs19.81), use conditional speaker backbone for high overlap.
- Turbo evidence capsule 52915209680: pure unit tests PASS (no crossing
  separator; two-acoustic confirmations, actual time maps, no speaker
  hallucination/deletion). Actual correction gains negligible (2 AMI,
  1 MapTask replacements), cold speed dropped to ~2.15–2.80x. Reject
  Turbo CPU configuration; could be useful with GPU or much faster model.
  Do not call it successful on speed/quality just because unit tests pass.

## Independent recognition
- 52915821951 independently pinned 450M Cohere Transcribe 2 Nano ONNX
  Apache-2.0 community export revision
  6ce832f4e483165db459b89e41fddb5fa764778f, 0.14.0 onnx-asr local runtime,
  no remote audio. Recognition-only native word times preserved, 24/32s
  seam. On Intel 8573C MapTask, 24s WER9.62,12.25,20.65 speed9.377,8.817,6.416
  cold; 32s WER8.79,11.92,21.61 speed9.286,8.737,6.023. On older AMD7763
  AMI 24s WER16.10,25.43,19.16 speed7.328,7.442,7.836; 32s WER16.95,25.86,
  17.44 speed7.085,7.413,7.657. Exact audio hashes recorded. Recognition
  only; no speaker/time queue claim. Independent model attractive as
  targeted corroborator, not a universal replacement. More reliable on
  older hardware than signed Ultra. See https://huggingface.co/istupakov/cohere-transcribe-2.0-nano-onnx.

## Actual waveform speech separation (not just diarization)
- 52916509543, modern AMD 9V74: exact pinned local 19MB ConvTasNet sepnoisy
  (CC-BY-SA-4.0, research only), 245MB MossFormer2 (Apache-2.0).
  Native global Sortformer selected 4-second nonoverlapping windows, 15%
  actual audio budget. Two-source order anchored using exclusive activity
  with >=.2s evidence per voice and >=3dB relative output energy; no reference
  channel entered selection/inference/identity. Official original stereo
  close-mic channels used only as evaluation proxy, not perfect clean stems.
  q2 2 windows/8s, no confident assignment; explicitly retain unresolved.
  q3 4 windows/16s, TasNet4 assigned all agree with reference permutation
  proxy; SI-SDR improvement9.229/9.487/13.555/1.861dB. q4 4 windows/16s,
  TasNet2 assigned both agree, improvements11.419/12.138dB, other 2
  unresolved. Total 6 confidently assigned out of 10, all agreement,
  average assigned SI-SDRi9.615dB. TasNet separation inference 0.891,
  1.859,1.687s for 8/16/16s; model load .094s. MossFormer slower
  24.7–49.2s for same selected audio, reject CPU path despite some stronger
  separation. Actual ASR recovery still pending. SI-SDR not WER.
  Source model license/attribution must be verified before distribution:
  https://huggingface.co/iamdgarcia/ConvTasNet_Libri2Mix_sepnoisy_16k-onnx
  https://huggingface.co/mhavo/mossformer2-ss-16k-onnx

## Active runs (inspect before repeating)
1. 52917334753 risk-budget hybrid, commit e1a6d494686c4736cc5a231f99620e9402b70fcc, AMI
   job163828912501 and MapTask163828912084 underway. RISK123:
   actual native draft+diarization 2+2 parallel + conditioned only in
   predicted overlap/ambiguous word/uncovered voiced-turn regions,
   .20/.35 context-inclusive budget. Native model CPUID signed/unsigned
   selection. Full word-conserving lattice + heuristic Viterbi speaker
   sequence path, explicit unclear state and native lexical anchors.
   Compare same-runner raw WER, cpWER, speaker matched counts, total cold
   speed and per-case failures. If no lexical output despite selected
   verification, report failure, not pass. No holdout tuning.
2. 52917759769, commit 68d1384f147a147bcedd9a73fa70d12275768864, job163830302959 underway.
   SEP_ASR123 actual separated overlap ASR recovery: Nano primary + two-thread
   diarization concurrent; bounded two-speaker waveform separation; only
   confident source IDs, actual Nano native word intervals and independent
   Zipformer onsets corroborated, then word-conserving speaker path.
   No stereo ref enters candidate, no fabricated word confidence.
   Compare relative mixed primary, actual cold processing, WER and speaker.
   If library/API failures, fix exact pin and re-run; report all failures.

## Further priorities
- Need meaningful raw WER improvement on difficult clips, not only
  CPWER/speaker labels. Most remaining errors deletions / overlap.
  Evaluate actual separation-based recovery and risk-driven hybrid first.
  Try Nano selective capsule if useful; modern hardware scope measured,
  older fallback robust. Consider exact reduced-range weights and
  conditioned feature reuse only if measured beneficial, no large
  redundant experiments. For GPU path need actual authorized executor,
  do not fabricate. New language packs unchanged. 
- No release until independent heldout frozen corpus, actual production
  long recording queue, paired repeat same hardware, individual sample
  failures and speaker attribution, Windows install/update/recovery and
  live signed launch gates. Keep 12.0 rollback. 
