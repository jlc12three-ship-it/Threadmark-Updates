# Threadmark 12.0 research checkpoint — 31 Dec 2026
Goal active: English shared-mic multi-speaker >=5x audio/wall and <10% raw word error, representative independently held-out corpus incl interruptions/overlap. Not achieved. Do not update Astropatch or other languages; preserve existing user data/appearance and only advance signed Threadmark when production gates pass.

## Release
11.9 live signed and independently verified (installer SHA256 823c3ee5b77fb4f9a78769a6ce812c73b769a135ba1cfb5bcbb4aff0d54f4345, delta 11.8->11.9 SHA256 4b7edeb6ef01088fd47e4573781b690a25ab9fc772617a8e99173b13dd533c3d).
12.0 candidate: overlap original speaker vector extraction with ASR (no memo cache); bounded two-context native gap repair for English Rapid Efficient multi-speaker, preserve all primary words and flag unresolved gaps, severe gaps still original verifier. New 2 small source modules, no external weights. All 7 paired tests passed on Actions run 52903271756, commit e1613d3a8c85307e8c10d43dc9545dc4ab6aabc6. Paired 5 meeting clips (720s, 2066 human words): wall 413.368->277.81 seconds; speed 1.742->2.592x; edits 442->441; WER 21.394->21.345%; correctly attributed matched words unchanged 1362. Solo and Italian outputs exact. On easy clip earlier separate voice prefetch test 5.498x / 15.68% WER exact. Different runners vary so compare within paired tests only.

## Outstanding jobs (must inspect)
- 52903888183 (commit 029d268915b19b8a3155ef92d9460113aa3c0e7e): 7-minute real long meeting and explicit count/Thorough parity. LONG120 logs.
- 52903947265 (commit 4386a11f58bebb02c7d1754e52e5fd36704f0501): actual production Windows installer, delta, recovery and queue. Must pass both jobs AND long/Thorough before staging, publishing/signing. Source in engine120/build120.py etc. Adapt engine119/publish_template.yml,live_template.yml, verify_live_119.py for 12.0, exact package run ID. 11.9 channel commit 52c33e5a7c63ded130f6b5aba077eae0727953b9. Verify live 11.9->12.0 existing update; no Astropatch touches.
- 52903741475 (commit 6c4f30aeab4e97a59a4feebc11d4d196aa9c4cb8): actual AMI four close-mic recognition-only diagnostic. HEADSET120 logs. NOT marketing scope.

## Completed research
52901335282: local gap ablation and two native views (major hard case speed); gain and serial scheduling reject.
52901495854: alternate v2 English ASR reject due worsened WER on most real meetings.
52902273095: exact prefetch+memo vs baseline, all five pass; memo 0 hits so discarded; prefetch retained.
52902424715: Zipformer ~29-33x recognition-only at 21-31% WER; no product claim.
52902561230: 3 fixed heldout excerpts complete exact; one clip too little reference speech, solo sample length invalid. Combined fixed test used separate time interval and valid solo fixture.
52903151977: independent rapid+Zipformer two-view recovery on local mixed/separated audio; 0 accepted additions on all three meetings, added 11-30s, reject automatic path. Aggregate 243 deletions, 196 (80.7%) during actual overlap; overlap recovery main accuracy priority.

## Next
Goal active. Prioritize real quieter overlapping voice recovery, using close microphones diagnostic as attainable ASR ceiling. Calibrate on development set, then freeze and test independent heldout corpus. Do not claim universal 5x / under 10% until actual end-to-end data passes; no new deep weights trained yet.

## Update (14:56 Brisbane)
- Long/Thorough run 52903888183 passed: 7-min recording 3.064x → 3.490x; 276→260 errors / 1213 reference, 22.75→21.43%; correctly attributed matched words +16; Thorough exact.
- Package run 52903947265 passed both package and queue. Verified installer SHA256 9f692aa87bf923419f155828c2adc5d75d2c3eab4c793dba6abd1ae26f02afb6 (484959380 bytes); delta 11.9→12.0 SHA256 e2f4a15b53ef1929242617d48c4c94e64358ca9e2506dccfe46b4ec693730263 (456300 bytes). Publish run 52904698347 passed independent installer download; 11.2 bootstrap intentionally retained for old Astropatch. Signed release-index approval commit 219e3a31d24d5f16551246724063c94d98f7977b, signing and live upgrade still to validate.
- Conditioned ASR Rust harness run 52904443297, commit cc0ba5668d848ccc12cbcf5709506d9fa22618fd, research only. Pinned altunenes/parakeet-rs model revision c0b45070b59cbd8f7a17ed623c6c51486a899d1c, crate =0.6.0. External developer reports 15.6% cpWER on AMI test meetings and ~7.8x on M3 on a single recording; do not treat as our results. Source https://altunenes.github.io/posts/multitalker/. Measure on real mono same recordings, cpWER and segment order WER separately. Model trained on AMI training subset; independent model qualification must use verified official test splits and other corpus. No model integration until real evidence.
- Close-mic test mirror returned 404 for individual headsets; changed to official Edinburgh mirror, rerun 52904582080, commit ba8f15de72b581b0b310ae2ad3e561f6c729e3d1. Do not claim a result until logs.
- Sign run 52904864729 passed. Local Ed25519 verification of from-11.9.release matches exact 12.0 delta; from-12.0.release verified no update. Live upgrade run 52904947938 commit 1a3933be3089df86fd69a29ca1de1aec511c1b62 in progress. Aggregate all six paired meeting recordings (1140 seconds): speed 2.071→2.863x; WER 21.897→21.378%; 17 fewer edits (718→701 of 3279). Keep target active; not achieved.
- Report code and data generated locally in engine120/report.py + report_data.json. New model crate successfully compiled; actual inference running, no result yet.

## Final 12.0 release gate (14:59 Brisbane)
Live Windows run 52904947938 completed SUCCESS: independently installed actual public 11.9 Setup.exe, checked signed 12.0 notice/delta integrity, original launcher upgraded to 12.0, projects/preferences retained, second launch no redownload. Threadmark 12.0 now live and auto-update verified. User benchmark HTML in Library libfile_30e9627a4908819182f874aeb6abf5e5. No action required on Astropatch.
Close-mic rerun 52904582080: official individual channels downloaded, but crosstalk produced duplicate transcripts. Zipformer channel-permutation WER 138.17% raw, 22.77% with conservative relative energy attenuation; native TDT portion failed alignment, no final ceiling claim. Do not use as marketing or as production feature.
Conditioned model run 52904443297 still in progress at this checkpoint. Inspect results; if runtime/model fails, fix only harness. If quality improves, benchmark pinned quantization and target-speaker kernels on genuinely unseen evaluation data, with independent official test series, long meetings, multi-speaker word ordering and matched attribution. Keep the intended goal active until both target criteria pass; don't touch Astropatch or other languages.
