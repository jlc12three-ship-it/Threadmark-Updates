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
