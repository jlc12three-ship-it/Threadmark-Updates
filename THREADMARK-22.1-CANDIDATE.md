# Threadmark 22.1 — research candidate checkpoint

**Status: research only; not an installer, desktop release, or signed automatic update.**

- Frozen engine source: `77f8341dc54547979e79fcc6c0efb5d4af254ff9`.
- Windows research workflow: [52986576170](https://github.com/jlc12three-ship-it/Threadmark-Updates/actions/runs/52986576170), successful.
- Development benchmark: overlapping-word timed attribution miss 34.74%, overlap lexical deletion/substitution 35.21%, raw WER 18.21%; staggered queue 8.74× real time. These are research-corpus measurements, not independently qualified desktop performance claims.
- Production signed feed remains at 12.0. Keep the preceding installer and signed update notices intact; do not change Astropatch or other language routes.

## Required before desktop distribution

1. Freeze case-independent calibration and qualify on a genuinely independent recording set; check speed, raw WER, overlap attribution, exclusive speech and long recording behaviour.
2. Integrate the verified route with the English desktop queue, licensing-compliant optional model provisioning, speaker/timestamp mapping, bounded memory, cancellation and existing fallback. Preserve other languages.
3. Run desktop queue, GUI install/update, offline/recovery, rollback and data preservation tests. Keep the experimental mode separate unless stable release gates pass.
4. Build production Setup.exe and delta, record exact SHA-256 hashes, verify signatures and independently exercise the live update path. No recording, transcript, credential or external model weights are part of this checkpoint.

Targets for final release: ≥5× multi-speaker throughput and <10% raw WER; overlap targets ≤25% measured consistently. This checkpoint does not satisfy those quality gates.
