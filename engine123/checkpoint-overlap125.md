# Threadmark overlap investigation — 12.5 research (not a release)

Goal: automated English Rapid mixed-mono overlap chronological D+S <=25% AND time-matched speaker-attributed overlap miss <=25%; final independent corpus gates >=5x actual desktop queue, <10% raw WER, speaker non-regression. Stable signed 12.0, all non-English paths and Astropatch unchanged. No user corrections counted. Six fixed mixed-mono development clips only; AMI 459 overlap reference words/1343 total, MapTask 180/1161 total. Timings are native research pipelines on Windows CI, not desktop queue.

## Consolidated 12.4 run 52930261486
Both jobs finished failure **after** successful RAWPAIR124 and PRIMER124 paired outputs: adaptive and TasNet score path threw NameError due to wrong local replacement argument names. Do not count those missing variants as successful. Fixed locally + committed in 12.5. Raw activity + gap plan + batch size 2 yield:
| corpus | variant | total WER | overlap D+S | speaker miss | pipeline speed | exclusive attributed words |
|---|---|---:|---:|---:|---:|---:|
| AMI | same-run baseline | 21.59% | 42.92% | 52.51% | 14.95x | 778 |
| AMI | raw batch 1 | 21.89% | 39.87% | 44.66% | 9.83x | 782 |
| AMI | raw batch 2 | 21.74% | 39.65% | 42.92% | 10.52x | 782 |
| MapTask | same-run baseline | 14.81% | 37.78% | 43.89% | 9.73x | 839 |
| MapTask | raw batch 1 | 14.99% | 38.33% | 55.56% | 7.92x | 830 |
| MapTask | raw batch 2 | 15.07% | 38.89% | 53.33% | 8.15x | 830 |

Rates are micro-aggregates across 120-second clips, elapsed 360s/total measured wall. Speed differs substantially from earlier hosted runs; do not advertise the peak. AMI baseline/variant attributable overlap 218 -> 262 (44 more correctly timed+attributed); MapTask 101 -> 84 (17 fewer). Reject global reassignment. Primed target experiment weaker than full baseline on both corpora: best AMI lexical D+S 42.27%, speaker miss 58.17%, 13.09–14.06x (different variants); MapTask best D+S 41.67%, speaker miss 58.89%, 8.40x. No consistent improvement. Primers are not proven.

## 12.5 paired experiment run 52931983246
Branch verify/threadmark-125-packed-targets commit b6d47a07cf44512e77eff88edd72afd5f612e3d9.
Common baseline .20, direct improved raw-activity batch 2, targeted single-voice packs 40% reserved audio cap with same voice optional enrollment/guards, hard/primed/soft-primed, adaptive and TasNet retained source reads; same baseline words and speaker IDs preserved by local additive and anchored fusion; score each variant independently. Measure actual base + each incremental cost. Export only anonymized development token equality IDs + exact source clocks and labels, not source audio/transcript/embeddings; integrity-chunked EVIDENCE125. Diagnostic optimistic coverage from all actual observations is not output WER or an automatic candidate. Need complete Windows native runs, recover logs and replay multiview125.py under explicit conservative combined cost; use score by corpus, not only aggregated total. No promotion unless gates satisfied.

Local tests: packed_target_plan, evidence roundtrip anonymized metrics, local_overlap_fusion, multiview125 synthetic invariants PASS; Python compile PASS. Rust compile/test passed both Windows jobs; model provisioning and acoustic inference pending. No desktop qualification/installation/update performed.

Failure decomposition: AMI batch2 197 speaker-attributed misses, 176 despite correct activity; 146 lexical misses despite correct activity, 20 lexical misses without activity. MapTask baseline 79 speaker misses, 76 with correct activity; 59 lexical misses despite correct activity. Focus is acoustic recovery, not more overlap alerts. replay_gate125.py adds fixed ten-policy paired corpus checks; require <baseline both overlap rates, no WER or exclusive speaker regression and >=5x min native clip speed. This is only the development gate.
