"""Candidate: English multi-speaker Efficient gets bounded local verification.

Severe gaps retain full-window recovery. Smaller unresolved gaps are still
reported by Threadmark's existing final speech audit; no detected speech or
primary words are removed. Thorough uses the original independent verifier.
"""
def eligible(start,stop,words,gaps):
    if stop-start<12 or len(words)<5 or not 1<=len(gaps)<=3:return False
    lengths=[b-a for a,b in gaps]
    if any(not 1.9<=l<=7.5 for l in lengths) or sum(lengths)>min(11.,.33*(stop-start)):return False
    scores=sorted(w.get("probability",0) for w in words)
    if scores[len(scores)//2]<.60:return False
    return True
