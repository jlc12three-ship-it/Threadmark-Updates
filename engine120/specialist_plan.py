def specialist_plan(start,end,speech,activity):
    """Short English-only native views. Preserve every sample and seam."""
    gaps=[round((b+c)/2,3) for (_,b),(c,_) in zip(activity,activity[1:]) if c-b>=.25]
    out=[]
    while start<end-.0001:
        stop=min(end,start+18.)
        if stop<end:
            choices=gaps[bisect_left(gaps,start+15):bisect_right(gaps,min(start+21,end))]
            if choices:stop=min(choices,key=lambda p:abs(p-start-18))
            if end-stop<6:stop=end
        inside=None
        if speech is not None:
            first=bisect_right(speech,start,key=lambda p:p[1])
            last=bisect_left(speech,stop,lo=first,key=lambda p:p[0])
            inside=speech[first:last]
        out.append((start,stop,inside))
        if stop>=end:break
        start=stop-3.
    return out
