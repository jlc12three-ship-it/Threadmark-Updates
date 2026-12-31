"""Research only: level speech dynamics without moving or deleting samples."""
import numpy as np

def balance(audio,rate=16000):
    x=np.asarray(audio,dtype=np.float32)
    frame=rate//50
    n=len(x)//frame
    if n<100:return x
    a=x[:n*frame].reshape(n,frame)
    power=np.sqrt(np.mean(a*a,axis=1)+1e-10)
    # ~1 s robust contextual envelope; percentile prevents a click from
    # determining gain for a whole phrase. All original samples survive.
    padded=np.pad(power,(25,25),mode="edge")
    window=np.lib.stride_tricks.sliding_window_view(padded,51)
    envelope=np.quantile(window,.8,axis=1)
    target=max(.018,float(np.quantile(power,.85)))
    gain=np.clip(np.sqrt(target/np.maximum(envelope,.0018)),.55,3.2)
    # Keep stationary very quiet background unchanged, smooth gain changes,
    # and never clip a strong voice. No voice identity used here.
    gain=np.where(envelope<.002,gain*.0+1.,gain)
    gain=np.convolve(np.pad(gain,(7,7),mode="edge"),np.ones(15)/15,mode="valid")
    centers=(np.arange(n)+.5)*frame
    gain=np.interp(np.arange(len(x)),centers,gain).astype(np.float32)
    gain=np.minimum(gain,.98/np.maximum(np.abs(x),1e-7))
    return np.asarray(x*gain,dtype=np.float32)
