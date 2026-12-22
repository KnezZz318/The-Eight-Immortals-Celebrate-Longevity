"""Bounded inversion of two independently observed saturation knees (P15).

No global gain, EQ, or replacement of the original phase.  A softplus map
models the approach to either observed rail. At saturation the map is
effectively many-to-one, so a bounded local waveform continuation supplies
a candidate. Its amplitude is an estimate, not a measured ADC transfer.
"""
import numpy as np

def _inverse(y, rail, width):
    # Inverse of the one-sided soft clamp rail - w*softplus((rail-x)/w).
    u=np.maximum((rail-y)/width, .44)
    return y - width*np.log1p(-np.exp(-u))

def _side(a,threshold,rail,knee,unit,sr):
    # a has its working sign facing up. y=rail can include codec ripple.
    # Find connected, reliably saturated excursions, close tiny holes only.
    count=len(a)
    start=threshold-.054*unit
    flag=a>=start
    holes=(a[1:-1]>start-.038*unit)&flag[:-2]&flag[2:]
    flag[1:-1]|=holes
    edges=np.flatnonzero(np.diff(flag.astype('i1'),prepend=np.int8(0),append=np.int8(0)))
    left=edges[::2];right=edges[1::2]
    if not len(left):return np.zeros_like(a)
    span=right-left
    k=np.maximum.reduceat(a,edges[edges<count])[::2]
    keep=(span>=max(3,round(.000073*sr)))&(span<=.0035*sr)&(left>6)&(right<count-6)&(k>=threshold-.005*unit)
    left=left[keep];right=right[keep];height=k[keep]
    if not len(left):return np.zeros_like(a)
    # Endpoints sit below the unstable part of the inverse.
    l=left-1; r=right
    L=r-l
    lo=_inverse(a[l],rail,knee); hi=_inverse(a[r],rail,knee)
    # The two shoulders constrain the slope, even when the plateau itself
    # has lost all useful derivative information.
    def slope(p,step):
        z=_inverse(a[p],rail,knee)
        d1=(z-_inverse(a[p+step],rail,knee))
        d2=(z-_inverse(a[p+2*step],rail,knee))*.5
        d4=(z-_inverse(a[p+4*step],rail,knee))*.25
        base=.28*d1+.41*d2+.31*d4
        d6=(z-_inverse(a[p+6*step],rail,knee))/6
        width=np.clip((L-21)/39,0,1)
        return np.clip(base*(1.-.82*width)+(.64*d6+.36*d4)*.82*width,0,.24*unit)
    u=slope(l,-1);v=slope(r,1)
    # Limit overshoot when a sharp preceding click abuts a long sustain.
    limit=np.minimum(1.,(5.8*unit)/(L*(u+v)*.5+1e-12))
    tlen=L*44100/sr
    trust=np.interp(tlen,[0,4,8,14,27,58,90,155],[.05,.42,.85,.96,.97,.97,.88,.0])
    trust*=np.clip((height-threshold+.006*unit)/(.033*unit),0,1)
    y=np.zeros_like(a)
    # Vectorise active runs only. Storage is bounded by the current block.
    for j in range(1,int(L.max())):
        k=L>j
        idx=l[k]+j
        h=j/L[k]
        lin=lo[k]+(hi[k]-lo[k])*h*h*(3-2*h)
        rise=h*(1-h)*L[k]*limit[k]*(u[k]*(1-h)+v[k]*h)
        # preserve parabolic curvature, and a smooth cap on extrapolated height
        arc=lin+1.12*rise/np.sqrt(1+(.50*rise/unit)**2)
        raw=a[idx]
        known=_inverse(raw,rail,knee)
        y[idx]=(known-raw)*(1.-trust[k])+trust[k]*np.maximum(arc-raw,-.022*unit)
    return y

def restore(x,pos=.70,neg=.54,sr=44100):
    """Return a same-length floating candidate. pos/neg are rail magnitudes.

    Defaults are P15's lower censor thresholds; the histogram modes are
    about 0.734 and 0.570. Other thresholds rescale the shoulder model.
    """
    if not (pos>0 and neg>0 and sr>0):raise ValueError('positive threshold magnitudes and sample rate required')
    a=np.asarray(x,dtype=np.float32)
    if a.ndim!=1:raise ValueError('expected mono input')
    if len(a)<16:return a.copy()
    out=a.copy()
    unit=(float(pos)+float(neg))/1.24
    pad=max(16,int(.004*sr))
    step=max(1,int(10*sr))
    # Edge estimates cannot support content above the source passband.
    # Constrain ONLY the correction, never filter the underlying recording.
    t=np.arange(-24,25)
    cutoff=min(.285,12500/sr)
    h=2*cutoff*np.sinc(2*cutoff*t)*np.kaiser(len(t),8.)
    h=(h/h.sum()).astype(a.dtype)
    pad+=len(h)//2
    for i in range(0,len(a),step):
        b=max(i-pad,0);e=min(i+step+pad,len(a));s=slice(i-b,min(i+step,len(a))-b)
        z=a[b:e]
        delta=_side(z,pos,pos+.034*unit,.018*unit,unit,sr)
        delta-=_side(-z,neg,neg+.030*unit,.018*unit,unit,sr)
        out[i:i+step]+=np.convolve(np.pad(delta,(24,24)),h,mode="valid")[s]
    return out
