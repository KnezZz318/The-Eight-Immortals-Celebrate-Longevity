"""CPU-only local Janssen prediction for asymmetrically hard-clipped mono audio.

restore() is phase-preserving outside its sample mask. There is no EQ, DC
removal, post-normalisation or replacement audio. The input must be on the
recording's original scale, before high-pass filtering or channel gain.
"""
import numpy as np
from scipy.fft import rfft, irfft
from scipy.linalg import solveh_banded


def _bounds(x, pos, neg, rate):
    """Estimate plateaus including slight codec ripple. Form an initial
    continuation from the two shoulders and per-sample signed bounds."""
    scale = (pos + neg) * .5
    y = x.copy()
    low = x.copy()
    high = x.copy()
    if len(x) < 9:
        return y, low, high
    for sign, rail in ((1, pos), (-1, neg)):
        a = sign*x
        tol = 4e-7*scale
        # Exact digital rails should use an exact mask. Old analog clipping
        # can be softened by encoding: in that case require a flat run.
        over = a >= rail-tol
        hard = (np.count_nonzero(np.abs(a-rail) <= tol) >
                np.count_nonzero(over)*.5)
        if not hard:
            over = a >= rail-.031*scale
            over[1:-1] |= over[:-2] & over[2:] & (a[1:-1] >= rail-.068*scale)
        idx = np.flatnonzero(np.diff(over.astype('i1'), prepend=0, append=0))
        s, e = idx[::2], idx[1::2]
        ok = ((s >= 4) & (e <= len(x)-4) & (e-s <= round(.00225*rate))
              & (e-s >= (1 if hard else max(3, round(.00009*rate)))))
        s, e = s[ok], e[ok]
        if not len(s):
            continue
        if not hard:
            extremes = np.maximum.reduceat(a, np.column_stack((s,e)).ravel())[::2]
            valid = ((extremes >= rail+.006*scale)
                     & (extremes <= rail+.32*scale))
            s, e = s[valid], e[valid]
            if not len(s):
                continue
        width = e-s
        gap = width+1
        # Cubic Hermite bridge, capped near genuine percussive onsets.
        L, R = s-1, e
        dl = np.clip((a[L]-a[L-2])*.5, 0, .28*scale)
        dr = np.clip((a[R]-a[R+2])*.5, 0, .28*scale)
        block = np.repeat(np.arange(len(s)),width)
        p = np.repeat(s-(np.cumsum(width)-width), width)+np.arange(width.sum())
        t = (p-L[block])/gap[block]
        bump = t*(1-t)
        h = (3-2*t)*t*t
        base = (1-h)*a[L[block]]+h*a[R[block]]
        seed = base+bump*gap[block]*((1-t)*dl[block]+t*dr[block])
        cap = rail+scale*2.60*np.minimum(1., 7.2*bump)
        bottom = a[p]
        top = np.maximum(bottom, cap)
        initial = bottom+(.98*scale)*np.tanh(np.maximum(seed-bottom, 0.)/(.98*scale))
        y[p] = sign*np.minimum(initial, top)
        if sign > 0:
            low[p], high[p] = bottom, top
        else:
            low[p], high[p] = -top, -bottom
    return y, low, high


def _ar(fr, p, nfft, window):
    """Batched, diagonally-loaded Yule-Walker via Levinson recursion."""
    ac = irfft(np.abs(rfft(fr*window, n=nfft, axis=1))**2,
               n=nfft, axis=1)[:, :p+1].copy()
    ac /= ac[:, :1]+1e-15
    ac[:, 0] += 2e-6
    a = np.zeros_like(ac)
    a[:,0] = 1.
    err = ac[:, 0].copy()
    for k in range(1,p+1):
        rc = -np.sum(a[:, :k] * ac[:, k:0:-1], axis=1)/err
        rc = np.clip(rc, -.99998, .99998)
        a[:, k] = rc
        if k>1:
            a[:, 1:k] += rc[:,None]*a[:, k-1:0:-1]
        err = np.maximum(err*(1-rc*rc), 1e-8)
    power = np.abs(rfft(a, n=nfft, axis=1))**2
    kernel = irfft(power, n=nfft, axis=1)[:, :p+1]
    return kernel, power, err


def _solve(seed, bounds, p, rounds, window):
    """Each frame estimates a two-sided LPC precision A^T A. Pack its
    unknown-by-unknown block as a narrow band instead of a dense matrix."""
    lo, hi = bounds
    missing = hi > lo
    if not np.any(missing):
        return seed
    nfft = seed.shape[1]*2
    y = seed.copy()
    rows, cols = np.nonzero(missing)
    m = len(rows)
    known = seed.copy()
    known[rows,cols] = 0.
    spectrum = rfft(known,n=nfft,axis=1)
    pairs = []
    for offset in range(1, min(p+1,m)):
        lag = cols[offset:] - cols[:-offset]
        left = np.flatnonzero((rows[offset:] == rows[:-offset]) & (lag <= p))
        if len(left):
            pairs.append((offset,left,rows[left],lag[left]))
    prior = seed[rows,cols]
    floor = lo[rows,cols]
    ceiling = hi[rows,cols]
    for k in range(rounds):
        kernel, power, err = _ar(y,p,nfft,window)
        rhs = -irfft(spectrum*power,n=nfft,axis=1)[rows,cols]
        ridge = np.clip(err[rows]*.09, 1e-5, .0008)
        rhs += ridge*(.7*prior+.3*y[rows,cols])
        mat = np.zeros((min(p+1,m),m), order='F')
        mat[0] = kernel[rows,0]+ridge
        for offset,left,rr,lag in pairs:
            mat[offset,left] = kernel[rr,lag]
        pred = solveh_banded(mat,rhs,lower=True,overwrite_ab=True,
                             overwrite_b=True,check_finite=False)
        y[rows,cols] = np.clip(pred,floor,ceiling)
    return y


def _chunk(x, pos, neg, sr, order=32, rounds=2):
    seed, low, high = _bounds(x,pos,neg,sr)
    if not np.any(high>low):
        return x.copy()
    n = 1024 if sr <= 54000 else 2048
    h = n*3//4
    rim = n-h
    def frames(a):
        z = np.pad(a,(rim,n+(-len(a)-rim)%h),mode='reflect')
        return np.lib.stride_tricks.sliding_window_view(z,n)[::h]
    window = .54-.46*np.cos(2*np.pi*np.arange(n)/(n-1))
    taper = np.ones(n)
    taper[:rim] = np.sin(np.arange(rim)*np.pi/(2*rim))**2
    taper[-rim:] = 1-taper[:rim]
    fr,lo,hi = frames(seed),frames(low),frames(high)
    y = np.zeros(len(fr)*h+rim)
    for j in range(0,len(fr),48):
        band = slice(j,j+48)
        v = _solve(fr[band],(lo[band],hi[band]),order,rounds,window)
        for i,row in enumerate(v,j):
            y[i*h:i*h+n] += row*taper
    y = y[rim:rim+len(x)]
    # A deep gap is underdetermined. Bound the *increment* smoothly to
    # avoid creating secondary flat tops, especially on lossy source audio.
    d = np.clip(y,low,high)-x
    unit = .5*(pos+neg)
    precise = ((np.abs(x-pos)<4e-7*unit) | (np.abs(x+neg)<4e-7*unit))
    lim = (1.75 if np.count_nonzero(precise) > .5*np.count_nonzero(high>low)
           else 1.16)*unit
    d = d/(1+(d/lim)**4)**.25
    return np.where(high>low,x+d,x)


def restore(x, pos=.70, neg=.54, sr=44100):
    """Return a float32 copy with predicted samples only on confirmed plateaus.
    pos and neg are the absolute values of the upper and lower rails."""
    x = np.asarray(x,dtype=np.float32)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError('expected finite mono samples')
    if not np.all(np.isfinite([pos,neg,sr])) or min(pos,neg,sr) <= 0:
        raise ValueError('positive finite rail magnitudes and sample rate required')
    if len(x)<9:
        return x.copy()
    step = 768*256
    pad = 768*2
    out = np.empty_like(x)
    for a in range(0,len(x),step):
        b = min(len(x),a+step)
        u,v = max(0,a-pad),min(len(x),b+pad)
        y = _chunk(x[u:v].astype(np.float64),float(pos),float(neg),sr)
        out[a:b] = y[a-u:b-u]
    if not np.isfinite(out).all():
        raise ArithmeticError('LPC prediction failed')
    return out
