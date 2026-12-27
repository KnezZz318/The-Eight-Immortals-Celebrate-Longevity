"""Constrained multiresolution declipping for decoded P15 mono at original gain.

Use 12–15 s chunks with at least 0.25 s of real context at both ends.
Keep float headroom until final mastering. No normalization or limiting here.
"""
import math
import numpy as np
from scipy import ndimage
import torch


def _bounds(x):
    """One-sided constraints with AAC undershoot and overshoot tolerance."""
    lower, upper = x.copy(), x.copy()
    for sign, rail, cap in ((1, .70, 3.50), (-1, .54, 3.20)):
        a = sign*x
        hot = a >= rail - 2e-7
        if not hot.any():
            continue
        # An exact digital ceiling has no AAC ripple.
        hard = np.count_nonzero(a == a.max()) > max(4, len(a)*.001)
        if hard:
            hot = hot & (a == a.max())
            lo, hi = a.copy(), np.maximum(a, cap)
        else:
            # Admit short dips between two over-threshold samples. Farther
            # inside the unclipped range we keep the decoded waveform exactly.
            bridge = ndimage.maximum_filter1d(hot, 5, origin=2)
            bridge &= ndimage.maximum_filter1d(hot, 5, origin=-2)
            hot |= bridge & (a >= rail-.065)
            # A soft knee may start just below the rail. Only a 3-sample
            # neighborhood of a detected plateau can use this small margin.
            shoulder = ndimage.maximum_filter1d(hot,7) & ~hot & (a>rail-.035)
            margin = .05*np.exp((a[shoulder]-rail)/.035)
            if sign>0:
                upper[shoulder] += margin
            else:
                lower[shoulder] -= margin
            lo = a - np.clip((a-rail-.015)*.78, 0, .085)
            hi = np.maximum(a, cap)
        if sign > 0:
            lower[hot], upper[hot] = lo[hot], hi[hot]
        else:
            lower[hot], upper[hot] = -hi[hot], -lo[hot]
    return lower, upper


class _Scale:
    """Tight Hann analysis and its adjoint on the valid interior."""
    def __init__(self, x, n, sr, weight):
        self.n, self.hop, self.weight = n, n//4, weight
        self.win = torch.hann_window(n, device=x.device) / math.sqrt(1.5)
        f = torch.arange(n//2+1, device=x.device, dtype=x.dtype) * (sr/n)
        self.shape = (1. + (f/2250.)**1.6).clamp(max=10.)
        q = x.unfold(0,n,self.hop)
        self.power = ((q*self.win).square().mean(1,keepdim=True)).clamp_min(1.e-4)

    def add_gradient(self, v, g, radius, p, share):
        n, hop = self.n, self.hop
        z = torch.fft.rfft(v.unfold(0,n,hop)*self.win, norm="ortho")
        e = z.real.square().addcmul_(z.imag,z.imag)
        # Overlapping groups along time and frequency. Boundary cells retain
        # their own energy instead of seeing a wrapped or zero-filled neighbor.
        e2 = e.clone()
        for dim, c in [(0, .32*share),(1,.18*share)]:
            delta = torch.diff(e,dim=dim)
            e2.narrow(dim,0,delta.size(dim)).add_(delta,alpha=c)
            e2.narrow(dim,1,delta.size(dim)).sub_(delta,alpha=c)
        # Reweight at every iterate. Large, persistent groups have little
        # penalty. Weak components receive a larger step towards zero.
        # The complex STFT is recalculated from the new time signal each pass.
        den = (self.power * radius**2) * self.shape
        grad = (1. + e2 / den).pow_(-p)
        frames = torch.fft.irfft(z*grad,n=n,norm="ortho") * self.win
        for k in range(4):
            u = frames[k::4].reshape(-1)
            g[k*hop:k*hop+u.numel()].add_(u, alpha=self.weight)


@torch.inference_mode()
def _solve(x, sr, device, steps, *, scales=((1024,.22),(2048,.45),(4096,.33)),
           r0=.90, r1=.05, beta=.90, rate=1.05, p=1.10, share=.4):
    pad = max(n for n,_ in scales)
    lo, hi = _bounds(x)
    def extend(z):
        return np.pad(z,(pad,pad+(-len(x))%(pad//4)),mode="reflect")
    def tensor(z):
        return torch.as_tensor(extend(z),device=device,dtype=torch.float32)
    a, b, curr = tensor(lo), tensor(hi), tensor(x)
    levels = [_Scale(curr,n,sr,w) for n,w in scales]
    prev, grad = curr, torch.zeros_like(curr)
    for it in range(steps):
        t = it/max(1,steps-1)
        radius = r0 * (r1/r0)**t
        v = curr + (curr-prev)*min(beta,it/(it+3))
        grad.zero_()
        for level in levels:
            level.add_gradient(v,grad,radius,p,share)
        prev, curr = curr, torch.clamp(v - rate*grad,min=a,max=b)
    wet = curr[pad:pad+len(x)].cpu().numpy().copy()
    # Round off extreme extrapolations before reaching the solver bounds.
    # This only bends restored peaks. Never attenuate a reliable input sample.
    for sign, knee, span in ((1,1.75,.62),(-1,1.55,.55)):
        m = (sign*wet>knee) & (sign*wet>sign*x)
        soft = knee + span*np.tanh((sign*wet[m]-knee)/span)
        wet[m] = sign*np.maximum(sign*x[m],soft)
    return wet


def restore(x, sr=44100, device='cuda', strength=1.0, steps=80):
    """Return a 1-D float32 mid signal. strength is a dry/wet ratio in [0,1]."""
    x = np.asarray(x,dtype=np.float32)
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("expect a finite 1-D signal")
    if not (0 <= strength <= 1) or not (sr > 0 and np.isfinite(sr)):
        raise ValueError("expect strength in [0,1] and positive sample rate")
    if not isinstance(steps,(int,np.integer)) or steps < 0:
        raise ValueError("expect a nonnegative iteration count")
    if len(x)<8 or strength==0 or steps==0 or (x.max()<.70 and x.min()>-.54):
        return x.copy()
    wet = _solve(x,sr,device,steps)
    if not np.isfinite(wet).all():
        raise FloatingPointError("non-finite reconstruction")
    return wet if strength==1 else x + np.float32(strength)*(wet-x)
