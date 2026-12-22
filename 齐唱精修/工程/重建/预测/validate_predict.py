"""Repeatable CPU-only checks on synthetic clips and a few P15 passages.

The random-phase surrogates are tests, not uncorrupted copies of the tape.
The clean signal is known only for the synthetic tests.
"""
import time
from pathlib import Path
import json
import numpy as np
from scipy import signal
from predict import restore

d = Path(__file__).resolve().parent
sr = 44100
source = np.memmap(d.parents[3]/'精修混音版/工程/before.f32',dtype='<f4',mode='r')


def excerpt(a,b):
    return np.array(source[round(a*sr):round(b*sr)])


def power_db(y,x):
    return float(10*np.log10(max(1.e-14,np.mean(y*y))/max(1.e-14,np.mean(x*x))))


def clipped(x,target):
    a,b = 0,8
    for _ in range(30):
        scale = (a+b)/2
        v = x*scale
        if np.mean((v>=.7)|(v<=-.54))>target:
            b=scale
        else:
            a=scale
    return v.astype('f'),v.clip(-.54,.70).astype('f')


def references():
    rng=np.random.default_rng(345)
    w=np.arange(sr)/sr
    def phase(f):
        return f*w*2*np.pi+.25*np.sin(2*np.pi*5.14*w)
    y=np.sin(phase(201))*.5+np.sin(3*phase(201))*.18+np.cos(5*phase(201))*.07
    y2=np.sin(phase(207))*.41+np.sin(2*phase(207))*.3+np.sin(3*phase(207))*.08
    y3=y+y2+.18*np.sin(phase(765))+.04*np.cos(phase(3267))+.007*rng.normal(size=len(w))
    yield y
    yield y+y2
    yield y3
    for i,a in enumerate([128,318,429,440,615,673,769,889,1018]):
        x=excerpt(a,a+1)
        y=signal.sosfiltfilt(signal.butter(4,[120,4900],fs=sr,btype='bandpass',output='sos'),x)
        z=y+.5*np.roll(y,1257)
        f=np.fft.rfft(z)
        f=np.abs(f)*np.exp(1j*np.random.default_rng(i).random(len(f))*np.pi*2)
        yield np.fft.irfft(f)


def main():
    summary={}
    # Synthetic surrogate controls with known original waveforms.
    for fraction in (.2,.3,.4):
        scores=[]
        for x in references():
            v,z=clipped(x,fraction)
            y=restore(z)
            assert y.shape==z.shape and y.dtype==np.float32
            assert np.isfinite(y).all()
            assert np.array_equal(y[(z<.70)&(z>-.54)],z[(z<.70)&(z>-.54)])
            scores.append(power_db(z-v,y-v))
        summary['synthetic_'+str(fraction)]=dict(median_error_improvement_db=float(np.median(scores)),
                                                individual_db=scores)
    # Real programme: clip occupancy and output level only, no ground-truth scores.
    real=[]
    for a,b in [(434,437),(670.52,674.52),(695.76,700.76),(767,771.4),(70,74),(888,890),(47,50)]:
        x=excerpt(a,b)
        t=time.perf_counter()
        y=restore(x)
        elapsed=time.perf_counter()-t
        assert np.isfinite(y).all() and x.shape==y.shape
        assert np.array_equal(y[(x<.65)&(x>-.49)],x[(x<.65)&(x>-.49)])
        real.append(dict(start=a,end=b,seconds_cpu_wall=elapsed,
                         fraction_over_rails=float(np.mean((x>=.7)|(x<=-.54))),
                         fraction_changed=float(np.mean(y!=x)),peak=float(abs(y).max()),
                         level_delta_db=power_db(y,x)))
    summary['source']=real
    (d/'prediction_checks.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    for key,s in summary.items():
        if key!='source':
            print(key,round(s['median_error_improvement_db'],3))
    print('real samples',len(real),'wall time',round(sum(v['seconds_cpu_wall'] for v in real),3))


if __name__=='__main__':
    main()
