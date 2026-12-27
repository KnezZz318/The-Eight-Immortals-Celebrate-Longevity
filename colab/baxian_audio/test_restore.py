"""Non-destructive tests. All audio stays in memory.

python -B test_restore.py
python -B test_restore.py --p15 ../p15.raw --legacy-root PATH_TO_LOCAL_PROJECT
python -B test_restore.py --aac   # optional in-memory FFmpeg codec stress tests
The optional raw file is 44.1 kHz, stereo, little-endian float32.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.fft import rfft
import torch

from gpu_restore import restore, _bounds

SR=44100


def rms(v):
    return np.sqrt(np.mean(v.astype(np.float64)**2)+1.e-25)


def db(v):
    return 20*np.log10(np.maximum(v,1.e-12))


def materials(root=None):
    # Same deterministic synthetic control and optional source excerpts as
    # the previous local 18-case experiment. Never use P15 as clean truth.
    t = np.arange(SR)/SR
    ph1 = 2*np.pi*165*t + .51*np.sin(2*np.pi*5.4*t)
    ph2 = 2*np.pi*169.7*t + .41*np.sin(2*np.pi*6.3*t)
    a = sum(w*(np.sin(k*ph1+.3*k)+.73*np.sin(k*ph2-.5*k)) for k,w
            in enumerate([0,.7,.28,.56,.43,.16,.12,.09,.052]))
    a += .48*np.sin(2*np.pi*492*t)*np.exp(-8*(t%.25))
    yield 'Known-beats',a
    if root is None:
        return
    src = np.memmap(Path(root)/'精修混音版/工程/before.f32',mode='r',dtype='<f4')
    snips = [(240.18,.24),(438.03,.32),(47.14,.32),(304.66,.18),(861.92,.12),(908.69,.24)]
    def seq(indices,offset=0):
        out=[]
        for k in range(6):
            start,dur = snips[indices[(k+offset)%len(indices)]]
            v = np.array(src[round(SR*start):round(SR*start)+round(SR*dur)])
            v = signal.sosfiltfilt(signal.butter(3,92,fs=SR,btype='highpass',output='sos'),v).astype('f')
            v = v/(rms(v)+1.e-14)
            v *= signal.windows.tukey(len(v),.15).astype('f')
            out.append(v)
        return np.tile(np.concatenate(out),2)[:SR]
    yield 'Solo+pluck',seq([0,1])+.45*seq([2,3,4,5],2)
    yield 'Mixed',seq([1,0])+.63*seq([0,1])+.59*seq([5,2,4,3])


def examples(root=None):
    for name,a in materials(root):
        for pct in [18,36,48]:
            v = a/np.quantile(np.maximum(a/.734,-a/.57),1-pct/100)
            for mode in ['hard','soft']:
                if mode=='hard':
                    y=np.clip(v,-.570,.734)
                else:
                    y=v-.045*np.logaddexp(0,(v-.734)/.045)+.045*np.logaddexp(0,(-v-.570)/.045)
                    y=signal.sosfiltfilt(signal.butter(3,11600,fs=SR,btype='lowpass',output='sos'),y)
                yield (name,pct,mode),v.astype('f'),y.astype('f')


def spectrogram(x):
    z = np.lib.stride_tricks.sliding_window_view(x,2048)[::512]
    return abs(rfft(z*np.hanning(2048).astype('f')))[:,:420]


def assert_ok(x,y):
    lo,hi=_bounds(x)
    assert y.shape==x.shape and y.dtype==np.float32 and np.isfinite(y).all()
    assert np.all((y>=lo-1.e-6)&(y<=hi+1.e-6))
    assert np.array_equal(y[lo==hi],x[lo==hi])


def simulate(root,device,steps):
    old={}
    if root is not None:
        f=Path(root)/'齐唱精修/工程/重建/人工损坏.csv'
        with f.open(encoding='utf-8-sig') as stream:
            for v in csv.DictReader(stream):
                key=(v['material'],int(v['nominal_percent']),v['model'],v['method'])
                old[key]=(float(v['improvement_dB']),float(v['log_spectral_RMS_dB']),float(v['SDR_dB']))
    scores=[]
    for key,truth,x in examples(root):
        if old:
            assert abs(db(rms(truth)/rms(x-truth))-old[key+('input',)][2])<.002
        y=restore(x,device=device,steps=steps)
        assert_ok(x,y)
        improvement=db(rms(truth-x)/rms(truth-y))
        ref=spectrogram(truth)
        cutoff=ref.max()*1.e-3
        lsd=rms(db(np.maximum(spectrogram(y),cutoff))-db(np.maximum(ref,cutoff)))
        scores.append([improvement,lsd,*old.get(key+('ASPADE',),())[:2]])
        print(*key,'delta SDR / LSD dB, new then historical',np.round(scores[-1],3),flush=True)
    print('means',np.round(np.mean(scores,axis=0),3),flush=True)


def actual(path,device,steps):
    z=np.memmap(path,mode='r',dtype='<f4').reshape(-1,2)
    if str(device).startswith('cuda'):
        torch.cuda.reset_peak_memory_stats(device)
    for t in [78,318,420,508,692,760,1012]:
        x=z[t*SR:(t+13)*SR].mean(1)
        assert len(x)==13*SR
        begin=time.perf_counter()
        y=restore(x,device=device,steps=steps)
        elapsed=time.perf_counter()-begin
        assert_ok(x,y)
        print(t,'13 s input, elapsed %.3f s, peak %.3f, rms change %+.2f dB, residual relative %+.2f dB, unchanged %.2f%%' %
              (elapsed,abs(y).max(),db(rms(y)/rms(x)),db(rms(y-x)/rms(x)),100*(x==y).mean()),flush=True)
    if str(device).startswith('cuda'):
        print('peak allocated MiB',round(torch.cuda.max_memory_allocated(device)/2**20,2))


def aac_case(s):
    """Stress the estimate with synthetic sweeps, noise and a real AAC roundtrip."""
    import subprocess
    t=np.arange(SR*2)/SR
    rng=np.random.default_rng(705+s)
    y=np.zeros_like(t)
    for _ in range([1,3,6][s]):
        base=rng.uniform(135,355)
        f=base*(1+.017*np.sin(rng.uniform(24,44)*t)+.13*np.sin(rng.uniform(2,6)*t))
        ph=np.cumsum(f)*2*np.pi/SR
        phase=rng.uniform(-np.pi,np.pi,10)
        amp=.86+.37*np.cos(t*rng.uniform(8,19)+phase[0])
        y+=amp*sum(np.sin((j+1)*ph+h)/(1+j)**.92 for j,h in enumerate(phase))
    z=rng.standard_normal(len(t))
    noise=signal.sosfilt(signal.butter(3,[750,6900],fs=SR,btype='bandpass',output='sos'),z)
    y+=rms(y)*(.12*noise+.46*np.exp(-20*(t%.31))*np.sin(2*np.pi*579*t))
    y=signal.sosfiltfilt(signal.butter(5,7800,fs=SR,output='sos'),y)
    truth=y/np.quantile(np.maximum(y/.734,-y/.57),[.81,.66,.55][s])
    q=.039
    clipped=truth-q*np.logaddexp(0,(truth-.734)/q)+q*np.logaddexp(0,(-truth-.570)/q)
    clipped=signal.sosfiltfilt(signal.butter(4,9800,fs=SR,output='sos'),clipped)
    u=np.stack([clipped,clipped],axis=1).astype('<f4')
    def ff(args,data):
        return subprocess.run(['ffmpeg','-v','error',*args,'-'],input=data,
                              capture_output=True,check=True).stdout
    a=ff(['-f','f32le','-ar','44100','-ac','2','-i','-','-c:a','aac','-b:a','131k','-f','adts'],u.tobytes())
    b=ff(['-f','aac','-i','-','-f','f32le'],a)
    v=np.frombuffer(b,'<f4').reshape(-1,2).mean(1)
    delay=signal.correlate(v,clipped,mode='valid',method='fft').argmax()
    return truth.astype('f'),v[delay:delay+len(truth)],int(delay)


def codec_test(device,steps):
    for k in range(3):
        truth,x,delay=aac_case(k)
        y=restore(x,device=device,steps=steps)
        assert_ok(x,y)
        active=100*np.mean((x>=.70)|(x<=-.54))
        print('AAC',k,'delay',delay,'rail hits %.2f%%, input SDR %.3f dB, delta SDR %+.3f dB' %
              (active,db(rms(truth)/rms(truth-x)),db(rms(truth-x)/rms(truth-y))),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--p15',type=Path)
    parser.add_argument('--legacy-root',type=Path)
    parser.add_argument('--aac',action='store_true',help='also test AAC using system FFmpeg')
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--steps',type=int,default=80)
    args=parser.parse_args()
    device=args.device
    print('Device',torch.cuda.get_device_name(device) if device.startswith('cuda') else device,flush=True)
    if device=='cpu':
        torch.set_num_threads(2)
    for n in [0,1,7,28,4097]:
        x=np.linspace(-.5,.6,n,dtype=np.float32)
        assert np.array_equal(x,restore(x,device=device))
    x=np.clip(np.sin(np.arange(8731)*.03),-.57,.734).astype('f')
    assert np.array_equal(x,restore(x,device=device,strength=0))
    y=restore(x,device=device,steps=5)
    assert_ok(x,y)
    assert np.allclose(restore(x,device=device,steps=5,strength=.5),.5*(x+y),atol=1.e-6)
    simulate(args.legacy_root,device,args.steps)
    if args.aac:
        codec_test(device,args.steps)
    if args.p15 is not None:
        actual(args.p15,device,args.steps)


if __name__=='__main__':
    main()
