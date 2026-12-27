"""Produce aligned, limited changes to R1 using evidence from the P15 waveform."""
import numpy as np
from scipy.fft import rfft,irfft
from scipy.ndimage import gaussian_filter1d as sm, maximum_filter1d as hold
from scipy.signal import sosfilt
from gpu_restore import restore
from learn import predict
SR=44100
N=4096
H=512
TILE=524288
PAD=49152
TOTAL=45336564
W=np.hanning(N+1)[:-1].astype('f')
F=np.fft.rfftfreq(N,1/SR)
M=int(np.searchsorted(F,9000))
F=F[:M]
KW=np.array([[1.5308412300503476,-2.650979995154729,1.1690790799215869,1.,-1.6636551132560204,.7125954280732254],[1.,-2.,1.,1.,-1.9891696736297957,.9891990357870394]])
def level(y):
 return 10*np.log10(max(1e-15,np.square(sosfilt(KW,y,axis=0)).sum(1).mean()))-.691
def match(y):
 return (y*10**((-16.-level(y))/20.)).astype('f')
def smooth(z):
 return sm(sm(z,1.65,axis=1),1.75,axis=0)
def ease(x):
 return .5-.5*np.cos(np.pi*np.clip(x,0,1))
def trans(x):
 p=np.pad(x,(N,N+-len(x)%H),mode='reflect')
 return rfft(np.lib.stride_tricks.sliding_window_view(p,N)[::H]*W)[:,:M].copy()
def synth(z,n):
 y=irfft(np.pad(z,((0,0),(0,N//2+1-M))))*W/(.375*N/H)
 o=np.zeros(n+2*N+-n%H,'f')
 for k in range(N//H):
  v=y[k::N//H].ravel();o[k*H:k*H+len(v)]+=v
 return o[N:N+n]
def db(x):return 10*np.log10(np.maximum(x,1.e-12))

def changes(src,base,start,models,device,iterations):
 # Only the supported change in the original mixture is applied to R1.
 # Smooth complex transfer ratios, rather than copying in a second waveform.
 alg=restore(src,device=device,steps=iterations)
 pred=np.median([predict(net,src,device) for net in models],axis=0) if models else None
 x=trans(src);z=trans(base.mean(1));p=smooth(abs(x)**2)
 f=np.arange(len(x))*H-N//2
 t=(f+start)/SR
 # Normalize out global gain growth. Protect board transients, tiny or silent bins,
 # the announcer, the short repaired dropout and the reference sanxian interlude.
 rail=((src>=.70)|(src<=-.54)).astype('f')
 occ=np.interp(f,np.arange(0,len(rail),H),np.add.reduceat(rail,np.arange(0,len(rail),H))/H)
 conf=ease((sm(occ,3)-.074)/.225)
 hs=(abs(x[:,360:660])**2).sum(1)
 hit=np.maximum(ease((db(sm(hs,.8))-db(sm(hs,5))+.1)/4.2),ease((db(hs/(N*N*.1875))+25)/12))
 keep=(1.-.89*sm(hold(hit,4),1.35))*conf
 keep*=ease((t-64.7)/.58)*ease((1025.6-t)/1.35)
 for a,b in [(84.73,84.94),(764.22,766.89)]:
  keep*=1-ease((t-a+.12)/.12)*ease((b+.12-t)/.12)
 shape=np.interp(F,[0,128,215,400,840,1510,2700,4200,5650,7310,8900],[0,0,.19,.39,.59,.88,1,.94,.64,.15,0])
 mask=keep[:,None]*shape*ease((db(p/(N*N*.1875))+67)/17.)
 def transform(y):
  Y=trans(y)
  raw=smooth((Y*x.conj()).real)+1j*smooth((Y*x.conj()).imag)
  q=smooth(abs(Y)**2)
  cc=np.clip(abs(raw)**2/((q+.001)*(p+.001)),0,1)
  band=slice(16,390)
  lift=sm(db(q[:,band].sum(1)+.1)-db(p[:,band].sum(1)+.1),10)
  # Restrict both enhancement and phase changes. Ignore uncertain reconstruction.
  change=np.clip(db(q+.002)-db(p+.002)-lift[:,None],-6.5,2.9)
  phase=np.clip(np.angle(raw),-.22,.22)
  return ((change*np.log(10)/20+1j*phase)*(.24+.76*cc)).astype('complex64')
 a=transform(alg)
 b=transform(pred) if pred is not None else np.zeros_like(a)
 consensus=(.54*a+.46*b)*(.34+.66*np.exp(-abs(a-b)*3.2)) if models else a*.65
 def output(h,wet):
  delta=z*np.expm1(h*(mask*wet).astype('f'))
  return synth(delta,len(src))
 return np.stack([output(a,.82),output(b,.82),output(consensus,.76)])

def tile(k,src,mix,models,device,iters):
 a=k*TILE;b=min(a+TILE,len(src))
 i=max(0,a-PAD);j=min(len(src),b+PAD)
 y=changes(src[i:j],mix[i:j],i,models,device,iters)
 assert y.shape==(3,j-i) and np.isfinite(y).all()
 return y[:,a-i:b-i].copy()
