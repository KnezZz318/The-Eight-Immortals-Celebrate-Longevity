"""P15 music-first trial, floating point through the last render."""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import subprocess as sp, re, numpy as np, json, math
from scipy import signal as sig
from scipy.ndimage import gaussian_filter1d as smooth, median_filter
from scipy.fft import rfft,irfft
d=Path(__file__).resolve().parent
root=d.parent
src=root.parent/'八仙庆寿 高质版/176699367-1-160.mp4'
sr=44100
def rms(a):return np.sqrt(np.mean(a*a)+1e-16)
def db(x):return 20*np.log10(abs(x)+1e-12)
def gain(x):return 10.0**(x/20)
def filt(x,typ,hz,n=2):
 return sig.sosfiltfilt(sig.butter(n,hz,fs=sr,output='sos',btype=typ),x).astype('f')
def meter(f):
 t=sp.run(['ffmpeg','-nostats','-hide_banner','-i',str(f),'-vn','-af','ebur128=peak=true:framelog=verbose','-f','null','-'],capture_output=True,check=True).stderr.decode(errors='replace').split('Summary:')[-1]
 return [float(re.search(k+r'\s*([+-]?[0-9.]+)',t).group(1)) for k in ('I:','Peak:')]
def hum(a):
 # Complex synchronous detection. Never extrapolate loud solo phasors without coherence across time.
 hop=8820
 f=np.array([50,100,150,200,250,300,350,400,450,600])
 w=np.hanning(hop)/(.25*(hop-1))
 b=np.pad(a,(0,-len(a)%hop),mode='reflect').reshape(-1,hop)
 specs=rfft(b*w.astype('f'),axis=1)[:,f//5]
 env=np.clip((.13/np.maximum(np.std(b,axis=1),.07))**.36,.55,1.06)
 # In each neighborhood, weight the quietest frames; never remove the full estimate.
 A=specs/env[:,None]
 U=A/(np.abs(A)+1e-8)
 coh=np.abs(smooth(U,12,axis=0))
 def med(v):return median_filter(v,size=(35,1),mode='reflect')
 seed=med(A.real)+1j*med(A.imag)
 delta=abs(A-seed)
 wt=np.minimum(1.,1.15*med(delta)/(delta+1e-8))*(env[:,None]**3)
 anchor=smooth(A*wt,8,axis=0)/(smooth(wt,8,axis=0)+1e-10)
 ceiling=np.array([.008,.026,.029,.021,.011,.011,.006,.006,.005,.004])
 anchor*=np.minimum(1,ceiling[None,:]/(abs(anchor)+1e-10))
 trust=np.clip((coh-.07)/.30,.12,1.)
 trust*=np.array([.80,.86,.76,.70,.64,.60,.55,.53,.5,.44])[None,:]
 z=smooth(anchor*trust,1.4,axis=0)*smooth(env,0.8)[:,None]
 print('harmonics',f,'p50 coherence',np.round(np.median(coh,axis=0),2),'median removal dB',np.round(db(np.median(abs(z),axis=0)),1),flush=True)
 # Crossfade complex amplitudes at block centers.
 E=np.exp(2j*np.pi*f[:,None]*np.arange(hop)[None,:]/sr).astype('complex64')
 edge=(z+np.roll(z,1,axis=0))*.5;edge[0]=z[0]
 nxt=np.roll(edge,-1,axis=0);nxt[-1]=z[-1]
 frac=np.arange(hop,dtype='f')/hop
 out=np.zeros_like(b)
 for k in range(0,len(b),64):
  s=slice(k,k+64)
  out[s]=(edge[s]@E).real*(1-frac)+(nxt[s]@E).real*frac
 return a-out.ravel()[:len(a)]
def clean(m):
 # Noise estimate from short gaps between announced names, plus background after the last decay.
 N=4096; H=N//4
 win=np.hanning(N).astype('f')
 def frames(y):return np.lib.stride_tricks.sliding_window_view(y,N)[::H]
 q=[(11.19,11.60),(15.85,16.23),(18.50,19.12),(21.32,21.74),(24.48,24.90),(34.51,34.86),(1026.55,1027.20)]
 beds=np.vstack([abs(rfft(frames(m[round(sr*a):round(sr*b)])*win))**2 for a,b in q])
 noise=smooth(np.percentile(beds,36,axis=0),2).astype('f')
 y=np.pad(m,(N,N+(-len(m)%H)),mode='reflect')
 result=np.zeros_like(y);weight=np.zeros_like(y)
 zz=frames(y);freq=np.fft.rfftfreq(N,1./sr)
 # Preserve low male timbre. Reduce boxed-in middle; avoid exaggerating 3k consonants and bell strikes.
 eq=np.interp(freq,[0,40,70,90,135,195,280,490,680,850,1150,1800,2600,3500,4600,7000,8900,11200,14500,18000],[0,-1,-1.8,-2.2,-1.3,-.6,-.4,-.7,-1.6,-1.45,-.35,.8,.85,.2,.35,.65,.3,0,-1.4,-2.5])
 depth=np.interp(freq,[0,120,180,350,3500,6000,11500,17000],[5.8,5.8,4.0,3.3,3.1,3.6,4.4,5.0])
 eq=eq.astype('f'); depth=depth.astype('f')
 for st in range(0,len(zz),400):
  lo=max(st-8,0);hi=min(st+408,len(zz))
  spec=rfft(zz[lo:hi]*win)
  power=smooth(smooth(abs(spec)**2,1.6,axis=1),1.4,axis=0)
  nr=depth/(1+power/(noise[None,:]*3.2+1e-11))
  adjusted=spec*gain(eq-nr)
  yy=irfft(adjusted[st-lo:st-lo+400])*win
  if len(yy)>len(zz)-st:yy=yy[:len(zz)-st]
  for k in range(4):
   n=len(yy[k::4])*N
   i=(st+k)*H
   result[i:i+n]+=yy[k::4].ravel()
   weight[i:i+n]+=np.tile(win*win,len(yy[k::4]))
 return result[N:N+len(m)]/weight[N:N+len(m)]

if __name__=='__main__':
 print('READY AUDIO',flush=True)
 base=d/'input.raw'
 if not base.exists():sp.run(['ffmpeg','-v','error','-nostdin','-i',str(src),'-vn','-c:a','pcm_f32le','-f','f32le','-n',str(base)],check=True)
 x=np.memmap(base,mode='r',dtype='<f4').reshape(-1,2)
 n=round(sr*1028.04)
 assert len(x)>=n
 m=x[:n].mean(1)
 s=(x[:n,0]-x[:n,1])*.5
 s=filt(filt(s,'lowpass',9500,4),'highpass',100,2)*.72
 core=filt(m,'highpass',34,2)
 print('base peak',abs(m).max(),'duration',n/sr,flush=True)
 h=hum(core)
 z=clean(h)
 print('signal cleaned',len(z),np.max(abs(z)),flush=True)
 # Gentle entrance and room floor, based on monitoring the onset of speech.
 t=np.arange(n,dtype='f')/sr
 env=gain(np.interp(t,[0,.09,1.9,2.17,2.31,2.48,1027,1027.6,1028.04],[-65,-18,-18,-13,-3,0,0,-5,-65]).astype('f'))
 del t
 y=np.column_stack(((z+s)*env,(z-s)*env))*gain(-14)
 assert np.isfinite(y).all() and np.max(abs(y))<.98
 y.astype('f').tofile(d/'clean.raw')
 p=['ffmpeg','-hide_banner','-nostdin','-nostats','-y','-f','f32le','-ar','44100','-ac','2','-i',str(d/'clean.raw')]
 mt=sp.run(p+['-af','ebur128=peak=true:framelog=verbose','-f','null','-'],capture_output=True,check=True).stderr.decode(errors='replace').split('Summary:')[-1]
 print(mt,flush=True)
 loud,pk=[float(re.search(k+r'\s*([+-]?[0-9.]+)',mt).group(1)) for k in ('I:','Peak:')]
 shift=min(-18-loud,-2-pk)
 flac=root/'03 八仙庆寿 · 修复音频.flac'
 sp.run(p+['-loglevel','error','-af','volume=%.3fdB'%shift,'-c:a','flac','-sample_fmt','s32','-bits_per_raw_sample','24','-compression_level','5',str(flac)],check=True)
 print('saved FLAC',shift,flush=True)
 (d/'audio_stats.json').write_text(json.dumps({'samples':n,'initial_lufs':loud,'initial_true_peak':pk,'final_trim_db':shift}),encoding='utf8')
 if (d/'picture_stats.json').exists():
  sp.run(['ffmpeg','-v','error','-nostdin','-y','-i',str(d/'picture.mp4'),'-i',str(flac),'-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac','-b:a','288k','-metadata','title=八仙庆寿｜单弦群曲 · 修复试制一版','-movflags','+faststart',str(root/'01 八仙庆寿 · 修复试制版.mp4')],check=True)
  print('MUX DONE',flush=True)
