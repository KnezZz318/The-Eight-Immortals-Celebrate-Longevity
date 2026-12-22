"""Targeted reduction of fast amplitude beating in ensemble lines.
Preserves unison pitch movement and the original timebase. No waves are resynthesized.
"""
from grade import *
import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d as smooth,maximum_filter1d
import json,re
base=prev/'工程'
before=prev/'八仙庆寿 · 精修混音.flac'
master=root/'八仙庆寿 · 齐唱修订.flac'
n=round(sr*1028.04)
def comp(t):
 return .5-.5*np.cos(np.pi*np.clip(t,0,1))
def gain(db):return np.power(10.,db*.05)
def db(v):return 10*np.log10(np.maximum(v,1.e-15))
def groups():
 rows=[]
 for part in ['start','middle','late','end']:
  for l in (d/(part+'.tsv')).read_text(encoding='utf-8-sig').splitlines():
   if not l.strip() or l.startswith('#'):continue
   a,b,q,k,lyric=l.split('\t')
   a=float(a);b=float(b)
   if k=='和':
    if len(rows) and a-rows[-1][1]<.35:
     rows[-1][1]=b;rows[-1][3]+=lyric
    else:rows.append([a,b,q,lyric])
 return rows
def filt(x,f):
 return signal.sosfiltfilt(signal.butter(3,f,fs=sr,btype='lowpass',output='sos'),x).astype('f')
def contour(energy,full,frac,target):
 # Under 3 Hz preserve phrasing. Follow the oscillating component in each band.
 g=db(smooth(energy,.008*200)+1e-7)
 floor=np.clip((g+41)/13,0,1)
 mid=smooth(g,.014*200)-smooth(g,.060*200)
 mod=.46*mid+.54*signal.sosfiltfilt(signal.butter(2,[3.5,11],btype='bandpass',fs=200,output='sos'),g)
 dyn=(1.90*np.tanh(frac*1.36*mod/1.90))*floor
 # Hold corrections during attacks so as not to suppress the first consonant or pluck.
 fast=db(smooth(full,.010*200)+1e-7)
 att=np.clip((abs(fast-np.roll(fast,5))-2.2)/5,0,1)
 protect=smooth(maximum_filter1d(att,9),3.6)
 return smooth((-dyn+target)*(1-.9*protect),1.1)
def energy(x):
 # 5 ms windows, 220.5 samples per window
 p=np.arange(0,len(x)-221,220.5).astype(int)
 return np.add.reduceat(x*x,p)/220.5
def fix(stereo,start,a,b):
 m=stereo.mean(1)
 duration=b-a
 end=0;old=np.zeros_like(m);diff=old.copy()
 env=energy(m)
 # Low voices and clusters of overtones need different amounts of smoothing.
 ranges=[(108,0,0),(260,.22,-.10),(455,.27,0),(735,.32,-.16),(1090,.34,-.23),
        (1610,.33,-.12),(2540,.39,-.51),(4180,.38,-.64),(6200,.20,-.22)]
 scale=1.2 if duration>6 else 1.0
 for f,k,tilt in ranges:
  low=filt(m,f)
  band=low-old;old=low
  if k==0:continue
  g=contour(energy(band),env,k*scale,tilt)
  c=np.interp(np.arange(len(m))/220.5-.5,np.arange(len(g)),g).astype('f')
  diff+=band*(gain(c)-1)
 t=np.arange(len(m))/sr+start
 keep=(t>=a+.03)&(t<=b-.09)
 # Match the sustained level, without a second peak limiter.
 def kpow(y):
  v=y[keep];hi=v-filt(v,1400)
  return np.mean((v+.55*hi)**2)
 delta=np.clip(db(kpow(m)/kpow(m+diff)),-.35,.55)
 shape=comp((t-a+.016)/.196)*comp((b+.022-t)/.152)
 # Reduce persistent low-register resonance only when it dominates an ensemble tail.
 mid=(m+diff)*gain(delta)
 core=signal.sosfiltfilt(signal.butter(2,[145,184],btype='bandpass',fs=sr,output='sos'),mid)
 power=smooth(energy(core),28)
 share=power/(smooth(energy(mid),28)+1.e-6)
 reduce=1.55*np.clip((share-.20)/.40,0,1)*np.clip((db(power)+18)/7,0,1)
 duck=np.interp(np.arange(len(m))/220.5-.5,np.arange(len(reduce)),smooth(reduce,15))
 diff=(mid+core*(gain(-duck)-1)-m)*shape
 return (stereo+diff[:,None]).astype('f')
def level(path,raw=False):
 args=['-f','f32le','-ar','44100','-ac','2'] if raw else []
 log=sp.run(['ffmpeg','-v','info','-nostats','-nostdin',*args,'-i',str(path),'-vn','-af','ebur128=peak=true:framelog=verbose','-f','null','-'],capture_output=True,check=True).stderr.decode(errors='replace').split('Summary:')[-1]
 return {k:float(re.search(p+r'\s*([.+0-9-]+)',log).group(1)) for k,p in [('LUFS','I:'),('LRA','LRA:'),('dBTP','Peak:')]}
def score(x):
 y=signal.sosfiltfilt(signal.butter(3,[1600,4200],btype='bandpass',fs=sr,output='sos'),x)
 z=db(smooth(energy(y),1.6))
 return float(np.std(signal.sosfiltfilt(signal.butter(3,[3,11],btype='bandpass',fs=200,output='sos'),z)[24:-24]))
def main():
 print('READY audio',flush=True)
 signalin=np.memmap(base/'bus.raw',mode='r',dtype='<f4').reshape(-1,2)
 assert len(signalin)==n
 p=d/'ensemble.f32'
 segments=groups();stats=[]
 pos=0
 with p.open('wb') as f:
  for a,b,q,line in segments:
   l,r=round((a-.35)*sr),round((b+.35)*sr)
   u,v=round((a-.016)*sr),round((b+.022)*sr)
   assert u>pos
   x=signalin[l:r]
   y=fix(x,l/sr,a,b)
   c=slice(round(a*sr)-l,round(b*sr)-l)
   s1=score(x[c].mean(1));s2=score(y[c].mean(1))
   status='modified' if s2<=s1 else 'bypass'
   stats.append([a,b,q,line,round(s1,3),round(s2,3),status])
   signalin[pos:u].tofile(f)
   if s2<=s1:y[u-l:v-l].tofile(f)
   else:signalin[u:v].tofile(f)
   pos=v
  signalin[pos:].tofile(f)
 assert p.stat().st_size==n*8
 print('segments',len(stats),'median modulation',np.median(np.array([z[4:6] for z in stats]),0),flush=True)
 # Loudness of old master is -18.9 LUFS. A full +6.9 dB is possible without compressing peaks.
 z=level(p,True);trim=min(-12.0-z['LUFS'],-1.8-z['dBTP'])
 print('pre',z,trim,flush=True)
 sp.run(['ffmpeg','-nostdin','-v','error','-y','-f','f32le','-ar','44100','-ac','2','-i',str(p),'-af',f'volume={trim:.4f}dB:precision=double','-c:a','flac','-sample_fmt','s32','-bits_per_raw_sample','24','-compression_level','6','-metadata','title=八仙庆寿 · 齐唱修订',str(master)],check=True)
 m=level(master);print(m,flush=True)
 assert abs(m['LUFS']+12)<.25 and m['dBTP']<-1.7
 (d/'chorus.json').write_text(json.dumps(dict(input=z,trim=trim,final=m,chorus=stats),ensure_ascii=False,indent=1),encoding='utf8')
 print('DONE',flush=True)
if __name__=='__main__':main()
