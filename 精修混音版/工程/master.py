"""Hand-keyed, slow mix rides; keep gain independent of gaps and pluck onsets."""
import subprocess as sp
import numpy as np
import re,sys,time,json
from scipy import signal
from scipy.io import wavfile
from measure import r as sr,d,raw
root=d.parent
picture=d.parents[1]/'试制一版/工程/picture.mp4'
master=root/'八仙庆寿 · 精修混音.flac'
video=root/'八仙庆寿 · 精修混音.mp4'
preview=root/'换唱试听 · 26秒.wav'
def up(t,a,b):return .5-.5*np.cos(np.pi*np.clip((t-a)/(b-a),0,1))
def gain(y):return np.power(10.,y*.05)
def to_time(a):return np.arange(len(a))/sr
def bed(y,n):
 # Estimate a smooth room spectrum from the performance. Randomize phases once
 # over the complete opening so no short loops or intelligible fragments remain.
 from scipy.ndimage import gaussian_filter1d
 plen=6144
 spectra=[]
 for t in [18.70,32.32,16.17,24.96,18.86,21.62,16.37,25.04,18.79,32.37,16.23,18.68,24.92]:
  a=round(t*sr)
  spectra.append(np.abs(np.fft.rfft(y[a:a+plen]*np.hanning(plen)))**2)
 p=gaussian_filter1d(np.percentile(spectra,38,axis=0),5.8)**.5
 freq=np.fft.rfftfreq(n,1/sr)
 shape=np.interp(freq,np.fft.rfftfreq(plen,1/sr),p)
 shape*=np.interp(freq,[0,42,100,210,560,930,2500,6600,14000],[0,0,.53,1,.75,.74,.91,.80,.3])
 noise=np.random.default_rng(176699367).normal(size=n)
 x=np.fft.irfft(np.fft.rfft(noise)*shape,n=n)
 return x/np.std(x)
def repair_spot(x,a,b,fade,cut,depth):
 p=round((a-fade-.15)*sr);q=round((b+fade+.15)*sr)
 t=np.arange(p,q)/sr
 y=signal.sosfiltfilt(signal.butter(3,cut,btype='bandpass',fs=sr,output='sos'),x[p:q])
 x[p:q]+=y*(gain(-depth)-1)*up(t,a-fade,a)*(1-up(t,b,b+fade))
def shape(m,s):
 repair_spot(m,38.94,38.98,.045,[78,195],3.4)
 repair_spot(m,39.11,39.47,.055,[84,217],5.8)
 repair_spot(m,39.41,39.475,.043,[218,338],3.4)
 repair_spot(m,44.477,44.537,.045,[116,365],8.4)
 repair_spot(m,1026.00,1026.12,.068,[925,5100],5.5)
 n=round(3.5*sr);t=np.arange(n)/sr
 first=m[:n]
 hi=signal.sosfiltfilt(signal.butter(3,310,btype='highpass',fs=sr,output='sos'),first)
 room=bed(m,n)*gain(-36.6+4.9*up(t,.8,2.37))
 # Early broadband thumps are excluded. Preserve the 2.394 onset and all picture timing.
 mid=hi*up(t,2.373,2.409)+(first-hi)*up(t,2.391,2.458)
 m[:n]=mid+room*up(t,.065,.58)*(1-up(t,2.385,2.49))
 s[:n]*=up(t,2.398,2.49)
 n=sr*5
 tail=np.arange(len(m)-n,len(m))/sr
 finish=1-up(tail,1026.30,1028.00)
 m[-n:]*=finish
 s[-n:]*=finish*(1-up(tail,1025.4,1026.2)*.82)
 # Keep the continuous recording and use cosine transitions between hand-placed nodes.
 points=[(0,-.5),(2.375,-.5),(2.411,-4.9),(2.49,-3.0),(2.78,-1.4),(3.35,.14),
 (6.9,.14),(8.8,.32),(10.4,.19),(11.7,.26),(40,.26),(42,.1),(44.5,-.25),(46.1,-.1),(47.6,.18),
 (59,.18),(62.1,.28),(64.4,.08),(65.05,-.72),(66.75,-.43),(68.6,0),
 (260.9,0),(262.4,-.31),(265.85,-.31),(267.5,0),(334.3,0),(336.25,-.43),(339.82,-.43),(341.9,0),
 (418.3,0),(420.1,.27),(421.38,.76),(423.68,.76),(424.62,-.18),(425.89,-.18),(427.1,.52),
 (428.10,.52),(428.72,-.37),(429.8,-.04),(432.81,-.04),(434.19,-.66),(436.48,-.66),(437.49,.32),(440.40,.32),
 (441.74,-.52),(443.82,-.52),(445.41,.0),(502.6,0),(504.1,-.42),(506.9,-.42),(508.2,0),
 (730.9,0),(731.83,-.55),(732.25,-.55),(733.35,0),(864,0),(865.8,-.55),(868.83,-.55),(870.7,0),
 (1013.4,0),(1016.35,-.25),(1021.1,-.25),(1022.7,0),(1024,0),(1024.43,-.65),(1025.2,0),
 (1026.32,0),(1026.8,-3.4),(1028.04,-3.4)]
 steps=np.arange(0,len(m),441)
 g=np.zeros(len(steps),float)
 for (ta,ga),(tb,gb) in zip(points,points[1:]):
  u=np.where((steps>=ta*sr)&(steps<tb*sr))[0]
  g[u]=ga+(gb-ga)*up(steps[u]/sr,ta,tb)
 for p in range(0,len(m),sr*6):
  q=min(p+sr*6,len(m))
  a=gain(np.interp(np.arange(p,q),steps,g)).astype('f')
  m[p:q]*=a
  s[p:q]*=a
 return m,s
def ebu(path,opts=()):
 p=['ffmpeg','-hide_banner','-nostdin','-nostats',*opts,'-i',str(path),'-vn','-af','ebur128=peak=true:framelog=verbose','-f','null','-']
 log=sp.run(p,capture_output=True,check=True).stderr.decode(errors='replace').split('Summary:')[-1]
 return {key:float(re.search(pat+r'\s*([0-9.+-]+)',log).group(1)) for key,pat in [('lufs','I:'),('lra','LRA:'),('dbtp','Peak:')]}
def run(*args):
 sp.run(['ffmpeg','-nostdin','-v','error','-y',*map(str,args)],check=True)
if __name__=='__main__':
 print('READY mixing',flush=True)
 start=time.monotonic()
 m=raw('balance').copy()
 s=raw('side').copy()
 assert len(m)==len(s)==round(sr*1028.04)
 m,s=shape(m,s)
 # Maintain a restrained original difference channel, without adding stereo effects.
 rawfile=d/'bus.raw'
 with rawfile.open('wb') as f:
  for p in range(0,len(m),sr*10):
   q=slice(p,p+sr*10)
   y=np.column_stack([m[q]+s[q],m[q]-s[q]])
   assert np.isfinite(y).all()
   y.astype('<f4').tofile(f)
 opts=['-f','f32le','-ac','2','-ar',str(sr)]
 before=ebu(rawfile,opts)
 db=min(-18.9-before['lufs'],-2.2-before['dbtp'])
 print(before,'trim',db,'elapsed',time.monotonic()-start,flush=True)
 assert -25<db<-6
 run(*opts,'-i',rawfile,'-af','volume=%.6fdB:precision=double'%db,'-c:a','flac','-compression_level',6,'-sample_fmt','s32','-bits_per_raw_sample',24,'-metadata','title=八仙庆寿 · 单弦群曲（精修混音）',master)
 print('master encoded',flush=True)
 # Start time is the same as the earlier 26-second comparison. Fade only the excerpt edges.
 a=round(sr*418.954)
 run('-i',master,'-af',f'atrim=start_sample={a}:end_sample={a+26*sr},asetpts=N/SR/TB,afade=t=in:d=0.025,afade=t=out:st=25.94:d=0.06','-c:a','pcm_s24le',preview)
 if '--audio' not in sys.argv:
  run('-i',picture,'-i',master,'-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac','-b:a','320k','-metadata','title=八仙庆寿 · 单弦群曲（精修混音）','-movflags','+faststart',video)
  print('video encoded',flush=True)
 (d/'trim.json').write_text(json.dumps(dict(input=before,gain_db=db),indent=2),encoding='utf-8')
 print('DONE',round(time.monotonic()-start,1),flush=True)
