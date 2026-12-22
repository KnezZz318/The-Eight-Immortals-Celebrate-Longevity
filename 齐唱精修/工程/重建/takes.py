"""Listening tests at the three requested time intervals. Same post-processing for all methods."""
from bench import *
from scipy.fft import irfft
from scipy.ndimage import gaussian_filter1d as sm
import subprocess as sp,re
sys.path.insert(0,str(d.parent))
from chorus import score
dest=d.parent/'新成片/波形重建实验'
dest.mkdir(exist_ok=True,parents=True)
trials=[(424,445),(695,705),(1013,1022)]
labels=['current','ASPADE','SSPADE','LPC','Knee','Consensus']
def filt(x,lo,hi):return signal.sosfiltfilt(signal.butter(3,[lo,hi],fs=r,btype='bandpass',output='sos'),x).astype('f')
def rmsline(x):
 p=np.arange(0,len(x)-441,441)
 return sm(np.add.reduceat(x*x,p)/441,23)
def stats(x):
 z=x.mean(1)
 return [round(score(z),4),round(db(rms(filt(z,2300,5300))/rms(z)),3),round(db(rms(filt(z,145,184))/rms(z)),3),round(db(abs(z).max()/rms(z)),3)]
def output(x,path):
 p=['ffmpeg','-hide_banner','-nostdin','-v','info','-nostats','-y','-f','f32le','-ar','44100','-ac','2','-i','-']
 def loud(x):
  txt=sp.run(p+['-af','ebur128=framelog=verbose','-f','null','-'],input=x.astype('<f4').tobytes(),capture_output=True,check=True).stderr.decode(errors='replace').split('Summary:')[-1]
  return float(re.search(r'I:\s*([-0-9.]+)',txt).group(1))
 m=loud(x);z=x*10**((-16.-m)/20);l=loud(z)
 assert abs(l+16)<=.11 and np.max(abs(z))<.9
 sp.run(p+['-c:a','flac','-sample_fmt','s32','-bits_per_raw_sample','24',str(path)],input=z.astype('<f4').tobytes(),capture_output=True,check=True)
 return l
def render():
 print('READY trials',flush=True)
 src=raw('before');h=raw('refined')
 master=np.memmap(d.parent/'soft.raw',mode='r',dtype='<f4').reshape(-1,2)
 rows=[]
 for a,b in trials:
  t0=time.monotonic();sl=slice((a-1)*r,(b+1)*r)
  x=src[sl].copy();m=master[sl].copy();ref=h[sl].copy()
  out=methods(x,orig=ref)
  N=4096;hop=1024;w=np.hanning(N+1)[:-1].astype('f')
  def tf(z):return rfft(np.lib.stride_tricks.sliding_window_view(z,N)[::hop]*w)
  def blur(z):return sm(sm(z,1.5,axis=1),.8,axis=0)
  R=tf(ref);F=tf(m.mean(1))
  ratio=np.clip(blur((F*np.conj(R)).real)/(blur(abs(R)**2)+.002),0,1.26)
  freq=np.fft.rfftfreq(N,1/r)
  mask=np.interp(freq,[0,118,145,220,520,950,2170,4100,5490,6700,11000],[0,0,.16,.45,.58,.68,.76,.64,.36,0,0]).astype('f')
  # Replace just the old peak estimate, retain common room removal/equalization.
  low=signal.sosfiltfilt(signal.butter(2,61,btype='highpass',fs=r,output='sos'),x).astype('f')
  K=rmsline(ref)
  for method in labels:
   z=out[method];ans=m.copy()
   if method!='current':
    estimate=low+filt(z-x,70,6700)
    correction=np.clip(((K+.004)/(rmsline(estimate)+.004))**.5,.46,1.10)
    new=estimate*np.interp(np.arange(len(x))/441-.5,np.arange(len(K)),correction).astype('f')
    err=irfft(tf(new-ref)*ratio*mask)*w/1.5
    delta=np.zeros_like(ref)
    for j in range(4):
     p=err[j::4].ravel()
     delta[j*hop:j*hop+len(p)]+=p
    ans+=delta[:,None]
   y=ans[r:-r]
   p=dest/(str(a)+'_'+method+'.flac')
   l=output(y,p)
   rows.append([a,b,method,l,*stats(y),round(db(rms(y-m[r:-r])/rms(m[r:-r])),2)])
  print(a,round(time.monotonic()-t0,2),flush=True)
 with (dest/'各版实测.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['开始秒','结束秒','算法','LUFS','1.6-4.2kHz内3-11Hz调制dB','2.3-5.3kHz占比dB','145-184Hz占比dB','峰均比dB','匹配前改动相对电平dB']);w.writerows(rows)
 print('DONE',flush=True)
if __name__=='__main__':render()
