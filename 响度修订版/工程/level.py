from pathlib import Path
import subprocess as sp, numpy as np, sys,json,re
from scipy.ndimage import maximum_filter1d, gaussian_filter1d
from scipy.signal import resample_poly
from scipy.interpolate import PchipInterpolator
from scipy.fft import rfft
d=Path(__file__).resolve().parent
dest=d.parent
r=dest.parent
src=r/'听校修订/八仙庆寿 · 过门听校版.flac'
vid=r/'合成试看版/八仙庆寿 · C2画面与新音轨.mkv'
oldclip=r/'合成试看版/先看这一段 · C2字幕与声音.mp4'
dst=dest/'八仙庆寿 · 增响版.flac'
movie=dest/'八仙庆寿 · 增响版 C2.mkv'
clip=dest/'先听这段 · 增响版 C2.mp4'
sr=44100
length=45336564
pcm=d/'before.f32'
fmt=['-f','f32le','-ar','44100','-ac','2']
def ff(*args):
 return sp.run(['ffmpeg','-nostdin','-hide_banner','-nostats','-v','error','-xerror',*map(str,args)],check=True)
def db(v):return 20*np.log10(np.maximum(v,1e-10))
def amp(db):return 10**(db/20)
def get():
 if not pcm.exists():ff('-n','-i',src,*fmt,pcm)
 assert pcm.stat().st_size==length*8
 return np.memmap(pcm,'<f4','r',shape=(length,2))
def peakcurve(y):
 # 4x inter-sample peak per linked 2.5ms cell (exact average 110.25 samples).
 p=[]
 for a in range(0,len(y),sr*10):
  b=min(a+sr*10,len(y));i=max(0,a-441);j=min(b+441,len(y))
  z=resample_poly(y[i:j],4,1,axis=0,window=('kaiser',9.))
  p.append(abs(z[4*(a-i):4*(b-i)]).reshape(-1,441*2).max(axis=1))
 return db(np.concatenate(p)).astype('d')
def peaks(y):
 file=d/'peaks.npy'
 if not file.is_file():np.save(file,peakcurve(y))
 return np.load(file)
def summarize(p):
 for t in (1,4,20,40,80,200,400):
  q=p[:len(p)//t*t].reshape(-1,t).max(1)
  print(t/400,np.percentile(q,[10,25,50,80,90,95,99,99.9,100]).round(2),flush=True)
if __name__=='__main__':
 print('READY',flush=True)
 y=get()
 print('source',flush=True)
 summarize(peaks(y))
