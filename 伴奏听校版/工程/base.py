from pathlib import Path
import numpy as np, subprocess as sp, sys, json, re
from scipy.signal import butter,sosfilt,sosfiltfilt,resample_poly
from scipy.ndimage import gaussian_filter1d as sm,maximum_filter1d as hold
from scipy.fft import rfft,irfft
d=Path(__file__).resolve().parent
dest=d.parent
r=dest.parent
sr=44100
n=45336564
prev=r/'间隙降噪版'
original=r/'八仙庆寿 高质版/176699367-1-160.mp4'
latest=prev/'八仙庆寿 · 间隙降噪版.flac'
earlier=[original,r/'进场提示版/八仙庆寿 · 弦声版.flac',r/'听校修订/八仙庆寿 · 过门听校版.flac',r/'响度修订版/八仙庆寿 · 增响版.flac',latest]
sub=r/'Gemini_校勘与画面/字幕/八仙庆寿 · 行楷.ass'
mkv=prev/'八仙庆寿 · 间隙降噪版 C2.mkv'
audio=dest/'八仙庆寿 · 伴奏听校版.flac'
vid=dest/'八仙庆寿 · 伴奏听校版 C2.mkv'
ab=dest/'伴奏对照 · 先旧后新.flac'
demo=dest/'伴奏与接唱 · 选段.mp4'
fmt=['-f','f32le','-ar','44100','-ac','2']
def ff(*args,capture=False):
 return sp.run(['ffmpeg','-hide_banner','-nostdin','-v','error','-xerror',*map(str,args)],stdout=sp.PIPE if capture else None,check=True).stdout
def raw(p,channels=2):
 return np.memmap(p,'<f4','r',shape=(n,channels)) if channels>1 else np.memmap(p,'<f4','r',shape=n)
def guide():return raw(r/'精修混音版/工程/guide.f32',1)
def orig():return raw(r/'试制一版/工程/input.raw')
def getp():
 fp=d/'latest.f32'
 if not fp.exists():ff('-n','-i',latest,*fmt,fp)
 assert fp.stat().st_size==n*8
 return raw(fp)
def get(p,a,b):
 if p==original:return part(orig(),a,b)
 s=ff('-ss',a,'-t',round(b-a,6),'-i',p,'-map','0:a:0',*fmt,'-',capture=True)
 return np.frombuffer(s,'<f4').reshape(-1,2)
def part(y,a,b):return y[round(a*sr):round(b*sr)]
def db(p):return 10*np.log10(np.maximum(p,1.e-15))
def amp(v):return np.power(10.,v*.05)
def tm(x):
 h,m,s=x.split(':');return 3600*int(h)+60*int(m)+float(s)
def cues():
 for t in sub.read_text(encoding='utf-8-sig').splitlines():
  if t.startswith('Dialogue: 2,'):
   v=t.split(',',9);a,b=map(tm,v[1:3])
   if a>=47:yield a,b,v[3],re.sub(r'\{.*?\}','',v[-1])
# 44.1 kHz K-weighting coefficients. Short-window, non-gated level measurements.
def k2(y):
 ny=np.array([[1.5308412300503476,-2.650979995154729,1.1690790799215869,1.,-1.6636551132560204,0.7125954280732254],[1.,-2.,1.,1.,-1.9891696736297957,0.9891990357870394]])
 return (sosfilt(ny,y,axis=0)**2).sum(1)
def band(y,low,high):
 return sosfiltfilt(butter(3,[low,high],fs=sr,btype='bandpass',output='sos'),y,axis=0)
def powers(y):
 m=y.mean(1)
 return np.column_stack([k2(y)*amp(-.691)**2,m*m,*[band(m,a,b)**2 for a,b in [(100,390),(390,1050),(1050,2300),(2300,4500),(4500,7900)]]])
def stats(p,a,b,start=0):return db(part(p,a-start,b-start).mean(0))
if __name__=='__main__':
 print('READY',flush=True)
 x=getp()
 print(x.shape,flush=True)
