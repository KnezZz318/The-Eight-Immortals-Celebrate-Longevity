from pathlib import Path
import numpy as np, subprocess as sp, re,sys,json
d=Path(__file__).resolve().parent
dest=d.parent
root=dest.parent
prev=root/'响度修订版'
src=prev/'八仙庆寿 · 增响版.flac'
origmovie=prev/'八仙庆寿 · 增响版 C2.mkv'
sub=root/'Gemini_校勘与画面/字幕/八仙庆寿 · 行楷.ass'
audio=dest/'八仙庆寿 · 间隙降噪版.flac'
movie=dest/'八仙庆寿 · 间隙降噪版 C2.mkv'
demo=dest/'报幕与过门 · 修订选段.mp4'
ab=dest/'三处对比 · 每处先旧后新.flac'
fs=44100
samples=45336564
fmt=['-f','f32le','-ar','44100','-ac','2']
def ff(*args):
 return sp.run(['ffmpeg','-hide_banner','-nostdin','-nostats','-xerror','-v','error',*map(str,args)],check=True)
def getp():
 raw=d/'start.f32'
 if not raw.exists():ff('-n','-i',src,*fmt,raw)
 assert raw.stat().st_size==samples*8
 return np.memmap(raw,'<f4','r',shape=(samples,2))
def sec(stamp):
 h,m,s=stamp.split(':');return int(h)*3600+int(m)*60+float(s)
def cues():
 for line in sub.read_text(encoding='utf-8-sig').splitlines():
  if line.startswith('Dialogue: 2,'):
   q=line.split(',',9)
   yield sec(q[1]),sec(q[2]),q[3],re.sub(r'\{[^}]*\}','',q[-1])
def db(p):return 10*np.log10(np.maximum(1e-17,p))
def amp(x):return 10**(.05*x)
def clip(x,a,b):return x[round(a*fs):round(b*fs)]
if __name__=='__main__':
 print('READY',flush=True)
 x=getp()
 print('intro',[(a,b,t) for a,b,k,t in cues() if a<47])
 print('instruments',[(a,b) for a,b,k,t in cues() if k=='Mark'])
 print('done')
