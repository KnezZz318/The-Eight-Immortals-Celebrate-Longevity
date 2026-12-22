"""Tests use held input (not claims of clean tape). Same thresholds for every candidate."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
from pathlib import Path
import sys,time,csv,json
d=Path(__file__).resolve().parent;pre=d.parents[2]/'精修混音版/工程'
sys.path[:0]=[str(d/'非线性'),str(d/'预测'),str(pre)]
import spade,nonlin,predict,refine
import numpy as np
from scipy import signal
from scipy.fft import rfft
r=44100
def raw(name):return np.memmap(pre/(name+'.f32'),dtype='f',mode='r')
def rms(x):return np.mean(x.astype('d')**2)**.5+1.e-14
def db(x):return 20*np.log10(np.maximum(x,1.e-12))
def clips(y):return (y>=.7)|(y<=-.54)
def old(y):
 a=refine.project(y,*refine.seed(y)[:2])
 v=y+refine.filt(refine.filt(a,'lowpass',7550,4),'highpass',75,2)*.78
 return refine.improve(y,v)
def methods(y,orig=None):
 a=spade.restore(y,mode=0);s=spade.restore(y,mode=1)
 p=predict.restore(y);n=nonlin.restore(y)
 return dict(input=y,current=old(y) if orig is None else orig,ASPADE=a,SSPADE=s,LPC=p,Knee=n,
             Consensus=np.median(np.array([a,s,p,n]),axis=0).astype('f'))
def window(t,n):
 x=np.array(raw('before')[round(t*r):round(t*r)+n])
 x=signal.sosfiltfilt(signal.butter(3,92,btype='highpass',fs=r,output='sos'),x).astype('f')
 return x/rms(x)
def artificial():
 # Non-overlapping short recordings with low counts of suspected original overload.
 snips=[(240.18,.24),(438.03,.32),(47.14,.32),(304.66,.18),(861.92,.12),(908.69,.24)]
 assets=[]
 for t,L in snips:
  n=round(r*L);a=window(t,n)
  assets.append((t,L,round(100*clips(raw('before')[round(t*r):round(t*r)+n]).mean(),3)))
 (d/'材料.json').write_text(json.dumps(assets),encoding='utf8')
 def bed(choices,j):
  blocks=[]
  for k in range(6):
   t,L=snips[choices[(j+k)%len(choices)]]
   v=window(t,round(r*L))
   v*=signal.windows.tukey(len(v),.15).astype('f')
   blocks.append(v)
  return np.tile(np.concatenate(blocks),2)[:r]
 t=np.arange(r)/r
 mix1=bed([0,1],0)+.45*bed([2,3,4,5],2)
 mix2=bed([1,0],0)+.63*bed([0,1],0)+.59*bed([5,2,4,3],0)
 # Positive control with known pitch vibrato, two near voices and a pluck.
 ph=lambda hz,depth,rate:2*np.pi*hz*t+depth*np.sin(2*np.pi*rate*t)
 h1=ph(165,.51,5.4);h2=ph(169.7,.41,6.3)
 poly=sum(w*(np.sin(k*h1+.3*k)+.73*np.sin(k*h2-.5*k)) for k,w in enumerate([0,.7,.28,.56,.43,.16,.12,.09,.052],0))
 poly+=.48*np.sin(2*np.pi*492*t)*np.exp(-8*(t%.25))
 for family,a in [('Solo+pluck',mix1),('Mixed',mix2),('Known-beats',poly)]:
  for pct in [18,36,48]:
   v=a/np.quantile(np.maximum(a/.734,-a/.570),1-pct/100)
   for kind in ['hard','soft']:
    if kind=='hard':y=np.clip(v,-.570,.734)
    else:
     q=.045
     y=v-q*np.logaddexp(0,(v-.734)/q)+q*np.logaddexp(0,(-v-.570)/q)
     y=signal.sosfiltfilt(signal.butter(3,11600,btype='lowpass',fs=r,output='sos'),y)
    yield family,pct,kind,v.astype('f'),y.astype('f')
def stft(x):
 f=np.lib.stride_tricks.sliding_window_view(x,2048)[::512]
 return abs(rfft(f*np.hanning(2048).astype('f')))[:,:420]
def evaluate():
 rows=[]
 print('READY benchmark',flush=True)
 for name,pct,mode,x,y in artificial():
  eligible=(x>=.734)|(x<=-.57)
  ref=stft(x);p=ref.max()*1.e-3
  for k,z in methods(y).items():
   err=rms(x-z);sdr=db(rms(x)/err);imp=db(rms(x-y)/err)
   lsd=rms(db(np.maximum(stft(z),p))-db(np.maximum(ref,p)))
   rows.append([name,pct,mode,k,round(100*clips(y).mean(),2),round(sdr,3),round(imp,3),round(rms((x-z)[eligible]),5),round(rms((x-z)[~eligible]),5),round(lsd,3)])
  print(name,pct,mode,'delta SDR',[u[6] for u in rows[-7:]],flush=True)
 with (d/'人工损坏.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['material','nominal_percent','model','method','detected_percent','SDR_dB','improvement_dB','clipped_error','reliable_error','log_spectral_RMS_dB']);w.writerows(rows)
 for k in dict.fromkeys(row[3] for row in rows):
  z=np.array([row[5:] for row in rows if row[3]==k])
  print(k,'med',np.round(np.median(z,0),3),'better',int((z[:,1]>0).sum()),flush=True)
if __name__=='__main__':evaluate()
