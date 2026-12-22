from base import *
from scipy.ndimage import uniform_filter1d
N=4096; H=1024
w=np.hanning(N+1)[:-1].astype('f')
k=340
f=np.fft.rfftfreq(N,1/sr)[:k]
def smooth(x):return sm(sm(x,1.,axis=0),.86,axis=1)
def spectral(x,v,y,final=None):
 # Direct raw-to-mix comparison on the identical sample grid.
 win=lambda z:np.lib.stride_tricks.sliding_window_view(z,N)[::H]
 low=sosfiltfilt(butter(2,42,fs=sr,btype='high',output='sos'),x.mean(1)).astype('f')
 data=[]
 for j in [low-v,v,low,y.mean(1)]+([final.mean(1)] if final is not None else []):
  p=abs(rfft(win(j)*w)[:,:k])**2/(.1875*N*N)
  data.append(p)
 b,g,r0,out=data[:4]
 t1=smooth(b);t2=smooth(g)
 bw=t1/(t1+t2+1.e-14)
 band=(f>=350)&(f<2600)
 a1=np.clip((bw-.62)/.26,0,1)*band
 a2=np.clip((.32-bw)/.2,0,1)*band
 bs=b[:,band].sum(1);vs=g[:,band].sum(1)
 features=[bs,vs,r0[:,band].sum(1),out[:,band].sum(1)]
 for p in data[2:]:features.extend([(p*a1).sum(1),(p*a2).sum(1)])
 return np.column_stack(features)
def analyze(mixed=None):
 y=getp();x=orig();v=guide()
 step=480*H
 vals=[]
 for i in range(0,n,step):
  j=max(i-16*H,0);end=min(n,i+step+16*H)
  zz=spectral(x[j:end],v[j:end],y[j:end],mixed[j:end] if mixed is not None else None)
  vals.append(zz[(i-j)//H:(i-j)//H+480])
 return np.vstack(vals)
def clock(t):return f'{int(t//60):02d}:{t%60:05.2f}'
def nodes():
 rows=[];last=47.35
 for a,b,k,lyric in cues():
  if a-last>=.35:rows.append((last,a,'rest','句间'))
  rows.append((a,b,k,lyric));last=b
 if last<1025:rows.append((last,1025.8,'rest','收尾'))
 return rows
def measure_row(p,a,b):
 i=max(0,round((a*sr-N//2)/H));j=max(i+1,round((b*sr-N//2)/H))
 z=p[i:j].mean(0)
 # A proxy only. The separation guide can confuse choir with strings and unvoiced consonants with percussion.
 voicebalance=db(z[1]/(z[0]+1e-12))
 conf=db(z[4]/(z[5]+1e-12))
 diff=db((z[6]+1e-15)/(z[4]+1e-15))-db((z[7]+1e-15)/(z[5]+1e-15))
 medium=db((z[3]+1e-15)/(z[2]+1e-15))
 return list(map(float,[voicebalance,conf,diff,medium,db(z[6]),db(z[7])]))
def timing(data):
 # Precise 100 ms windows for every input sample, with the same weighting and no gate.
 bins=[]
 for a in range(0,n,sr*24):
  start=max(0,a-sr)
  y=data[start:min(a+sr*24,n)]
  v=k2(y)[a-start:]
  lo=band(y.mean(1),100,390)[a-start:]**2
  hi=band(y.mean(1),390,2400)[a-start:]**2
  top=band(y.mean(1),2500,6400)[a-start:]**2
  vals=np.vstack([v*amp(-.691)**2,lo,hi,top])
  bins.append(vals[:,:len(v)//441*441].reshape(4,-1,441).mean(2).T)
 return np.vstack(bins)
def window(p,a,b):
 return db(p[round(a*100):round(b*100)].mean(0))
def report(p,t):
 rows=[]
 for a,b,k,label in nodes():
  m=measure_row(p,a,b)
  L=window(t,a,b)
  row=[round(a,3),round(b,3),k,label,*np.round(m,3).tolist(),*np.round(L,3).tolist()]
  rows.append(row)
 print('rows',Counter(z[2] for z in rows))
 print('level',[(x[0],x[3],round(x[10],1)) for x in sorted(rows,key=lambda x:x[10])[:11]])
 for key in ['Solo','Reply']:
  items=[j for j in rows if j[2]==key and j[1]-j[0]>.7]
  for col in [6,8]:
   print(key,col,[(x[0],x[3][:8],round(x[4],1),round(x[6],1),round(x[8],1)) for x in sorted(items,key=lambda x:x[col])[:10]])
 rest=[j for j in rows if j[2] in ['rest','Mark'] and j[1]-j[0]>.6]
 print('inst low mid release',[(x[0],round(x[1]-x[0],1),round(x[7],1),round(x[10],1)) for x in sorted(rest,key=lambda x:x[7])[:12]])
 (d/'核查初表.json').write_text(json.dumps(rows,ensure_ascii=False),encoding='utf8')
from collections import Counter
if __name__=='__main__':
 print('READY',flush=True)
 for name,func in [('feat',analyze),('level_orig',lambda:timing(orig())),('level_live',lambda:timing(getp()))]:
  path=d/(name+'.npy')
  if not path.is_file(): np.save(path,func())
  print(name,flush=True)
 report(np.load(d/'feat.npy'),np.load(d/'level_live.npy'))
