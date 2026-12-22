import numpy as np
from pathlib import Path
import sys
d=Path(__file__).resolve().parent
r=44100
regions=[(2.4,3.5),(3.5,10),(11.2,11.5),(15.86,16.23),(18.6,19.06),(21.40,21.63),(24.56,24.79),(34.5,34.82),(44.45,44.6),(45,46.7),(47,60),(64.8,74),(128,135),(334.5,339.2),(339.2,345),(418,424),(424,427),(428.5,433),(434.1,436),(440,443),(504,507),(677,686),(885,895),(943,944.24),(944.37,944.58),(944.61,945.41),(972,976),(980,985),(1014,1022),(1022,1024.3),(1024.4,1025.2),(1025.8,1026.25),(1026.6,1027.1)]
def db(y):return 10*np.log10(y+1e-14)
def raw(name):return np.memmap(d/(name+'.f32'),mode='r',dtype='<f4')
def m(x):
 n=4096
 if x.ndim==2:x=x.mean(axis=1)
 y=np.lib.stride_tricks.sliding_window_view(x,n)[::2048]
 p=(np.abs(np.fft.rfft(y*np.hanning(n)))**2/(n*n*.1875)).mean(0)
 f=np.fft.rfftfreq(n,1/r); fs=[0,125,215,440,560,880,1380,2050,3300,4700,6500,9000,15000]
 return np.array([db(p[(f>=lo)&(f<hi)].sum()) for lo,hi in zip(fs,fs[1:])])
if __name__=='__main__':
 z=raw('repair')
 if len(sys.argv)>2:z=raw(sys.argv[2])
 if len(sys.argv)>1:
  x=raw(sys.argv[1])
  if len(x)>len(z): x=x.reshape(-1,2)
 else:x=None
 print('t  avg 0 125 215 440 560 880 1380 2050 3300 4700 6500 9000 or delta')
 for start,end in regions:
  k=slice(round(start*r),round(end*r))
  a=z[k];b=m(a)
  if x is not None:
   if sys.argv[1]=='guide':
    print(start,'vox: %5.1f   I: %5.1f  cor: %.3f'%(db(x[k].var()/a.var()),db((a-x[k]).var()/a.var()),np.corrcoef(a,x[k])[0,1]))
    continue
   b=m(x[k])-b
  print('%7.2f %4.1f '%(start,db(a.var()))+' '.join('%3d'%round(g) for g in b))
