from base import *
from scipy.fft import rfft
def profile(x):
 w=np.hanning(4410).astype('f')
 b=np.array([50,100,140,170,200,260,300,390,500,900,1800,3500,8000])//10
 v=[]
 for i in range(0,len(x)-4410,fs*24):
  u=x[i:i+fs*24]
  y=u[:len(u)//4410*4410].mean(1).reshape(-1,4410)
  p=np.abs(rfft(y*w))**2/(4410**2*.1875)
  v.append(np.column_stack([np.add.reduceat(p,b,axis=1),y.var(axis=1)]))
 p=np.vstack(v)
 return p
def zones(p):
 k=np.arange(len(p))*.1+.05
 mask=np.zeros(len(k),bool);voice=mask.copy()
 for a,b,s,w in cues():
  if s=='Mark':mask|=(k>=a)&(k<=b)
  if s in ['Solo','Reply'] and a>47:voice|=(k>=a)&(k<=b)
 return {'intro':(k<46)&(p[:,-1]<.006),'speaking':(k<46)&(p[:,-1]>.04),'inst':mask,'rest':(k>46)&(k<1025)&~(mask|voice),'vocal':voice}
if __name__=='__main__':
 p=profile(getp())
 np.save(d/'survey.npy',p)
 for key,v in zones(p).items():
  print(key,v.sum(),*np.round(db(np.median(p[v],axis=0))).astype('int'))
 dur=np.arange(len(p))*.1
 for a,b,k,t in cues():
  if k=='Mark':
   x=p[(dur>=a)&(dur<b)]
   if len(x)>0:
    y=db(x.mean(0))
    print('%7.2f %4.1f %4.1f %4.1f %4.1f %4.1f'%(a,db(x[:,1:4].sum(1).mean()),db(x[:,4:6].sum(1).mean()),y[6],db(x[:,7:9].sum(1).mean()),y[-1]))
