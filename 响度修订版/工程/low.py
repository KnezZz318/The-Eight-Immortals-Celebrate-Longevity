from level import *
def analyze():
 y=get();z=[]
 # 1 s Hann snapshots, 1 Hz bins
 for a in range(0,len(y)-44100,441000):
  x=y[a:a+441000];x=x[:len(x)//sr*sr].mean(1).reshape(-1,sr)
  z.append(abs(rfft(x*np.hanning(sr).astype('f'),axis=1)[:,:1800])**2/(sr**2*.1875))
 z=np.vstack(z)
 np.save(d/'bins.npy',z)
 bands=np.array([0,25,40,49,52,62,74,85,95,99,102,112,130,148,152,166,186,216,260,330,450,700,1650])
 a=10*np.log10(np.add.reduceat(z,bands,axis=1)+1.e-15)
 print('bands',*bands)
 for i,j in [(2,46),(48,1024),(764,767),(695,705),(1013,1022)]:
  print(i,j,'med',*np.rint(np.percentile(a[i:j],50,axis=0)).astype(int))
  if i==48:print('p10',*np.rint(np.percentile(a[i:j],10,axis=0)).astype(int),'\np95',*np.rint(np.percentile(a[i:j],95,axis=0)).astype(int))
 for i,j in [(1,46),(47,1025)]:
  for q in [15,50]:
   x=10*np.log10(np.percentile(z[i:j],q,axis=0)+1.e-15)
   pk=np.where((x[1:200]>x[:199])&(x[1:200]>=x[2:201]))[0]+1
   print('floor',i,q,' '.join(f'{k}:{x[k]:.1f}' for k in sorted(pk,key=lambda k:-x[k])[:12]))
 print('deep peaks',[(int(k),round(float(a[k,:8].max()),1)) for k in np.argsort(a[:,:8].max(1))[::-1][:8]])
if __name__=='__main__':analyze()
