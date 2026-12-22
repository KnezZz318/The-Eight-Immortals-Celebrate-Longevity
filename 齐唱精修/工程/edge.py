from pathlib import Path
import av,numpy as np
from scipy.ndimage import gaussian_filter,sobel
d=Path(__file__).resolve().parent
source=d.parents[1]/'试制一版/工程/picture.mp4'
def frames():
 with av.open(str(source)) as c:
  v=c.streams.video[0];v.thread_type='AUTO'
  for t in (1,9,18,25,31,45,60,83,110,120,135,180,233,247,270,300,359,392,429,435,451,480,540,575,617,662,690,742,785,803,851,881,902,937,948,1005,1020):
   c.seek(int(t/v.time_base),stream=v)
   for f in c.decode(v):
    if f.time>=t:yield t,f.to_ndarray(format='yuv420p');break
def offsets(b,k):
 y=b[:480].reshape(240,2,320,2).mean((1,3))
 u,v=b[480:].reshape(2,240,320).astype('f')
 def field(a,g):return abs(sobel(gaussian_filter(a,g),axis=k))[14:-10,16:-16]
 yy=field(y,1.2)
 uv=field(u,.75)+field(v,.75)
 yy=np.clip(yy,0,185);uv=np.clip(uv,0,156)
 scores=[np.sum(yy*np.roll(uv,j,axis=k))/np.sum(yy**2)**.5/np.sum(uv**2)**.5 for j in range(-6,7)]
 return (np.argmax(scores)-6)*2,np.max(scores),np.array(scores)
if __name__=='__main__':
 results=[]
 for t,b in frames():
  a=offsets(b,1);q=offsets(b,0);results.append((a[2],q[2]))
  print(t,a[0],q[0],round(a[1],2),np.percentile(b[16:474,16:624],[.5,25,50,99,99.95]).astype(int))
 print('average x and y',np.round(np.mean(results,axis=0),3))
