"""Local OpenCL implementation of A/S-SPADE. Real tangent bounds, padded DFT and sine overlap-add."""
from pathlib import Path
import ctypes as ct
import numpy as np
from scipy.fft import rfft,irfft
import time
d=Path(__file__).resolve().parent
P=ct.c_void_p;I=ct.c_int;U=ct.c_uint;S=ct.c_size_t;T=ct.c_ulonglong;C=ct.c_char_p
B=128
class CL:
 def fn(self,name,ret,*types):
  f=getattr(self.lib,'cl'+name);f.argtypes=types;f.restype=ret
  return f
 def ok(self,res):
  if res:raise RuntimeError('CL error '+str(res))
 def __init__(self):
  self.lib=ct.WinDLL('OpenCL.dll')
  ps=(P*8)();n=U();fn=self.fn
  self.ok(fn('GetPlatformIDs',I,U,P,P)(8,ps,ct.byref(n)))
  name=ct.create_string_buffer(512)
  for platform in ps[:n.value]:
   self.ok(fn('GetPlatformInfo',I,P,U,S,P,P)(platform,0x902,512,name,None))
   if b'NVIDIA' in name.value:break
  dev=P();self.ok(fn('GetDeviceIDs',I,P,T,U,P,P)(platform,4,1,ct.byref(dev),None))
  self.ok(fn('GetDeviceInfo',I,P,U,S,P,P)(dev,0x102B,512,name,None))
  self.name=name.value.decode();print('GPU',self.name,flush=True)
  err=I()
  self.ctx=fn('CreateContext',P,P,U,P,P,P,P)(None,1,ct.byref(dev),None,None,ct.byref(err));self.ok(err.value)
  self.q=fn('CreateCommandQueue',P,P,P,T,P)(self.ctx,dev,0,ct.byref(err));self.ok(err.value)
  src=C((d/'spade.cl').read_bytes())
  program=fn('CreateProgramWithSource',P,P,U,P,P,P)(self.ctx,1,ct.byref(src),None,ct.byref(err));self.ok(err.value)
  status=fn('BuildProgram',I,P,U,P,C,P,P)(program,1,ct.byref(dev),b'-cl-std=CL1.2',None,None)
  if status:
   log=ct.create_string_buffer(32000)
   fn('GetProgramBuildInfo',I,P,P,U,S,P,P)(program,dev,0x1183,len(log),log,None)
   raise RuntimeError(log.value.decode(errors='replace')[:1800])
  self.kernel=fn('CreateKernel',P,P,C,P)(program,b'project',ct.byref(err));self.ok(err.value)
  self.alloc=fn('CreateBuffer',P,P,T,S,P,P)
  self.put=fn('EnqueueWriteBuffer',I,P,P,U,S,S,P,U,P,P)
  self.get=fn('EnqueueReadBuffer',I,P,P,U,S,S,P,U,P,P)
  self.go=fn('EnqueueNDRangeKernel',I,P,P,U,P,P,P,U,P,P)
  self.arg=fn('SetKernelArg',I,P,U,S,P)
  self.b=[]
  for i in range(4):
   mem=P(self.alloc(self.ctx,1,B*1024*4 if i!=3 else 8192,None,ct.byref(err)));self.ok(err.value)
   self.b.append(mem);self.ok(self.arg(self.kernel,i,ct.sizeof(P),ct.byref(mem)))
  w=np.exp(2j*np.pi*np.arange(1024)/2048).astype('complex64')
  self.ok(self.put(self.q,self.b[3],1,0,w.nbytes,w.ctypes.data,0,None,None))
 def calc(self,y,bounds,mode,steps,k0,inc):
  out=np.empty_like(y)
  for j,val in enumerate([mode,steps,k0,inc]):
   self.ok(self.arg(self.kernel,j+4,4,ct.byref(I(val))))
  for t in range(0,len(y),B):
   cut=slice(t,t+B);z=out[cut]
   for r,a in enumerate([y[cut],bounds[cut]]):self.ok(self.put(self.q,self.b[r],1,0,a.nbytes,a.ctypes.data,0,None,None))
   self.ok(self.go(self.q,self.kernel,1,None,ct.byref(S(len(z)*256)),ct.byref(S(256)),0,None,None))
   self.ok(self.get(self.q,self.b[2],1,0,z.nbytes,z.ctypes.data,0,None,None))
  return out
def cpu(y,r,mode,steps,k0,inc):
 p=rfft(y.astype('f'),2048,axis=1);w=p.copy()
 for it in range(steps-1):
  z=2*p-w;k=k0+inc*(it//3)
  bound=np.partition(abs(z),-k,axis=1)[:,-k,None]
  w+=np.where(abs(z)>=bound,z,0)-p
  a=irfft(w,axis=1)[:,:1024]
  v=np.where(r>0,np.clip(a,y,r),np.where(r<0,np.clip(a,r,y),y))
  p=w+rfft(v-a,2048,axis=1) if mode else rfft(v,2048,axis=1)
 return v
device=None
def restore(x,pos=.70,neg=.54,sr=44100,mode=0,steps=46,k0=14,inc=4):
 global device
 if device is None:device=CL()
 x=x.astype('f')
 pad=1024
 xpad=np.pad(x,(pad,pad+-len(x)%256),mode='reflect')
 # Saturation constraints preserve all reliable samples and at least the observed peak height.
 lim=np.where(xpad>=pos-2e-7,2.65*pos,np.where(xpad<=-neg+2e-7,-2.85*neg,0.)).astype('f')
 win=np.sin(np.pi*(np.arange(pad)+.5)/pad).astype('f')
 def frames(x):return (np.lib.stride_tricks.sliding_window_view(x,pad)[::256]*win).copy()
 y=frames(xpad);r=frames(lim)
 index=np.where((r!=0).any(axis=1))[0]
 if not len(index):return x.copy()
 v=device.calc(y[index],r[index],mode,steps,k0,inc)
 assert np.isfinite(v).all()
 y[index]=v
 z=np.zeros_like(xpad)
 for i in range(4):
  a=(y[i::4]*win).ravel();z[i*256:i*256+len(a)]+=a*.5
 return np.where(lim[pad:pad+len(x)]==0,x,z[pad:pad+len(x)])
if __name__=='__main__':
 print('READY',flush=True)
 device=CL()
 g=np.random.default_rng(4311)
 a=g.normal(0,.62,(24,1024)).astype('f')
 y=np.clip(a,-.54,.70);bounds=np.where(y>=.70,1.87,np.where(y<=-.54,-1.65,0)).astype('f')
 for variant in (0,1):
  for steps in [2,5,15]:
   v=cpu(y,bounds,variant,steps,16,4);z=device.calc(y,bounds,variant,steps,16,4)
   print(variant,steps,'diff RMS',np.std(z-v),'p99',np.percentile(abs(z-v),99),'pred',np.max(abs(z)),flush=True)
 t=np.arange(44100*2)/44100
 a=(.9*np.sin(2*np.pi*198.5*t)+.4*np.sin(2*np.pi*403*t)+.04*g.normal(size=len(t))).astype('f')
 y=np.clip(a,-.54,.70)
 for variant in (0,1):
  begin=time.time()
  v=restore(y,mode=variant)
  print(variant,'improvement',20*np.log10(np.std(a-y)/np.std(a-v)),'time',time.time()-begin,'peak',abs(v).max(),flush=True)
