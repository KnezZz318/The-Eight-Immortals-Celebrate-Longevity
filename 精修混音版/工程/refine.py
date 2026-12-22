"""Optional second pass, using stricter spectral sparsity on long clipped peaks."""
from restore import *
from measure import raw
import spectral
def asp(x,steps=14):
 # Real rails are unequal. Keep short & uncertain peaks untouched. Constrain
 # the feasible set along the sign of each plateau, including AAC ripple.
 polarity=np.zeros_like(x);limit=np.zeros_like(x)
 for sign,rail,top in [(1,.675,.708),(-1,.509,.548)]:
  a=x*sign
  over=a>=rail
  over[1:-1]|=(over[2:]&over[:-2]&(a[1:-1]>rail-.024))
  idx=np.flatnonzero(np.diff(over.astype('i1'),prepend=np.int8(0),append=np.int8(0)))
  s=idx[::2];e=idx[1::2]
  k=(e-s>=5)&(e-s<=63)&(s>=5)&(e<len(x)-5)
  s=s[k];e=e[k]
  if not len(s):continue
  k=np.maximum.reduceat(a,np.column_stack((s,e)).ravel())[::2]>=top
  s=s[k];e=e[k];length=e-s
  conf=np.interp(length,[5,9,18,42,54,63],[.22,.53,.94,1,.79,.32])
  for i in range(63):
   sel=length>i;p=s[sel]+i
   u=(i+1)/(length[sel]+1.)
   polarity[p]=sign
   limit[p]=conf[sel]*np.minimum(1,7*u*(1-u))*1.13
 N=2048;H=N//4
 w=np.hanning(N+1)[:-1].astype('f')
 win=lambda a:np.lib.stride_tricks.sliding_window_view(a,N)[::H]
 tmp=np.pad(x,(N,N+-len(x)%H),mode='reflect')
 prev=np.zeros_like(x)
 g=np.interp(np.fft.rfftfreq(N,1/sr),[0,120,300,530,1200,2200,4000,8000,15000],[1.62,1.18,.90,.82,.99,1.18,1.56,2.35,4]).astype('f')
 for it in range(steps):
  Z=rfft(win(tmp)*w)
  A=abs(Z)
  knee=np.mean(A**2,axis=1,keepdims=True)**.5*g*(.6*.86**it)
  Z*=np.maximum(.02,1-knee/(A+1e-8))*(1/1.5)
  y=irfft(Z)*w
  buf=np.zeros_like(tmp)
  for j in range(4):
   v=y[j::4].ravel();buf[j*H:j*H+len(v)]+=v
  delta=polarity*np.clip(polarity*(buf[N:N+len(x)]-x),0,limit)
  tmp[N:N+len(x)]=x+delta+(it/(it+3.25))*(delta-prev)
  prev=delta
 return prev
def improve(m,h):
 # Preserve high-frequency sibilants and the original handling of low hum.
 baseline=project(m,*seed(m)[:2])
 delta=asp(m)
 def band(y):return filt(filt(y,'lowpass',4310,5),'highpass',126,3)
 a=band(delta)
 b=filt(filt(baseline,'lowpass',7550,4),'highpass',75,2)*.78
 blend=band(baseline)
 # Prevent boosting loud passages. No fast gain riding on syllable boundaries.
 def level(y):
  frame=4410
  return smooth((np.pad(y,(0,-len(y)%frame),mode='reflect').reshape(-1,frame)**2).mean(axis=1),2.1)
 new=h+.9*a-.64*blend-(b-.78*band(baseline))*.62
 g=np.clip(((level(h)+.0004)/(level(new)+.0004))**.43,.72,1)
 return new*np.interp(np.arange(len(m))/4410-.5,np.arange(len(g)),g).astype('f')
if __name__=='__main__':
 t0=time.monotonic()
 print('READY',flush=True)
 b=raw('before');v=raw('guide');z=raw('repair')
 if '--full' in sys.argv:
  stride=sr*10;pad=sr*2
  m=np.zeros_like(z)
  for k,t in enumerate(range(0,len(z),stride)):
   start=max(0,t-pad);end=min(t+stride+pad,len(z))
   cut=slice(start,end)
   a=improve(b[cut],z[cut])
   if t>0:a[:2*pad]*=np.linspace(0,1,2*pad)
   if end<len(z):a[-2*pad:]*=np.linspace(1,0,2*pad)
   m[cut]+=a
   if k%10==0:print('repairing',t//sr,round(time.monotonic()-t0,1),flush=True)
  assert len(m)==size and np.isfinite(m).all()
  m.tofile(d/'refined.f32')
 else:
  import scipy.io.wavfile as wav
  spectral.clock=t0
  # short diagnostic reel of real singing under the same EQ
  for name,orig in [('testA',z),('testB',b)]:
   bed=spectral.room(z)
   spectral.room=lambda _:bed
   out=[]
   for t in (3,57,428,887,1014):
    k=slice(sr*(t-2),sr*(t+10))
    a=z[k] if name=='testA' else improve(b[k],z[k])
    y=spectral.mix(a,v[k])[sr*2:-sr]
    out.append(y)
   wav.write(d/(name+'.wav'),sr,np.concatenate(out)*.22)
 print('DONE',time.monotonic()-t0)
