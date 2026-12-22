"""Noise, late reflections, resonances and vocal space. Apply one real mask to the original mix."""
import numpy as np, time, sys
from scipy.fft import rfft, irfft
from scipy.ndimage import gaussian_filter1d as smooth
from measure import r as sr, d, raw
N=4096;H=1024
w=np.hanning(N+1)[:-1].astype('f')
f=np.fft.rfftfreq(N,1/sr)
def curve(x,y):return np.interp(f,x,y).astype('f')
def bell(fc,octave):
 return np.exp(-.5*(np.log2(np.maximum(f,10)/fc)/octave)**2).astype('f')
def sat(x):return np.clip(x,0,1)
def frames(x):return np.lib.stride_tricks.sliding_window_view(x,N)[::H]
def power(z):return z.real*z.real+z.imag*z.imag
def blur(x,freq=1.6,t=1.2):return smooth(smooth(x,freq,axis=1),t,axis=0)
def room(x):
 spans=[(8.97,9.11),(11.40,11.54),(16.17,16.46),(18.68,19.03),(21.64,21.81),(24.92,25.18),(32.32,32.52)]
 p=np.vstack([power(rfft(frames(x[round(a*sr):round(b*sr)])*w)) for a,b in spans])
 return smooth(np.percentile(p,43,axis=0),1.85).astype('f')
def psd(x):
 return np.pad(x,(N,N+-len(x)%H),mode='reflect')
def mix(m,v):
 bed=room(m)
 x=psd(m); vx=psd(v)
 fx=frames(x);fv=frames(vx)
 out=np.zeros_like(x)
 eq=curve([0,55,90,108,134,160,195,240,325,425,525,655,785,920,1070,1250,1520,1950,2450,2950,3550,4150,5150,6200,7900,9400,11800,15100,20000],
          [-4,-4.8,-5.7,-4.6,-1.3,-.9,-.55,-.05,.32,-.05,-.93,-2.26,-2.48,-1.55,-.65,.15,1.18,1.56,1.07,.33,.20,.44,.62,.83,.65,.0,-.8,-2,-4])
 nr=curve([0,120,160,210,290,500,1300,2600,5800,8400,12200,16000],[14,14,11,10,9,8.5,8.2,8.6,10.8,12.5,14,15])
 clash=curve([0,180,270,400,600,850,1250,1850,2650,3350,4200,6300,10500],[0,.08,.18,.52,.88,.93,1,.90,.68,.40,.14,.02,0])
 body=bell(710,.49)
 edge=bell(2880,.6)
 flat=curve([0,130,250,390,550,1100,1800,3000,5700,12000],[.1,.25,.5,.78,1,1,.9,.95,.88,.66])
 # A background estimate is linked in time to prevent narrow holes in sustained syllables.
 for st in range(0,len(fx),448):
  lo=max(st-64,0);hi=min(st+448+64,len(fx))
  t=((np.arange(lo,hi)*H-N//2)/sr).astype('f')
  A=rfft(fx[lo:hi]*w);V=rfft(fv[lo:hi]*w)
  S=power(A)
  P=blur(S)
  floor=bed[None,:]*3.65+1.e-8
  bedratio=floor/(floor+P)
  denoise=(nr+1.9)*blur(bedratio,2,1.35)
  # Estimate late energy from preceding 70–300 ms, exempt fresh attacks and steady tones.
  lag=smooth(P,4,axis=0,mode='nearest')
  prior=lag[np.maximum(0,np.arange(len(lag))-7)]
  late=sat((prior-1.45*P)/(prior+3*P+2.5*floor))
  derev=blur(late,2.5,1.1)*flat*(3.15+1.6*sat((47.-t)/.6)[:,None])
  # Estimate soft overlap, never use the MDX waveform in the sum.
  pv=power(V);pi=power(A-V)
  voice=blur(pv,3.3,2.)
  backing=blur(pi,3.3,2.)
  weight=voice/(voice+backing+floor)
  voc=smooth(pv[:,20:285].sum(1),11,mode='nearest')
  tot=smooth(S[:,20:285].sum(1),11,mode='nearest')
  activity=smooth(sat((voc/(tot+1)-.045)/.30),5.5)
  activity*=sat((t-46.5)/.7)
  space=activity[:,None]*(1-weight)*clash*2.85
  # Individual time-frequency bins rise & return slowly, and pluck attacks stay intact.
  space*=1-.54*sat((P-prior)/(P+prior+floor))
  space=blur(space,2.5,1.55)
  def energy(a,b):
   return S[:,(f>=a)&(f<b)].sum(axis=1)*(2/(N*N*.375))
  loud=energy(480,1030); sharp=energy(1700,5300)
  ring=smooth(sat((10*np.log10(loud+1e-10)+12.)/7.),3.5)
  bite=smooth(sat((10*np.log10(sharp+1e-10)+20.5)/6.5),3.3)
  box=ring[:,None]*body*(.86+1.19*activity[:,None])
  harsh=bite[:,None]*edge*2.55
  # Local microphone and floor thumps. Avoid broad dips where they coincide with a consonant.
  rumble=np.zeros(len(t),'f')
  for a,b,k in [(30.3,30.40,2),(37,37.1,1.8),(38.93,39.02,3),(39.298,39.549,4),(40.56,40.95,3.5),(44.42,44.56,2.7),(1026.58,1026.96,5)]:
   rumble+=sat((t-a+.08)/.08)*sat((b+.08-t)/.08)*k
  local=rumble[:,None]*bell(94,.30)
  # The brightest interludes and one sharp tutti stroke, with long handles.
  for a,b,k,fade in [(262.2,266.5,1.15,.68),(335.8,339.9,1.35,.75),(503.6,507.2,1.15,.62),(731.75,732.27,1.50,.33)]:
   envelope=sat((t-a+fade)/fade)*sat((b+fade-t)/fade)
   local+=(envelope*k)[:,None]*curve([0,1100,2150,4200,6900,8900,11300],[0,0,.58,1,1,.45,0])*(1-.72*weight)
  local+=sat((t-1025.92)/.09)[:,None]*sat((1026.28-t)/.16)[:,None]*curve([0,1400,2200,4000,9000],[0,0,3,6,5])
  # Additional low-frequency isolation at the start, and preserve the last string decay.
  local+=sat((2.60-t)/.16)[:,None]*curve([0,85,165,220,305,410,520],[19,21,16,8,3,1,0])
  local+=sat((t-1024.60)/1.30)[:,None]*curve([0,150,240,355],[7,7,3,0])
  derev*=1-.83*sat((t-1024.4)/.18)[:,None]
  change=eq-denoise-derev-space-box-harsh-local
  sl=slice(st-lo,st-lo+min(448,len(fx)-st))
  y=irfft(A[sl]*(10**(.05*change[sl])))*w*(1/1.5)
  for j in range(4):
   q=y[j::4].ravel();out[(st+j)*H:(st+j)*H+len(q)]+=q
  if st%(448*20)==0:print('spectral',round(st*H/sr),round(time.monotonic()-clock,1),flush=True)
 return out[N:N+len(m)]
if __name__=='__main__':
 clock=time.monotonic()
 print('READY',flush=True)
 refined='--refined' in sys.argv
 m=raw('refined' if refined else 'repair');v=raw('guide')
 assert len(v)==len(m)
 y=mix(m,v)
 assert np.isfinite(y).all()
 y.astype('f').tofile(d/('balance.f32' if refined else 'tone.f32'))
 print('DONE',len(y),np.std(y),np.max(abs(y)),round(time.monotonic()-clock,1),flush=True)
