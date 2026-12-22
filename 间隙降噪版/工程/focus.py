from base import *
from scipy.fft import rfft,irfft
from scipy.ndimage import gaussian_filter1d as sm, maximum_filter1d as mx
from scipy.interpolate import PchipInterpolator
from scipy.io import wavfile
N=6144;H=N//8
w=np.hanning(N+1)[:-1].astype('f')
f=np.fft.rfftfreq(N,1/fs)
K=np.searchsorted(f,1480)
def ease(x):
 return .5-.5*np.cos(np.pi*np.clip(x,0.,1.))
def shape(t,a,b,c,e):
 return ease((t-a)/(b-a))*ease((e-t)/(e-c))
def curve(nodes):return np.interp(f[:K],*zip(*nodes)).astype('f')
def speech(t):
 # Delay the reduction until after the last syllable, then get out of the way before the next one.
 gaps=[
 (0,0.5,2.13,2.405,9.6),(3.27,3.57,3.70,3.90,3.3),
 (5.21,5.47,5.59,5.82,2.1),(6.46,6.62,6.70,6.85,1.9),
 (8.31,8.73,8.87,9.13,6.5),(10.52,10.98,11.31,11.60,6.3),
 (12.68,13.12,13.43,13.76,7.5),(15.06,15.54,16.40,16.73,8.5),
 (17.78,18.21,19.02,19.30,8.1),(20.69,21.08,21.50,21.83,7.1),
 (23.48,23.93,25.02,25.33,8.9),(26.69,27.06,27.35,27.65,6.25),
 (29.20,29.67,30.10,30.39,6.1),(31.29,31.75,32.40,32.68,7.7),
 (33.78,34.15,34.56,34.85,7.0),(36.04,36.48,36.84,37.12,7.2),
 (38.59,38.88,39.27,39.47,5.4),(41.89,42.17,42.39,42.66,4.0),
 (44.03,44.27,44.48,44.67,4.5),(46.22,46.54,46.61,46.82,3.2)]
 level=np.zeros_like(t)
 for a,b,c,e,g in gaps:
  if e<t[0] or a>t[-1]:continue
  # Start releasing near the consonant, so the room does not swell first.
  if e in [13.76,16.73,19.30,21.83,27.65,30.39]:e+=.034
  c=max(c,e-(.13 if e<4 else .135))
  u=shape(t,a,b,c,e) if a else ease((e-t)/(e-c))
  level=np.maximum(level,g*u)
 return level
def process(y,guide,start,weight=1.):
 x=y.mean(1)
 pad=np.pad(x,(N,N+(-len(y))%H),mode='reflect')
 frames=np.lib.stride_tricks.sliding_window_view(pad,N)[::H]
 t=(np.arange(len(frames))*H-N//2)/fs+start
 z=rfft(frames*w)
 p=abs(z[:,:K*3])**2/(N*N*.1875)
 den=np.sum(p[:,:K*2],axis=1)
 # MDX is used only to locate phrases. No separated sound enters the output.
 v=np.pad(guide,(N,N+(-len(y))%H),mode='reflect')
 powv=(np.lib.stride_tricks.sliding_window_view(v,N)[::H]*w)**2
 ratio=db(sm(powv.mean(1)/.375,2)/(sm(den,2)+1.e-10))
 music=sm(ease((-ratio-3.5)/13.0),4.7)
 notes=np.zeros_like(music);inter=np.zeros_like(music)
 for a,b,kind,label in cues():
  if a<47 or a>t[-1]+1 or b<t[0]-1:continue
  v=shape(t,a-.27,a+.10,b-.06,b+.30)
  if kind=='Mark':inter=np.maximum(inter,v)
  elif kind in ['Solo','Reply']:notes=np.maximum(notes,v)
 stage=ease((t-46.76)/.80)*ease((1026.32-t)/.85)
 announcer=ease((47.62-t)/.70)
 room=stage*np.maximum(.96*music,.63*inter+.37*music)
 room=np.maximum(room,stage*.62*(1.-notes)*ease((-ratio-1.)/6.))
 room=sm(room,4.)
 # Tonal peaks, harmonics and new attack energy protect the sanxian and low singing.
 q=sm(p,1.4,axis=0)
 loc=sm(q,1,axis=1);wide=sm(q,6.,axis=1)
 ridge=ease((loc/(wide+1.e-14)-1.07)/2.35)
 harmonic=np.maximum(ridge[:,::2][:,:K],ridge[:,::3][:,:K])
 power=loc[:,:K]
 loud=ease((db(power)+43)/22.)
 tonal=ridge[:,:K]*(.35+.65*harmonic)
 prior=sm(power,4,axis=0)[np.maximum(0,np.arange(len(t))-7)]
 new=ease((db(power)-db(prior)-1)/10.)
 protect=np.maximum(.82*tonal+.18*loud,.26*harmonic+.74*loud)
 protect=np.maximum(protect,.53*new*loud)
 protect*=ease((db(power)+55)/17.)
 protect=sm(sm(mx(mx(protect,5,axis=1),5,axis=0),1.6,axis=1),2.7,axis=0)
 protect=np.clip(protect,0,1)
 base=curve([(0,6),(92,5),(134,3.3),(160,2.35),(198,1.85),(244,1.25),(312,.76),(370,.56),(415,.22),(475,0)])
 diffuse=curve([(0,6),(90,8.5),(112,10.5),(141,12.7),(177,12.2),(213,10.7),(262,9.4),(324,8.9),(370,8.1),(422,6.8),(480,5.5),(590,4.6),(720,3.4),(920,2.5),(1170,1.2),(1440,0)])
 late=ease((db(prior)-db(power)-.8)/11.)
 tail=curve([(0,1),(150,1.4),(295,2.7),(420,3.0),(575,3.3),(850,2.3),(1200,1.0),(1460,0)])
 rem=base+diffuse*(1.-protect)**1.18+late*tail*(1-.74*protect)
 subtract=room[:,None]*rem
 speechgap=speech(t)
 # Long late reflections between the names and three distinct handling bumps at the podium.
 if t[0]<48:
  quiet=sm(ease((-db(den)-15)/12.),3.1)*announcer
  opening=curve([(0,12),(110,11),(155,10.3),(210,8.5),(255,6.3),(327,7.1),(362,6.8),(445,4.2),(558,2.7),(780,1.5),(1250,.6),(1450,0)])
  pause=np.maximum(quiet*.65,np.minimum(speechgap/6.8,1.))
  vocal=ease((db(den)+21.)/10.)
  direct=sm(mx(vocal,5),1.7)
  subtract+=(announcer*(1-.79*direct))[:,None]*((.18+.46*(1-protect))*diffuse+late*tail*(1.-.64*protect))
  subtract+=pause[:,None]*opening*(1.-.36*protect)
  bumps=shape(t,3.22,3.44,3.73,3.95)*5.0+shape(t,38.60,38.87,39.36,39.68)*9.9+shape(t,44.19,44.40,44.58,44.79)*8.8
  subtract+=bumps[:,None]*curve([(0,1),(198,1),(293,.78),(370,.66),(440,.33),(590,0)])
  # Gentle reduction of low-level wash in the upper register, stopping before each new name.
  bed=sm(ease((-db(den)-22)/13.)*(1.-direct),1.8)*announcer
  speechgap=np.maximum(speechgap,bed*5.3)
  # Damp residual room hiss at the lead-in to the next syllable, using per-band
  # energy so a quiet consonant can open its own band before the vowel starts.
  n0=np.searchsorted(f,1100)
  nr=sm(sm(abs(z[:,n0:])**2,5.5,axis=1),1.38,axis=0)
  rms=db(nr/(N*N*.1875))
  threshold=np.interp(f[n0:],[1100,1900,4200,6900,10500,13500,22050],[-53,-57,-66,-70,-78,-84,-96])
  wash=sm(ease((threshold-rms+7)/14),2,axis=0)
  lift=np.interp(f[n0:],[1100,1550,3500,8900,13800,17500],[0,2.7,4.7,5.8,4.8,0])
  z[:,n0:]*=(amp(-wash*lift*announcer[:,None]*weight)).astype('f')
 # A broad, slowly varying response. Outside the speech gaps the upper spectrum is passed unchanged.
 subtract=sm(sm(subtract,1.4,axis=1),2.25,axis=0)
 if start<48:
  z[:,:K]*=amp(-weight*subtract).astype('f')
  z-=rfft(frames*w)
 else:
  z[:,:K]*=(amp(-weight*subtract)-1.).astype('f')
  z[:,K:]=0
 delta=irfft(z)*w/(.375*N/H)
 out=np.zeros_like(pad)
 for j in range(N//H):
  v=delta[j::N//H].ravel();out[j*H:j*H+len(v)]+=v
 delta=out[N:N+len(y)]
 res=y+delta[:,None]
 if start<48:
  env=PchipInterpolator(t,speechgap)(np.arange(len(y))/fs+start)
  res*=amp(-weight*env).astype('f')[:,None]
 return res.astype('f')
def guide():return np.memmap(root/'精修混音版/工程/guide.f32','<f4','r')
def trial():
 y=getp();v=guide()
 for a,b in [(0,47),(73,95),(150,161),(294,304),(691,713),(761,775),(980,990)]:
  i=max(0,a-1);j=b+1;start=(a-i)*fs
  r=process(clip(y,i,j),clip(v,i,j),i)[start:start+(b-a)*fs]
  wavfile.write(d/f'test{a}.wav',fs,r)
  print(a, 'rms diff', round(float(db(r.var()/clip(y,a,b).var())),2),'peak',round(float(abs(r).max()),3),flush=True)
if __name__=='__main__':
 print('READY',flush=True);trial()
