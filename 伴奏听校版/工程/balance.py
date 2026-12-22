from base import *
from scipy.interpolate import PchipInterpolator
from scipy.io import wavfile
N=4096; H=512
f=np.fft.rfftfreq(N,1/sr)
w=np.hanning(N+1)[:-1].astype('f')
def step(x):
 return .5-.5*np.cos(np.pi*np.clip(x,0,1))
def gate(t,a,b,c,e):
 return step((t-a)/(b-a))*step((e-t)/(e-c))
rides=[
 (764.036,764.35,766.67,766.99,3.18),(801.40,801.82,803.39,803.75,2.60),
 (373.28,373.72,375.78,376.31,.94),(534.57,534.98,537.06,537.44,1.03),(906.12,906.54,908.73,909.12,.85),
 (308.90,309.17,310.09,310.36,1.50),(343.90,344.14,344.78,345.03,.99),
 (525.98,526.25,526.95,527.19,1.68),(913.03,913.28,914.12,914.39,1.15),
 (835.04,835.36,836.05,836.28,.85)]
def delta(y,xx,v,at,stems=1.0,fills=1.):
 # Guide is for detecting partials. Apply a real gain to the current recording.
 def frames(x):return np.lib.stride_tricks.sliding_window_view(np.pad(x,(N,N+(-len(x))%H),mode='reflect'),N)[::H]
 def transform(x):return rfft(frames(x)*w)
 def blur(a,fr=1.2,ti=1.6):return sm(sm(a,fr,axis=1),ti,axis=0)
 t=at+(np.arange(len(frames(v)))*H-N/2)/sr
 Z=transform(y.mean(1))
 F=np.searchsorted(f,5200.)
 freq=f[:F]
 def curve(nodes):return np.interp(freq,*zip(*nodes)).astype('f')
 low=sosfiltfilt(butter(2,42,fs=sr,btype='high',output='sos'),xx.mean(1)).astype('f')
 V=transform(v)[:,:F];B=transform(low-v)[:,:F]
 power=lambda z:(abs(z)**2)/(N*N*.1875)
 bp=power(B);vp=power(V);zp=power(Z[:,:F])
 # Broad and local evidence for a string partial, excluding non-tonal claps and guide leakage.
 bv=blur(bp);vv=blur(vp)
 ratio=bv/(bv+vv+1.e-12)
 pitch=step((sm(bp,1.75,axis=0)/(sm(bv,6.5,axis=1)+1.e-12)-.87)/2.8)
 partial=sm(hold(pitch,3,axis=1),.95,axis=1)
 bandpower=lambda x: sm(x[:,28:250].sum(1),5.2)
 br=bandpower(bp);vr=bandpower(vp)
 domination=db(vr)-db(br)
 crowded=step((domination+10)/13)
 guard=step((db(bv)+54)/17.)*step((db(blur(zp))+56)/18)
 bright=sm(db(power(Z[:,310:745]).sum(1)),2.)
 pluck=1-.63*step((bright+22.)/11.)
 safe=step((t-47.1)/1.3)*step((1025.65-t)/1.4)
 chorus=np.zeros_like(t)
 for a,b,k,lyric in cues():
  if k=='Reply' and b>=t[0]-.5 and a<=t[-1]+.5:
   chorus=np.maximum(chorus,gate(t,a-.22,a+.08,b-.03,b+.21))
 # Extra reserve for identifiable accompaniment under the voice.
 shape=curve([(0,0),(215,0),(290,.07),(380,.44),(470,.8),(620,1),(900,1),(1330,.94),(1860,.92),(2350,.65),(3020,.37),(3550,.09),(4350,0)])
 conf=blur(step((ratio-.15)/.70)*guard*(.30+.70*partial),1.2,2.4)
 strength=(2.44+1.82*step((domination+.5)/11))*crowded*(1-.58*chorus)*pluck*safe
 adjust=stems*shape*conf*strength[:,None]
 # Instrumental bridges. Keep the natural fall into the response and lift the decaying string body.
 timegain=np.zeros_like(t)
 for a,b,c,e,amount in rides:
  timegain+=amount*gate(t,a,b,c,e)
 prev_gain=np.load(r/'响度修订版/工程/gain.npy',mmap_mode='r')
 lo=max(0,int(t[0]*400)-3);hi=min(len(prev_gain),int(t[-1]*400)+4)
 look=np.interp(t,(np.arange(lo,hi)+.5)/400.,prev_gain[lo:hi])
 extra=1+gate(t,764.02,764.35,766.67,766.96)*np.clip((3.58-sm(look,4))*.15,-.12,.16)
 filler=curve([(0,0),(140,0),(223,.04),(320,.22),(410,.66),(530,.95),(700,1.0),(1100,1.04),(1600,1.12),(2150,1.08),(3060,.87),(3880,.53),(4800,.18),(5160,0)])
 # Do not enlarge a drum attack or an overdriven syllable at either end.
 brightguard=1-.40*step((bright+19.)/8.)
 direct=sm(step((-domination+1.)/7.),3.3)
 fillamt=timegain*extra*brightguard*(.68+.32*direct)
 adjust=adjust*(1-step(timegain/.7)[:,None])+fills*fillamt[:,None]*filler
 adjust=sm(adjust,1.42,axis=0)
 Z[:,:F]*=(amp(adjust)-1).astype('f')
 Z[:,F:]=0
 dlt=irfft(Z)*w/(.375*N/H)
 res=np.zeros(len(y)+2*N+(-len(y))%H,'f')
 for j in range(N//H):
  b=dlt[j::N//H].ravel();res[j*H:j*H+len(b)]+=b
 return res[N:N+len(y)]
def truepeak(y):
 p=resample_poly(y,4,1,axis=0,window=('kaiser',9.))
 return db(np.max(p*p))
def ceiling(y,diff,limit=-.88):
 # The minimum linked reduction needed at this instant. Smooth the approach and the release.
 pick=y+diff[:,None]
 p=abs(resample_poly(pick,4,1,axis=0,window=('kaiser',9.))).max(1)
 peak=db(np.maximum.reduceat(p*p,np.arange(0,len(p),441)))
 need=np.maximum(0,peak-limit)
 def curve(lead,tail,sigma):
  return sm(hold(need,lead+tail+1,origin=tail-(lead+tail+1)//2,mode='nearest'),sigma)
 red=.81*curve(4,8,1.95)+.19*curve(9,17,4.45)
 red=np.maximum(red,hold(need,3))
 red=sm(red,.62)
 red=np.maximum(red,need)
 ctrl=PchipInterpolator(np.arange(len(red)),red)(np.clip((np.arange(len(y))+.5)*4/441-.5,0,len(red)-1))
 out=pick*amp(-ctrl).astype('f')[:,None]
 return out,red
def run(y,x,v,a,b,stems=1.,fills=1.):
 i=max(a-1,0);j=min(b+1,len(y)/sr)
 z=part(y,i,j);inc=delta(z,part(x,i,j),part(v,i,j),i,stems,fills)
 out,ctrl=ceiling(z,inc)
 return part(out,a-i,b-i), ctrl
def trial():
 y=getp();x=orig();v=guide()
 for a,b in [(760,772),(797,808),(306,313),(523,530),(383,394),(445,453),(834,844),(879,889),(65,75),(1012,1022)]:
  s=part(y,a,b)
  z,g=run(y,x,v,a,b)
  wavfile.write(d/f'test{a}.wav',sr,z)
  print(a,'dK, dpeak,TP,lim',*np.round([db(k2(z).mean()/k2(s).mean()),db(z.var()/s.var()),truepeak(z),g.max()],3),flush=True)
  for u,w2,k,txt in cues():
   if k=='Mark' and a<=u<w2<=b:
    print(u,'old-new k',np.round([db(np.mean(k2(part(x,u-a,w2-a))))-.691 for x in [s,z]],2),flush=True)
if __name__=='__main__':
 print('READY',flush=True);trial()
