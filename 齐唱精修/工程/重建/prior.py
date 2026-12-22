"""An analytic patch-score / reverse-ODE control, NOT a neural diffusion checkpoint.
This script only processes fully synthetic data and never exports performance audio.
"""
from bench import *
from scipy.special import logsumexp
def bank():
 # Synthetic harmonic frames, randomized amplitudes, slopes and overtone weights.
 # No performer, no isolated timbre, no performance audio used to fit the prior.
 rng=np.random.default_rng(5129)
 cov=[]
 for lo,hi in [(110,205),(200,350),(350,510),(500,880)]:
  t=np.arange(64)[None,:]/r
  f=rng.uniform(lo,hi,(6000,1))
  block=sum(np.cos(t*k*f*2*np.pi+rng.uniform(0,2*np.pi,size=f.shape))*rng.uniform(.02,1.,size=f.shape)/k**.77 for k in range(1,11))
  for scale in [.45,.92,1.34]:
   lam,v=np.linalg.eigh(np.cov(block.T)*scale**2/(block.var())+np.eye(64)*.00013)
   cov.append([lam.astype('f'),v.astype('f')])
 return cov
def reverse(y,cov,seed):
 k=64;hop=16
 pad=k
 obs=np.pad(y,(pad,pad+-len(y)%hop),mode='reflect')
 x=obs+np.random.default_rng(seed).normal(0,.18,len(obs)).astype('f')
 schedule=np.geomspace(.18,.0055,24)
 for sigma,nxt in zip(schedule,np.r_[schedule[1:],0]):
  f=np.lib.stride_tricks.sliding_window_view(x,k)[::hop].copy().astype('f')
  weights=[];scores=[]
  for lam,U in cov:
   v=f@U;ev=lam+sigma**2
   weights.append(-.5*(np.sum(v*v/ev,axis=1)+np.log(ev).sum()))
   scores.append(-(v/ev)@U.T)
  a=np.array(weights);p=np.exp(a-logsumexp(a,axis=0))
  score=(p[:,:,None]*np.array(scores)).sum(axis=0)
  s=np.zeros(len(obs));count=np.zeros_like(s)
  for j in range(4):
   z=score[j::4].ravel();s[hop*j:hop*j+len(z)]+=z;count[hop*j:hop*j+len(z)]+=1
  # VE probability flow Euler step and the measurement constraint.
  x+=sigma*(sigma-nxt)*s/np.maximum(count,1)
  x=np.where(obs>=.73399,np.clip(x,obs,1.95),np.where(obs<=-.56999,np.clip(x,-1.8,obs),obs))
 return x[pad:pad+len(y)]
if __name__=='__main__':
 print('READY ODE',flush=True)
 cov=bank();data=[]
 for family,pct,mode,x,y in artificial():
  if family!='Known-beats' or mode!='hard':continue
  x=x[:11025];y=y[:11025]
  estimates=[reverse(y,cov,seed) for seed in (18,27,96)]
  gains=[round(float(db(rms(x-y)/rms(x-a))),3) for a in estimates]
  data.append(dict(clip=pct,delta_sdr_dB=gains,variation_rms=float(np.std(estimates,axis=0).mean())))
  print(data[-1],flush=True)
 (d/'prior.json').write_text(json.dumps(data,indent=2),encoding='utf8')
