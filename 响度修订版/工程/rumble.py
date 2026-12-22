"""Work from the verified lossless mix, leaving the performance and timing intact."""
from design import *
from scipy.fft import irfft
from scipy.ndimage import maximum_filter1d as hold,gaussian_filter1d as sm
clean=d/'controlled.f32'
def smoothstep(x):
 x=np.clip(x,0,1);return x*x*(3.-2.*x)
def lowdelta(x,start):
 # Analyze at 11025 Hz. The original high band and the entire difference channel bypass this operation.
 sig=resample_poly(x.mean(1),1,4)
 N=2048;H=128;w=np.hanning(N+1)[:-1].astype('f')
 f=np.fft.rfftfreq(N,4/sr)
 u=np.pad(sig,(N,N+(-len(sig))%H),mode='reflect')
 z=rfft(np.lib.stride_tricks.sliding_window_view(u,N)[::H]*w)
 k=np.searchsorted(f,445)
 freq=f[:k]
 a=abs(z[:,:k])**2/(.1875*N*N)
 # Distinguish moving tonal ridges from diffuse low-frequency noise. Protect low notes and their attacks.
 power=sm(a,1.15,axis=0)
 spread=sm(power,6.4,axis=1)
 narrow=sm(power,.85,axis=1)
 tone=smoothstep((narrow/(spread+1.e-12)-1.12)/2.52)
 harmonic=sm(abs(z[:,:k*3])**2/(.1875*N*N),1.6,axis=0)
 ridge=sm(harmonic,1.3,axis=1)/np.maximum(1e-10,sm(harmonic,8.,axis=1))
 support=smoothstep((np.maximum(ridge[:,::2][:,:k],ridge[:,::3][:,:k])-1.05)/1.78)
 strength=smoothstep((10*np.log10(narrow+1.e-14)+49.)/20.)
 protect=np.maximum(.94*tone+.06*support,.38*support+.62*strength)
 protect*=smoothstep((10*np.log10(narrow+1.e-14)+58.)/20.)
 protect=sm(sm(hold(hold(protect,5,axis=1),7,axis=0),1.24,axis=1),4.1,axis=0)
 # Smooth, shallow response for supported music. The 89-92 Hz energy is strongest at a few individual events.
 fixed=np.interp(freq,[0,58,73,87,94,101,110,120,135,150,170,210,280,355,430],
                            [22,17,14,12,11,7.2,3.6,1.72,.64,.26,.13,.08,.03,0,0])
 noise=np.interp(freq,[0,55,82,95,110,125,150,180,205,245,290,345,420],
                            [1,2,3.8,5.3,7.3,8.5,8.,6.9,5.8,4.2,2.8,1.35,0])
 extra=noise*(1-protect)**1.12
 times=(np.arange(len(z))*H-N/2)*4/sr+start
 # Keep incidental noise between early announcements in the background as volume rises.
 intro=1-smoothstep((times-45.7)/1.5)
 extra*=1+.14*intro[:,None]
 z[:,:k]*=(amp(-(fixed+extra))-1).astype('f');z[:,k:]=0
 v=irfft(z)*w/(.375*N/H);delta=np.zeros_like(u)
 for j in range(N//H):
  b=v[j::N//H].ravel();delta[j*H:j*H+len(b)]+=b
 return resample_poly(delta[N:N+len(sig)],4,1)[:len(x)]
def make():
 orig=get()
 with clean.open('wb') as stream:
  for a in range(0,len(orig),20*sr):
   b=min(a+20*sr,len(orig));i=max(0,a-sr*2);j=min(len(orig),b+2*sr)
   sig=orig[i:j];s=sig+lowdelta(sig,i/sr)[:,None]
   assert np.isfinite(s).all()
   s[a-i:b-i].astype('<f4').tofile(stream)
   if a%(200*sr)==0:print('cleaned',a/sr,flush=True)
 assert clean.stat().st_size==length*8
def readclean():
 return np.memmap(clean,'<f4','r',shape=(length,2))
def newpeaks():
 return np.load(d/'adj_peaks.npy')
if __name__=='__main__':
 print('READY',flush=True);make()
 p=peakcurve(readclean())
 np.save(d/'adj_peaks.npy',p)
 trial(p)
 print('done',flush=True)
