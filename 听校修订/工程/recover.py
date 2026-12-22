"""Local EQ for one short tape-dull interval. Input is the published lossless 24 bit mix.
No spectral grafts, no new notes, no retiming. All timestamps are seconds from P15."""
from audioio import *
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from scipy.fft import rfft,irfft
import sys
start=756;stop=775
def db(x):return 10*np.log10(np.maximum(x,1e-15))
def amp(a):return 10**(.05*a)
def apply(y,scale=1.0):
 # Smooth log gain through time and frequency. Only alter the mid signal.
 # Anchors from P15 and 4 other takes of the repeating structure in the same passage.
 freqs=[0,165,300,510,750,1050,1500,2100,3000,3950,4900,6100,7050,8550,10300,12500,22050]
 air=[0,0,-.08,-.25,-.18,.28,.76,1.3,1.65,2.1,2.65,2.9,2.6,1.55,.55,0,0]
 voice=[0,0,-.15,-.42,-.29,.45,1.24,1.68,2.32,2.92,3.6,4.3,4,2.15,.83,0,0]
 fill=[0,0,-.08,-.15,.42,1.95,3.5,4.18,5.3,6.51,8.3,9.24,8.63,5.45,1.6,0,0]
 answer=[0,0,-.39,-.82,-.6,.6,1.85,2.14,2.83,3.37,4.03,4.72,4.12,2.32,.78,0,0]
 keys=[(758.12,air,0),(758.8,air,.22),(759.65,air,.90),(760.56,air,1.0),(761.35,air,.70),
       (762.28,air,.74),(763.06,voice,.9),(763.66,voice,1.),(763.98,voice,1.13),
       (764.50,fill,.96),(765.24,fill,1.0),(766.44,fill,1.0),(766.73,fill,.94),
       (767.04,answer,.91),(767.84,answer,.93),(768.65,answer,1.0),(769.31,answer,.98),
       (769.70,answer,.74),(770.26,air,.55),(770.93,air,.18),(771.72,air,0.)]
 n=1536; hop=192
 pad=np.pad(y.mean(1).astype('d'),(n,n+(-len(y))%hop),mode='reflect')
 w=np.hanning(n+1)[:-1]
 frames=np.lib.stride_tricks.sliding_window_view(pad,n)[::hop]
 Z=rfft(frames*w)
 f=np.fft.rfftfreq(n,1/sr)
 t=start+(np.arange(len(Z))*hop-n//2)/sr
 tt,G=zip(*[(a,np.array(b)*c) for a,b,c in keys])
 controls=PchipInterpolator(tt,np.array(G),axis=0)(np.clip(t,tt[0],tt[-1]))
 controls=gaussian_filter1d(controls,.061*sr/hop,axis=0)*scale
 # Keep hard claps and sibilants below the bright peaks elsewhere, with slow release.
 for lo,hi,top,sel in [(1480,3600,-17.6,slice(6,10)),(3800,8150,-24.4,slice(10,15))]:
  energy=np.sum(abs(Z[:,(f>lo)&(f<hi)])**2,axis=1)*2/(n*w.dot(w))
  peak=maximum_filter1d(db(energy),int(.074*sr/hop))
  available=top-peak
  need=np.mean(controls[:,sel],axis=1)
  protect=gaussian_filter1d(np.clip((need-available+1.1)/6,0,1),.082*sr/hop)
  controls[:,sel]*=(1-.67*protect[:,None])
 gain=PchipInterpolator(freqs,controls,axis=1)(f)
 correction=irfft(Z*(amp(gain)-1))*w/(n/hop*.375)
 delta=np.zeros_like(pad)
 for o in range(n//hop):
  row=correction[o::n//hop].ravel()
  delta[o*hop:o*hop+len(row)]+=row
 delta=delta[n:n+len(y)]
 # Explicit silence outside support, including overlap past the two endpoints.
 u=start+np.arange(len(y))/sr
 for a in (u-758,772-u):delta*=.5-.5*np.cos(np.pi*np.clip(a/.35,0,1))
 z=y+delta[:,None]
 print('gain range dB, max change per 10ms',np.round([gain.min(),gain.max(),abs(np.diff(gain,axis=0)).max()*.01*sr/hop],3),flush=True)
 return z.astype('f')
def measure_piece(x):
 vals=[]
 for a,b in [(759.2,761.10),(761.2,764.10),(764.28,766.88),(766.96,769.8),(769.8,771.76),(759,774)]:
  y=x[round((a-start)*sr):round((b-start)*sr)].mean(1)
  win=np.hanning(1764)
  z=abs(rfft(y[:len(y)//1764*1764].reshape(-1,1764)*win))**2
  pow=np.add.reduceat(z.mean(0)*2/(1764*win.dot(win)),np.array([100,1000,2500,4500,8000,12000])//25)
  vals.append([a,*(db(pow[:-1])-db(y.var())),db(y.var()),db(np.max(y**2))])
 return np.round(vals,2)
def preview():
 orig=excerpt(master,start,stop)
 for label,mag in [('A',0),('B',.75),('C',1.),('D',1.2)]:
  y=orig if mag==0 else apply(orig,mag)
  print(label,measure_piece(y),flush=True)
  print(audition(d/'工程'/('试听'+label+'.flac'),y[3*sr:-sr]),flush=True)
if __name__=='__main__':preview()
