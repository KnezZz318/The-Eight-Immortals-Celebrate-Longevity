"""Constrain changes to confirmed ensemble notes, preserving transients and broad dynamics."""
from takes import *
from chorus import energy,groups,comp
def load(a,name):
 return np.frombuffer(sp.check_output(['ffmpeg','-v','error','-i',str(dest/f'{a}_{name}.flac'),'-f','f32le','-']),dtype='f').reshape(-1,2)
def bandtrack(x):
 # Mean-square to a clean envelope in dB
 p=energy(x)
 return db(np.sqrt(sm(p,2.1)+1e-11))
def gaindb(x):return np.exp(x*(np.log(10)/20.))
def guard(a,b):
 x=load(a,'current');c=load(a,'Consensus');n=len(x)
 t=a+np.arange(n)/r
 active=np.zeros(n)
 for l,u,_,_ in groups():
  if u<=a or l>=b:continue
  active+=comp((t-l)/.24)*comp((u-t)/.20)
 y=x.mean(1)
 d0=c.mean(1)-y
 # Mask less than half the reconstructed change to avoid unverified substitution.
 z=y+.46*filt(d0,190,4650)
 e=bandtrack(y)
 attack=np.clip((np.abs(e-np.roll(e,5))-1.7)/4,0,1)
 protect=1.-.95*sm(np.maximum.reduce([np.roll(attack,i) for i in [-4,-2,0,2,4]]),3.8)
 adjust=np.zeros(n);lh=0;ly=0
 for edge,pct in [(125,0),(320,.12),(510,.14),(860,.14),(1350,.17),(2150,.23),(3350,.21),(5050,.18)]:
  sos=signal.butter(3,edge,btype='lowpass',fs=r,output='sos')
  u=signal.sosfiltfilt(sos,z);v=signal.sosfiltfilt(sos,y)
  ub=u-lh;vb=v-ly;lh=u;ly=v
  if not pct:continue
  src=bandtrack(vb);est=bandtrack(ub)
  mod=lambda a:sm(a,2.25)-sm(a,11)
  # Avoid following deep notches between syllables, and preserve the sung pitch.
  link=np.clip((src+49)/14,0,1)*protect
  corr=.88*np.tanh((mod(src)*(1-pct)-mod(est))/.88)*link
  gain=gaindb(np.interp(np.arange(n)/220.5-.5,np.arange(len(src)),corr))
  adjust+=ub*(gain-1)
 out=(x+((z-y+adjust)*active)[:,None]).astype('f')
 out*=rms(x)/rms(out)
 return out
def analyze(x,frequency=165):
 x=x.mean(1);n=len(x);w=np.hanning(n);px=abs(rfft(x*w))**2
 f=np.fft.rfftfreq(n,1/r)
 bands=[np.sum(px[abs(f-k*frequency)<(4+k)]) for k in [1,2,3,4,5]]
 return [round(10*np.log10(v/bands[0]),2) for v in bands[1:]]
if __name__=='__main__':
 print('READY',flush=True)
 rows=[];harm=[]
 for a,b in trials:
  z=guard(a,b)
  l=output(z,dest/f'{a}_Guarded.flac')
  x=load(a,'current')
  rows.append([a,b,'Guarded',l,*stats(z),round(db(rms(z-x)/rms(x)),2)])
  print(rows[-1],flush=True)
  for key in labels+['Guarded']:
   h=load(a,key)
   if a==695:harm.append([key]+analyze(h[int(7.15*r):int(9.32*r)]))
   if key in ('current','Guarded'):print(a,key,'mod',round(stats(h)[0],3),flush=True)
 file=dest/'各版实测.csv'
 dat=[v for v in csv.reader(file.read_text(encoding='utf-8-sig').splitlines()) if len(v)>2 and v[2]!='Guarded']
 with file.open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(dat+rows)
 with (dest/'谐波邻带.csv').open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows([['702.15–704.32s','330Hz','495Hz','660Hz','825Hz']]+harm)
 print('DONE',flush=True)
