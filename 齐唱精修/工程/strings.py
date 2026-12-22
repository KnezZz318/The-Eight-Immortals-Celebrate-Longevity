"""Use the existing instrument estimate as a control, not a replacement track."""
from chorus import *
from scipy.fft import rfft,irfft
from scipy.ndimage import gaussian_filter1d as sm
release=d.parents[1]/'八仙庆寿成片'
release.mkdir(exist_ok=True)
newmaster=release/'八仙庆寿 · 弦声版.flac'
def reshape_mix():
 src=np.memmap(d/'ensemble.f32',mode='r',dtype='f').reshape(-1,2)
 v=np.memmap(base/'guide.f32',mode='r',dtype='f')
 N=4096;H=N//4;w=np.hanning(N+1)[:-1].astype('f')


 extra=np.zeros(n,'f')
 f=np.fft.rfftfreq(N,1/sr)
 response=groups()
 curve=np.interp(f,[0,125,165,250,380,640,820,1100,1500,1850,2350,2850,3800,5400,8000],[0,0,.15,.52,.79,.91,.92,1,.97,.86,.69,.46,.19,.10,0]).astype('f')
 # An analysis frame is read once per channel. One positive, smoothly varying gain for the mid only.
 def blur(p):return sm(sm(p,2,axis=1),1.3,axis=0)
 def sat(a):return np.clip(a,0,1)
 frames2=lambda a:np.lib.stride_tricks.sliding_window_view(a,N)[::H]
 fv=frames2(v)
 for i in range(0,len(fv),480):
  k=max(0,i-42);q=min(len(fv),i+522)
  z=src[k*H:(q-1)*H+N].mean(1)
  X=rfft(frames2(z)*w);V=rfft(fv[k:q]*w)
  energy=abs(X)**2;power=blur(energy)
  est=blur(abs(V)**2)
  backing=blur(abs(X-V)**2)
  portion=backing/(est+backing+1.e-6)
  ratio=sm(est[:,20:270].sum(1),8)/(sm(power[:,20:270].sum(1),8)+1)
  rest=sat((.30-ratio)/.24)
  # Avoid lifting high-frequency broadband drum/clapper transients and floor.
  loud=db(energy[:,15:315].sum(1)/(N*N*.1875))
  bright=db(energy[:,325:720].sum(1)/(N*N*.1875))
  guard=1-.85*sm(sat((bright+33)/11),2.4)
  tone=sat((power*3)/(power+sm(power,10,axis=1)*2+1e-4))
  time=(np.arange(k,q)*H+N/2)/sr
  gate=comp((time-47.1)/.6)*comp((1025.9-time)/.9)*sm(sat((loud+26)/10),3)
  # Some group voices also leak into the estimated instrumental part.
  # Keep the chorus level stable whenever that estimate is unreliable.
  for a,b,_,_ in response:
   if b+.45>=time[0] and a-.45<=time[-1]:
    gate*=1-.8*comp((time-a+.38)/.47)*comp((b+.38-time)/.47)
  strength=(1.16+.69*rest)*gate*guard
  adjust=curve*sm(portion**1.3*(.48+.52*tone)*strength[:,None],1.5,axis=0)
  sl=slice(i-k,i-k+min(480,len(fv)-i))
  delta=irfft(X[sl]*(gain(adjust[sl])-1))*w/1.5
  for j in range(4):
   a=delta[j::4].ravel();start=(i+j)*H; extra[start:start+len(a)]+=a
  if i%9600==0:print(i,flush=True)
 p=d/'strings.raw'
 changes={}
 for a,b in [(3,45),(47.8,64.8),(65.38,75),(110.6,123),(262,267),(428,433.7),(434.1,437),(860.2,864.6),(972,976.2),(983.42,989.02),(1013,1021)]:
  sl=slice(round(a*sr),round(b*sr));z=src[sl].mean(1)
  changes[str(a)]=round(float(db((z+extra[sl]).var()/z.var())),3)
 with p.open('wb') as f:
  for i in range(0,n,441000):
   sl=slice(i,i+441000);(src[sl]+extra[sl,None]).astype('f').tofile(f)
 assert p.stat().st_size==n*8
 stats=level(p,True)
 g=min(-10.9-stats['LUFS'],-1.9-stats['dBTP'])
 print(stats,g,changes,flush=True)
 sp.run(['ffmpeg','-v','error','-nostdin','-y','-f','f32le','-ar','44100','-ac','2','-i',str(p),'-af',f'volume={g:.4f}dB:precision=double','-c:a','flac','-sample_fmt','s32','-bits_per_raw_sample','24','-metadata','title=八仙庆寿 · 弦声版',str(newmaster)],check=True)
 info=level(newmaster);print(info,flush=True)
 (d/'弦声.json').write_text(json.dumps(dict(master=info,trim=g,additional_db=changes),ensure_ascii=False,indent=2),encoding='utf8')
 print('DONE')
if __name__=='__main__':
 print('READY',flush=True);reshape_mix()
