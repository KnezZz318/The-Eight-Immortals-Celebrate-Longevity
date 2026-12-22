"""Five static listener positions. Bill Gardner & Keith Martin, MIT Media Lab, KEMAR compact HRTF, 1994.
https://sound.media.mit.edu/resources/KEMAR.html
Coordinates in metres: x right, y above floor, z back towards auditorium. Head faces -Z.
"""
from pathlib import Path
import os, json, io, subprocess as sp, zipfile, math, base64, re
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from scipy.io import wavfile
from scipy.signal import fftconvolve, butter, sosfiltfilt, stft, istft, correlate
from scipy.ndimage import gaussian_filter
here=Path(__file__).resolve().parent
root=here.parent
r=here/'room'
r.mkdir(exist_ok=True)
sr=44100; dur=26; n=sr*dur; start=round(418.954*sr)
ref=next((root.parent/'试听与对比_Round1_P15').glob('04_A4*'))
seats={'front':[0,1.23,3.65],'left':[-3.42,1.59,8.05],'center':[0,1.59,8.05],'right':[3.42,1.59,8.05],'back':[0,2.04,13.55]}
src={'first':[-2.24,2.38,-1.05],'second':[-1.34,2.38,-.80],'group':[0,2.38,-3.18],'band':[.42,1.86,-2.51]}
print('READY ROOM',flush=True)
def take(q):
 return np.frombuffer(sp.check_output(['ffmpeg','-v','error','-nostdin','-ss','418.954','-t','26','-i',str(q),'-vn','-f','f32le','-']),'<f4').reshape(-1,2).copy()[:n]
def stem(pat):
 fs,data=wavfile.read(next(ref.glob(pat)))
 assert fs==sr and len(data)==n
 return data.mean(1)/2147483648.
def db(a):return float(10*np.log10(1.e-20+np.mean(a*a)))
def gain(x):return 10**(x/20)
def filt(x,hz,t='lowpass'):
 return sosfiltfilt(butter(2,hz,btype=t,fs=sr,output='sos'),x,axis=0)
def gate(a,b,w=.18):
 t=np.arange(n)/sr
 return .5-.5*np.cos(np.pi*np.clip(np.minimum(t-a,b-t)/w,0,1))
def trans(x):return stft(x,fs=sr,nperseg=2048,noverlap=1536)[2]
clean=take(next(root.glob('03*.flac')))
orig=take(root.parent/'八仙庆寿 高质版/176699367-1-160.mp4')*gain(-14)
assert len(clean)==len(orig)==n
m=clean.mean(1)
v0=stem('26s*A4_98*.wav')
i0=stem('26s*A4_99*.wav')
lag=int(np.argmax(correlate(m,v0+i0,'full','fft'))-(n-1))
print('src offset',lag,'correlation',np.corrcoef(m,v0+i0)[0,1])
assert abs(lag)<4
# The original P15 Roformer estimates only provide a time-frequency mask.
# Apply the mask to this edition so mix = lead + ensemble with no replacement voices.
v_abs=abs(trans(v0)); i_abs=abs(trans(i0))
mask=gaussian_filter(v_abs**1.45/(v_abs**1.45+i_abs**1.45+1e-15),(.85,1.15))
v=istft(trans(m)*mask,fs=sr,nperseg=2048,noverlap=1536)[1][:n]
i=m-v
a=gate(-1,5.31,.25)
b=gate(9.04,14.85,.17)+gate(18.04,22.62,.18)
parts={'first':v*a,'second':v*b,'group':v*(1-a-b),'band':i}
print('reconstruction err',abs(sum(parts.values())-m).max())
z=zipfile.ZipFile(here/'compact.zip')
def hr(angle,elev=0):
 # KEMAR positive azimuths in this data set are to the right. Elevation rounded to nearest grid.
 deg=int(np.round(abs(angle)/5)*5)
 el=int(np.clip(np.round(elev/10)*10,-10,20))
 key='elev%d/H%de%03da.wav'%(el,el,deg)
 if key not in z.namelist():key='elev0/H0e%03da.wav'%deg
 sr0,d=wavfile.read(io.BytesIO(z.read(key)))
 assert sr0==sr
 h=d.astype(float)/32768
 if angle<0:h=h[:,::-1]
 return h
def ir(p,eye):
 # Mirror-source early reflections. Common path delay removed to preserve sync.
 p,eye=np.array(p,dtype=float),np.array(eye,dtype=float)
 d0=np.linalg.norm(np.array([0.,2.35,-.75])-eye)
 dist=np.linalg.norm(p-eye)
 fall=(d0/dist)**.58
 amp=np.clip(.058+.009*(eye[2]-3),.06,.15)
 refl=[(p,1.)]
 for j,wall,a in [(0,-7.4,1.0),(0,7.4,1.0),(1,7.1,.72),(2,-5.45,.53)]:
  mir=p.copy();mir[j]=2*wall-p[j]
  refl.append((mir,amp*a))
 bank=np.zeros((5400,2))
 for k,(x,vol) in enumerate(refl):
  dx,dy,dz=x-eye; D=np.linalg.norm(x-eye)
  az=np.degrees(np.arctan2(dx,-dz))
  el=np.degrees(np.arctan2(dy,(dx*dx+dz*dz)**.5))
  h=hr(az,el if k==0 else 0)
  h=h/np.sqrt((h*h).sum()/2)
  if k:
   h=filt(filt(h,5100),230,'highpass')
  elif abs(az)>2:
   # Close to the center, temper high-frequency HRTF coloration.
   h*=.92
  pos=int(round(384+sr*(D-d0)/343))
  assert 0<=pos and pos+len(h)<len(bank)
  bank[pos:pos+len(h)]+=vol*h*fall*(dist/D)
 return bank

def project(eye):
 out=np.zeros((n,2))
 for name,signal in parts.items():
  filt_ir=ir(src[name],eye)
  if name=='group':
   signal=signal*.88+.12*filt(signal,6500)
  y=fftconvolve(signal[:,None],filt_ir,axes=0)[411:411+n]
  out+=y
 # Broad equalization, common gain on both ears. Retain interaural timing/level.
 F=8192
 ff=np.fft.rfftfreq(F,1/sr)
 bins=np.geomspace(45,20000,44)
 delta=[]
 for k in range(0,n-F,4096):
  w=np.hanning(F)
  p=abs(np.fft.rfft(out[k:k+F]*w[:,None],axis=0))**2
  origp=abs(np.fft.rfft(m[k:k+F]*w))**2
  delta.append(np.c_[p.mean(1),origp])
 p=np.mean(delta,axis=0)
 eql=[]
 for fr in bins:
  ix=np.abs(ff-fr)<max(45,.185*fr)
  r0=p[ix,:].sum(0)
  eql.append(np.clip(10*np.log10(r0[1]/(r0[0]+1e-18)),-7,8))
 from scipy.signal import firwin2
 hi=float(eye[2]-3.65)/9.9
 eq=firwin2(385,np.r_[0,bins,sr/2],gain(np.r_[eql[0],eql,eql[-1]]*.83-np.interp(np.r_[0,bins,sr/2],[0,2200,12000,22050],[0,0,1.6*hi,1.9*hi])),fs=sr)
 return fftconvolve(out,eq[:,None],mode='same',axes=0)
def metric(x):
 mt=sp.run(['ffmpeg','-hide_banner','-nostats','-f','f32le','-ar','44100','-ac','2','-i','pipe:0','-af','ebur128=peak=true:framelog=verbose','-f','null','-'],input=x.astype('<f4').tobytes(),capture_output=True,check=True).stderr.decode(errors='replace').split('Summary:')[-1]
 return [float(re.search(k+r'\s*([+-]?[0-9.]+)',mt).group(1)) for k in ('I:','Peak:')]
records={}
def save(key,x):
 assert np.isfinite(x).all()
 x[:450]*=np.linspace(0,1,450)[:,None]
 x[-1500:]*=np.linspace(1,0,1500)[:,None]
 l,tp=metric(x);g=min(-18-l,-2.5-tp)
 x*=gain(g)
 assert np.max(abs(x))<.97
 wavfile.write(r/(key+'.wav'),sr,np.round(x*32767).astype('int16'))
 records[key]={'gain_dB':round(g,2),'LUFS':round(l+g,2),'dBTP':round(tp+g,2),'left_minus_right_dB':round(db(x[:,0])-db(x[:,1]),2),'correlation':round(float(np.corrcoef(x.T)[0,1]),4)}
 print(key,records[key],flush=True)
for key,pos in seats.items():
 save(key,project(pos))
save('dry',clean);save('old',orig)
env=abs(m.reshape(260,-1)).mean(1)
meta={'seats':seats,'sources':src,'metric':records,'env':np.round(env/(env.max()+1e-7),3).tolist()}
(r/'params.json').write_text(json.dumps(meta))
sp.run(['ffmpeg','-hide_banner','-v','error','-nostdin','-y','-ss','418.960','-t','26','-i',str(next(root.glob('01*.mp4'))),'-i',str(r/'center.wav'),'-map','0:v:0','-map','1:a:0','-c:v','libx264','-threads','5','-preset','fast','-crf','15','-pix_fmt','yuv420p','-g','25','-c:a','aac','-b:a','256k','-movflags','+faststart','-metadata','title=八仙庆寿｜模拟礼堂 · 中席',str(root/'04 八仙庆寿 · 中席耳机试听 26秒.mp4')],check=True)
print('ROOM DONE')
