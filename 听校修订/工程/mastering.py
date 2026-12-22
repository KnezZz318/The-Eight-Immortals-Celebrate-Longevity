"""Render the chosen correction onto the existing FLAC without altering any other PCM."""
from recover import *
from scipy.signal import resample_poly,butter,sosfiltfilt
from hashlib import sha256
dirp=d/'工程'
target=d/'八仙庆寿 · 过门听校版.flac'
previewpath=d/'12分45秒 · 修订后.flac'
oldpath=d/'12分45秒 · 修订前.flac'
def bound(y,z):
 # Calculate available headroom for only the added correction at 4x. Never attenuate the dry signal.
 block=441
 def interp(x):return resample_poly(x.astype('d'),4,1,axis=0,window=('kaiser',9.))
 m=interp(y)
 c=interp(z-y)
 th=amp(-3.14)
 ratio=((th-np.sign(c)*m)/np.maximum(abs(c),1e-9)).min(1).reshape(-1,block*4).min(1)
 need=np.clip(1-ratio,0,1)
 # Smooth the requested reduction with a wide shoulder on both sides of each pluck.
 envelope=np.zeros_like(need)
 for index in np.flatnonzero(need):
  t=np.arange(len(need))-index
  fade=(np.maximum(abs(t)-2,0)/np.where(t<0,14,20)).clip(0,1)
  envelope=np.maximum(envelope,need[index]*(.5+.5*np.cos(np.pi*fade)))
 env=gaussian_filter1d(envelope,1.3)
 env=np.maximum(env,need)
 q=PchipInterpolator(np.arange(len(env)),env)(np.clip((np.arange(len(y))+.5)/block-.5,0,len(env)-1))
 new=(y+(z-y)*(1-q[:,None])).astype('f')
 tp=float(db((abs(interp(new)).max())**2))
 print('true peak',tp,'max cut of added delta',env.max(),'max change in 10ms',np.max(abs(np.diff(env))))
 return new,dict(true_peak_4x=round(tp,3),max_delta_reduction=round(float(env.max()),4),max_delta_control_step_10ms=round(float(np.max(abs(np.diff(env)))),4))
def voicing(y):
 # Preserve the pick attack without pushing the nasal 1-2 kHz range.
 z=apply(y,1.015)
 m=z-y
 l=lambda m,f:sosfiltfilt(butter(3,f,fs=sr,output='sos'),m,axis=0)
 t=start+np.arange(len(m))[:,None]/sr
 shape=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/(b-a),0,1))
 body=shape(763.94,764.44)*(1-shape(766.58,767.1))
 tail=shape(766.7,767.2)*(1-shape(769.40,770.15))
 hi=l(m,8350)-l(m,3850)
 md=l(m,2170)-l(m,750)
 return (z+(.62*body+.18*tail)*hi-.09*body*md).astype('f')
def build():
 y=excerpt(master,start,stop)
 z,report=bound(y,voicing(y))
 assert z.shape==y.shape and np.isfinite(z).all()
 assert np.array_equal(z[:2*sr],y[:2*sr]) and np.array_equal(z[16*sr:],y[16*sr:])
 report.update(section_seconds=[758,772],sample_rate=sr,channels=2,comparison=[759,774],columns=['start_s','100-1000_rel','1000-2500_rel','2500-4500_rel','4500-8000_rel','8000-12000_rel','RMS_dBFS','peak_mid_dBFS'],before=measure_piece(y).tolist(),after=measure_piece(z).tolist())
 for key,t,file in [('original',y,oldpath),('corrected',z,previewpath)]:
  report[key]=audition(file,t[3*sr:-sr])
 print(report['original'],report['corrected'],report['before'][2],report['after'][2],flush=True)
 assert report['true_peak_4x']< -2.9
 return z,report
def whole(z,report):
 # Keep the original decoded signed 24-bit samples before and after the patch.
 aa=758*sr;bb=772*sr
 pcmfmt=['-f','s32le','-ac','2','-ar','44100']
 patch=(np.rint(z[2*sr:16*sr].astype('d')*2**23).astype('<i4')<<8).tobytes()
 raw=dirp/'整曲临时.pcm'
 def feed(p):
  return sp.Popen(['ffmpeg','-v','error','-nostdin','-i',str(p),'-map','0:a:0',*pcmfmt,'-'],stdout=sp.PIPE)
 src=feed(master)
 before=sha256(); after=sha256()
 def compare(io,length,hashobj,out=None):
  while length:
   data=io.read(min(length,sr*8*3));assert data
   hashobj.update(data)
   if out:out.write(data)
   length-=len(data)
 n=round(sr*1028.04)
 with raw.open('wb') as out:
  compare(src.stdout,aa*8,before,out)
  old=src.stdout.read((bb-aa)*8)
  assert len(old)==len(patch)
  assert np.array_equal(np.frombuffer(old,'<i4').astype('f')/np.float32(2147483648.),excerpt(master,758,772).flatten())
  out.write(patch)
  compare(src.stdout,(n-bb)*8,after,out)
  assert not src.stdout.read(1) and src.wait()==0
 ff('-v','error','-y',*pcmfmt,'-i',raw,'-map','0:a:0','-c:a','flac','-compression_level','6','-sample_fmt','s32','-bits_per_raw_sample','24','-metadata','title=八仙庆寿 · 过门听校版',target)
 verify=feed(target)
 h1=sha256();h2=sha256()
 compare(verify.stdout,aa*8,h1)
 assert verify.stdout.read(len(patch))==patch
 compare(verify.stdout,(n-bb)*8,h2)
 assert not verify.stdout.read(1) and verify.wait()==0
 assert h1.digest()==before.digest() and h2.digest()==after.digest()
 raw.unlink()
 m=measure(target)
 assert m[1]<=-2.5 and abs(m[0]+10.9)<.21
 report.update(whole_LUFS_dBTP=m,samples_per_channel=n,duration=n/sr,unchanged_prefix_sha256=h1.hexdigest(),unchanged_suffix_sha256=h2.hexdigest())
 print('verified',m,n,target,flush=True)
if __name__=='__main__':
 print('READY',flush=True)
 z,report=build()
 if '--full' in sys.argv:whole(z,report)
 (dirp/('整曲验收.json' if '--full' in sys.argv else '短样验收.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
