"""Small linked reductions on isolated metallic highs. No gate or clipping limiter."""
from strings import *
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import maximum_filter1d
from scipy.fft import rfft
release2=d/'新成片'
release2.mkdir(exist_ok=True)
final=release2/newmaster.name
def shape(y,start):
 block=441
 def lp(y,hz):
  return signal.sosfiltfilt(signal.butter(3,hz,output='sos',btype='lowpass',fs=sr),y).astype('f')
 def energy(y):
  return np.pad(y*y,(0,-len(y)%block),mode='reflect').reshape(-1,block).mean(1)
 def loud(y):return db(sm(energy(y),.94))-5.5
 m=y.mean(1)
 l=lp(m,1320);h=lp(m,3250);b=lp(m,6000)
 bands=[h-l,b-h,m-b]
 A,B,C=map(loud,bands);L=loud(m)
 t=(np.arange(len(A))+.5)/100+start
 # Use local spectral balance and level together. Flat sustained vowels are protected.
 hi=A+10*np.log10(1+10**((B-A)*.1)+10**((C-A)*.1))
 high=np.clip((hi-L+12.)/8.,0,1)
 s=np.maximum.reduce([np.maximum(A+19,0)/6.,np.maximum(B+26,0)/7.,np.maximum(C+30,0)/7.])
 edge=.64*high+.36*np.clip(s,0,1)
 strength=np.clip((hi+22.6)/9,0,1)*edge
 # A short plateau, early approach and a longer return. No single-frame edits.
 def ease(z):
  look=maximum_filter1d(z,11,origin=0,mode='nearest')
  return .58*sm(look,3.6)+.42*sm(maximum_filter1d(z,23,origin=4,mode='nearest'),7.5)
 protection=comp((t-46.5)/1.3)*comp((1026.2-t)/1.0)
 protection*=1-.97*comp((t-64.45)/.72)*comp((76.9-t)/.67)
 base=ease(strength)*protection
 lower=np.minimum(1.22,base*1.26)
 controls=np.array([lower,base*2.85,base*2.45,base*1.95])
 controls+=np.array([.0,.0,.47,.63])[:,None]*ease(np.clip((np.maximum(B+24,C+29))/6,0,1))[None,:]*protection
 # Linked gain, applied identically to both channels. Preserve the original stereo difference.
 diff=np.zeros_like(m)
 for band,z in zip([l,*bands],controls):
  z=np.minimum(z,2.95)
  a=PchipInterpolator(np.arange(len(z)),z)(np.clip((np.arange(len(m))+.5)/441-.5,0,len(z)-1)).astype('f')
  diff+=band*(gain(-a)-1)
 out=y+diff[:,None]
 return out,controls
def peak(y):
 a=y[:,0]
 m=a[:len(a)//882*882].reshape(-1,882)
 p=np.abs(rfft(m*np.hanning(882)))**2/(.1875*882*882)
 return np.round(db(np.max(p[:,35:180].sum(1)))-5.5,2)
def main(full):
 print('READY',flush=True)
 src=np.memmap(d/'strings.raw',mode='r',dtype='f').reshape(-1,2)
 if not full:
  from scipy.io import wavfile
  for t,u in [(424,445),(695,705),(1013,1022),(65,77),(223,227),(335,341),(904,909),(47,58)]:
   y=src[slice((t-1)*sr,(u+1)*sr)];z,ctrl=shape(y,t-1)
   print(t,peak(y),peak(z),np.max(ctrl,axis=1).round(2),db(z.var()/y.var()).round(3),flush=True)
   wavfile.write(d/f'soften{t}.wav',sr,(z[sr:-sr]*gain(-5.5)).astype('f'))
  return
 raw=d/'soft.raw';stride=24*sr;pad=sr
 gains=[]
 with raw.open('wb') as f:
  for i in range(0,len(src),stride):
   l=max(0,i-pad);h=min(i+stride+pad,len(src))
   out,env=shape(src[l:h],l/sr)
   z=out[i-l:i-l+stride]
   assert np.isfinite(z).all()
   z.tofile(f);gains.append(env[:,(i-l)//441:(i-l)//441+2400])
 assert raw.stat().st_size==len(src)*8
 gains=np.concatenate(gains,axis=1)
 print('max',gains.max(1),'max step',abs(np.diff(gains,axis=1)).max(1),flush=True)
 w=level(raw,True);g=min(-10.9-w['LUFS'],-2.-w['dBTP'])
 sp.run(['ffmpeg','-v','error','-nostdin','-y','-f','f32le','-ar','44100','-ac','2','-i',str(raw),'-af',f'volume={g:.4f}dB:precision=double','-c:a','flac','-sample_fmt','s32','-bits_per_raw_sample','24','-metadata','title=八仙庆寿 · 弦声版',str(final)],check=True)
 m=level(final);print('output',w,g,m,flush=True)
 check=np.memmap(raw,dtype='f',mode='r').reshape(-1,2)
 test=[]
 for t,u in [(424,445),(695,705),(1013,1022),(65.38,76),(223,227),(335,341),(904,909),(47.8,64.8),(110.6,123),(860.2,864.6),(972,976.2)]:
  sl=slice(round(t*sr),round(u*sr));x=src[sl];y=check[sl]
  test.append([t,u,float(peak(x)),round(float(peak(y)+5.5+g),2),round(float(db(y.var()/x.var())+g+5.5),3)])
 print(test)
 (d/'柔化.json').write_text(json.dumps(dict(level=m,gain=g,change_per_10ms=abs(np.diff(gains,axis=1)).max(1).tolist(),max_filter_reduction=gains.max(1).tolist(),measurements=test),indent=2),encoding='utf8')
 print('DONE')
if __name__=='__main__':main('--full' in sys.argv)
