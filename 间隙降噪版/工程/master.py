from focus import *
from survey import zones,profile
sys.path.insert(0,str(prev/'工程'))
from level import peakcurve
from design import control,render,meter
from scipy.ndimage import gaussian_filter1d
def encode():
 y=getp()
 v=guide()
 tmp=d/'stage.f32'
 if '--level-only' in sys.argv:return finish(tmp)
 n=fs*16
 # Lock the STFT grid across all blocks. 16s = 918.75 hops, so use an integral number of hops instead.
 n=896*H; pad=112*H
 with tmp.open('wb') as fobj:
  for i in range(0,len(y),n):
   start=max(0,i-pad);end=min(i+n+pad,len(y))
   z=process(y[start:end],v[start:end],start/fs)
   out=z[i-start:i-start+n]
   assert np.isfinite(out).all()
   out.tofile(fobj)
   if i%(n*15)==0:print('processed',i//fs,flush=True)
 assert tmp.stat().st_size==samples*8
 return finish(tmp)
def finish(tmp):
 z=np.memmap(tmp,dtype='<f4',mode='r',shape=(samples,2))
 pfile=d/'peaks.npy'
 if pfile.is_file() and pfile.stat().st_mtime>tmp.stat().st_mtime:p=np.load(pfile)
 else:
  p=peakcurve(z)
  np.save(pfile,p)
 # Recover only the small perceived level difference. No full-band compressor or gate.
 g=control(p,.375,ceiling=-.88,style=1.8)
 g=np.minimum(g,gaussian_filter1d(g,4.))
 print('controls',np.round([g.min(),g.mean(),g.max(),abs(g[4:]-g[:-4]).max(),(g+p).max()],3),flush=True)
 final=d/'out.f32'
 with final.open('wb') as stream:
  for block in render(z,g):
   assert abs(block).max()<.94
   block.tofile(stream)
 assert final.stat().st_size==samples*8
 ff('-y',*fmt,'-i',final,'-c:a','flac','-sample_fmt','s32','-bits_per_raw_sample','24','-compression_level','5','-metadata','title=八仙庆寿 · 间隙降噪版',audio)
 print('FLAC',flush=True)
 m=meter(audio);print(m,flush=True)
 assert m['dBTP']<-.65 and -6.25<=m['LUFS']<=-5.6
 x=np.memmap(final,dtype='<f4',mode='r',shape=(samples,2))
 before=np.load(d/'survey.npy')
 after=profile(x)
 z=zones(before)
 z['silence_names']=np.zeros(len(before),bool)
 for a,b in [(8.65,9.09),(11,11.45),(13,13.65),(15.4,16.6),(18.1,19.2),(21.1,21.8),(24.0,25.2),(27.05,27.55),(29.85,30.35),(31.7,32.55),(34.1,34.75),(36.45,37.0),(38.83,39.30),(44.20,44.58)]:
  z['silence_names'][round(a*10):round(b*10)]=True
 # Ensure the reported intervals do not conflate a whole interlude with a few decaying notes.
 qc={}
 for label,b in z.items():
  row={}
  for name,lo,hi in [('100-200',1,4),('200-390',4,7),('100-390',1,7),('390-900',7,9),('900-8000',9,12),('total',13,14)]:
   pw=before[b,lo:hi].sum(1);res=after[b,lo:hi].sum(1)
   row[name]=round(float(db(res.sum()/pw.sum())),2)
   if name=='100-390':row['median_100ms']=round(float(np.median(db(res/pw))),2)
  print(label,row,flush=True)
  qc[label]=row
 info=dict(loudness=m,delta_dB=qc,ranges='Hz, direct energy comparisons with previous loud master',max_control_step=round(float(abs(g[4:]-g[:-4]).max()),4))
 (d/'全曲检查.json').write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf8')
 print('DONE',flush=True)
if __name__=='__main__':
 print('READY',flush=True);encode()
