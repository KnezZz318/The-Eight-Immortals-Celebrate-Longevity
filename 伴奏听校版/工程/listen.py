from base import *
sys.path.insert(0,str(r/'响度修订版/工程'))
fs=sr; samples=n; root=r; clip=part
from design import meter
sections=[(760.4,772.92),(797.08,807.72),(306.12,312.20),(523.04,529.2),(444.88,452.2),(834.88,843.32),(936.12,944.72)]
def compare():
 out=np.memmap(d/'render.f32','<f4','r',shape=(samples,2))
 old=getp()
 wav=[]
 for a,duration in [(760.80,12),(797.40,8),(306.40,6),(523.44,6)]:
  for data in [old,out]:
   val=clip(data,a,a+duration).copy()
   w=np.sin(np.linspace(0,np.pi/2,2205))**2
   val[:len(w)]*=w[:,None];val[-len(w):]*=w[::-1,None]
   wav.append(val)
 q=np.concatenate(wav)
 sp.run(['ffmpeg','-v','error','-nostdin','-y',*fmt,'-i','-','-c:a','flac','-sample_fmt','s32','-bits_per_raw_sample','24',str(ab)],input=q.tobytes(),check=True)
 buf=sp.check_output(['ffmpeg','-v','error','-i',str(ab),*fmt,'-'])
 assert len(buf)==64*fs*8 and np.max(abs(q.ravel()-np.frombuffer(buf,'<f4')))<1.3e-7
 print('AB ready',flush=True)
def sample():
 picture=root/'Gemini_校勘与画面/画面/八仙庆寿 · 无字画面母版_C2幕布修复.mp4'
 subpath=root/'合成试看版/核验/captions0.ass'
 (d/'view.ass').write_bytes(subpath.read_bytes())
 args=[];filters=[];streams=''
 for i,(a,b) in enumerate(sections):
  n=round((b-a)*25);dur=n/25
  args.extend(['-threads','2','-ss',a,'-t',dur+.28,'-i',picture,'-ss',a,'-t',dur,'-i',audio])
  filters.append(f'[{i*2}:v]trim=end_frame={n},settb=1/25,setpts=N+{round(a*25)},ass=view.ass,setpts=N[v{i}]')
  filters.append(f'[{i*2+1}:a]atrim=end_sample={n*1764},asetpts=N/SR/TB,afade=t=in:d=.035,afade=t=out:st={dur-.065:.3f}:d=.065[a{i}]'.replace('d=.','d=0.'))
  streams+=f'[v{i}][a{i}]'
 filters.append(streams+f'concat=n={len(sections)}:v=1:a=1[v][a]')
 sp.run(['ffmpeg','-y','-v','error','-nostdin',*map(str,args),'-filter_complex_threads','3','-filter_complex',';'.join(filters),'-map','[v]','-map','[a]','-map_metadata','-1','-map_chapters','-1','-c:v','libx264','-crf','15','-threads','5','-preset','veryfast','-pix_fmt','yuv420p','-color_range','tv','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-r','25','-c:a','aac','-b:a','288k','-movflags','+faststart',str(demo)],cwd=d,check=True)
 m=meter(demo)
 print('demo',m,flush=True)
 assert m['dBTP']<0
 meta=json.loads(sp.check_output(['ffprobe','-v','error','-show_streams','-of','json',demo]))['streams']
 frames=sum(round(25*(b-a)) for a,b in sections)
 assert int(meta[0]['nb_frames'])==frames and abs(float(meta[1]['duration'])-frames/25)<.002
 data=np.frombuffer(sp.check_output(['ffmpeg','-v','error','-i',str(demo),'-vn',*fmt,'-']),'<f4').reshape(-1,2)
 y=np.memmap(d/'render.f32','<f4','r',shape=(samples,2));i=0
 correlations=[]
 for a,b in sections:
  n=round((b-a)*fs)
  ref=clip(y,a,b)[4410:-4410,0]
  correlations.append(float(np.corrcoef(ref,data[i+4410:i+n-4410,0])[0,1]))
  i+=n
 print(frames,frames/25,correlations,flush=True)
 assert min(correlations)>.995
 (d/'选段检查.json').write_text(json.dumps(dict(segments=sections,frames=frames,meter=m,correlations=correlations),indent=2),encoding='utf8')
if __name__=='__main__':compare();sample()
