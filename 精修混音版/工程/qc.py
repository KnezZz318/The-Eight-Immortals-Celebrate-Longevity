"""Read-back audit of the exported media."""
from master import *
import hashlib
from scipy.signal import correlate
from compare import get,old
def streams(path):
 return json.loads(sp.check_output(['ffprobe','-v','error','-show_entries','stream=codec_type,codec_name,channels,bit_rate,start_time,duration,sample_rate,bits_per_raw_sample,nb_frames,width,height,duration_ts','-of','json',str(path)]))['streams']
def vh(path):
 return sp.check_output(['ffmpeg','-nostdin','-v','error','-i',str(path),'-map','0:v:0','-c','copy','-f','hash','-hash','sha256','-']).decode().strip()
def tl(path,t,dur):
 cmd=['ffmpeg','-nostdin','-hide_banner','-nostats','-ss',str(t),'-i',str(path),'-vn','-t',str(dur),'-af','ebur128=peak=true','-f','null','-']
 log=sp.run(cmd,capture_output=True,check=True).stderr.decode(errors='replace')
 data=np.array([list(map(float,m)) for m in re.findall(r't:\s*([.0-9]+)\s+TARGET.*?M:\s*([0-9.-]+)\s+S:\s*([0-9.-]+)',log)])
 return {'M_9.2_9.8':data[[91,97],1].tolist(),'M_median_bridge_lead':[np.median(data[80:97,1]),np.median(data[115:148,1])],'summary':log.split('Summary:')[-1].split('[out')[0].strip()}
def check():
 print('READY check',flush=True)
 result={}
 for a in [master,preview,video]:
  v=streams(a)
  result[a.suffix]=dict(streams=v,**ebu(a))
  print(a.suffix,result[a.suffix],flush=True)
  assert all(abs(float(z['duration'])-(26 if a==preview else 1028.04))<.002 for z in v)
  assert result[a.suffix]['dbtp']<-2.
 assert len(result['.mp4']['streams'])==2 and result['.mp4']['streams'][0]['nb_frames']=='25701'
 assert result['.flac']['streams'][0]['duration_ts']==45336564
 h=vh(video)
 assert h==vh(picture)
 result['video_payload']=h
 sp.run(['ffmpeg','-nostdin','-xerror','-v','error','-i',str(video),'-f','null','-'],check=True)
 print('picture verified',h,flush=True)
 result['align']=[]
 for t in [2.3,44,428,885,1019]:
  a=get(master,t,4).mean(axis=1);b=get(video,t,4).mean(axis=1)
  c=correlate(a,b,mode='full',method='fft')
  lag=int(c.argmax()-len(b)+1)
  cor=float(np.corrcoef(a,b)[0,1])
  result['align'].append([t,lag,cor])
  assert abs(lag)<2 and cor>.993
 y=get(preview,0,26)[4410:-4410];z=get(master,418.954,26)[4410:-4410]
 result['excerpt_error']=float(abs(z-y).max())
 assert result['excerpt_error']<2e-7
 result['old_clip']=tl(old/'04 八仙庆寿 · 中席耳机试听 26秒.mp4',0,26)
 result['new_clip']=tl(master,418.954,26)
 print('meter',result['old_clip'],result['new_clip'],flush=True)
 a=get(old/'03 八仙庆寿 · 修复音频.flac',0,47).mean(axis=1)
 b=get(master,0,47).mean(axis=1)
 def change(t,u):
  k=slice(round(t*sr),round(u*sr))
  return round(float(10*np.log10(b[k].var()/a[k].var())),2)
 result['gaps_db']=[change(t,u) for t,u in [(8.97,9.11),(11.4,11.54),(16.17,16.46),(18.68,19.03),(21.64,21.81),(24.92,25.18),(32.32,32.52)]]
 result['impact_db']=change(2.30,2.38)
 result['room_repeat_corr']=float(np.corrcoef(b[25578:51156],b[77175:102753])[0,1])
 print('readback',result['align'],result['gaps_db'],result['impact_db'],result['room_repeat_corr'],flush=True)
 (d/'qc.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
 print('DONE',flush=True)
if __name__=='__main__':check()
