from render import *
from chorus import level,groups
import json,numpy as np,re,hashlib
from scipy import signal
def probe(p):
 return json.loads(sp.check_output(['ffprobe','-v','error','-show_chapters','-show_entries','stream=codec_type,codec_name,nb_frames,width,height,r_frame_rate,start_time,duration,sample_rate,bits_per_raw_sample:format=duration','-of','json',str(p)]))
def hashpcm(p):
 return sp.check_output(['ffmpeg','-v','error','-xerror','-nostdin','-i',str(p),'-map','0:a:0','-c:a','pcm_s24le','-f','hash','-hash','sha256','-']).decode().strip()
def decode(p):
 cmd=['ffmpeg','-v','error','-nostdin','-xerror','-threads','6','-i',str(p),'-map','0:v:0','-map','0:a:0','-progress','pipe:1','-f','null','-']
 out=sp.check_output(cmd).decode()
 count=int(re.findall(r'frame=(\d+)',out)[-1])
 assert count==25701,count
 return count
def grab(p,t):
 data=sp.check_output(['ffmpeg','-nostdin','-v','error','-ss',str(t),'-i',str(p),'-map','0:a:0','-t','3','-ac','1','-f','f32le','-'])
 return np.frombuffer(data,dtype='<f4')
def main():
 global mp4,mkv,master
 entered='--entry' in sys.argv
 finalized='--final' in sys.argv or entered
 if finalized:
  from release import hard,soft,newmaster
  mp4,mkv,master=hard,soft,newmaster
  if entered:
   from entrances import target,cast
   mp4,mkv,master=target(hard),target(soft),target(newmaster)
 print('READY qc',flush=True)
 info={}
 for path in [mp4,mkv]:
  r=probe(path)
  streams=r['streams']
  assert len(r['chapters'])==13 and abs(float(r['format']['duration'])-1028.04)<.002
  assert streams[0]['width']==1280 and streams[0]['height']==960 and streams[0]['r_frame_rate']=='25/1'
  if path==mkv:assert streams[1]['codec_name']=='flac' and streams[2]['codec_name']=='ass'
  info[path.suffix]=dict(streams=streams,dur=r['format']['duration'],chapters=len(r['chapters']))
  print(path.suffix,info[path.suffix],flush=True)
 ass=sp.check_output(['ffmpeg','-nostdin','-v','error','-i',str(mkv),'-map','0:s:0','-c','copy','-f','ass','-']).decode('utf8')
 items=[i for i in ass.splitlines() if i.startswith('Dialogue:')]
 print('ASS',len(items),flush=True)
 assert len(items)==(272 if entered else (258 if finalized else 246)) and all(k in ass for k in ['张葛、许叟','〔过门〕','〔卧牛〕','〔过板〕','一幅寿字儿'])
 if entered:
  assert len([x for x in items if '领唱' in x])==len(cast)
  assert all(any(('领唱' in x and name in x) for x in items) for _,name,_ in cast)
 if finalized:
  assert '王辅仁' in ass and '刘宝光' in ass and 'STXingkai' in ass
  second=sp.check_output(['ffmpeg','-nostdin','-v','error','-i',str(mkv),'-map','0:s:1','-c','copy','-f','ass','-']).decode('utf8')
  assert 'Style: Solo,Huiwen-mincho Revised' in second and '胡玉民' in second
  assert [i.replace('Huiwen-mincho Revised','STXingkai') for i in second.splitlines() if i.startswith('Dialogue:')]==[i.replace('Huiwen-mincho Revised','STXingkai') for i in items]
 assert len([x for x in items if '〔过门〕' in x])==39
 info['subtitle_events']=len(items)
 info['mp4_audio']=level(mp4)
 info['pcm_sha256']=hashpcm(master)
 assert info['pcm_sha256']==hashpcm(mkv)
 print('verified PCM',info['pcm_sha256'],info['mp4_audio'],flush=True)
 info['lags']=[]
 for t in [3,65,133,240,434,670,696,768,897,1004,1019]:
  a=grab(master,t);b=grab(mp4,t)
  lag=int(signal.correlate(b,a,method='fft').argmax()-len(a)+1)
  c=float(np.corrcoef(a,b)[0,1]);assert lag==0 and c>.99
  info['lags'].append([t,lag,round(c,6)])
 print(info['lags'],flush=True)
 for x in (mp4,mkv):
  info[x.suffix]['count']=decode(x)
  print(x.suffix,'decoded',flush=True)
 (d/('进场版验收.json' if entered else ('成片验收.json' if finalized else '验收.json'))).write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8')
 print('DONE',flush=True)
if __name__=='__main__':main()
