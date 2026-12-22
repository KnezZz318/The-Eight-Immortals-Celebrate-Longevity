import av, numpy as np, time as clock
from mux import *
from preview import sections
def digest(p,s):
 with av.open(str(p)) as c:
  st=c.streams[s]
  h=hashlib.sha256(); n=0
  for packet in c.demux(st):
   if packet.size:
    h.update(packet);n+=1
  return [n,h.hexdigest()]
def validate():
 check()
 p=probe(movie)
 assert abs(float(p['format']['duration'])-1028.04)<.00001
 assert [s['codec_name'] for s in p['streams']]==['h264','flac','ass','ass','ttf','otf']
 assert len(p['chapters'])==13
 assert [s['disposition']['default'] for s in p['streams'][2:4]]==[1,0]
 v=digest(video,0);a=digest(audio,0)
 assert v==digest(movie,0) and v[0]==25701
 assert a==digest(movie,1)
 print('bitstream match',v[0],a[0],flush=True)
 with av.open(str(movie)) as c:
  c.streams.video[0].thread_type='AUTO'
  c.streams.video[0].thread_count=5
  frames=samples=0;worst=0
  for packet in c.demux(c.streams.video[0],c.streams.audio[0]):
   for fr in packet.decode():
    if isinstance(fr,av.VideoFrame):
     assert fr.pts==40*frames and not fr.is_corrupt,(fr.pts,frames)
     frames+=1
    else:
     assert not fr.is_corrupt
     worst=max(worst,abs(fr.pts-samples*1000/44100));samples+=fr.samples
  assert frames==25701 and samples==45336564 and worst<.51,(frames,samples,worst)
 print('frame check',frames,samples,worst,flush=True)
 result=dict(movie=movie.name,video_packets_sha256=v[1],audio_packets_sha256=a[1],frame_count=frames,samples_per_channel=samples,audio_ts_rounding_ms=round(worst,4),chapters=len(p['chapters']),ass_events=[272,272],verified_unchanged_inputs=[video.name,audio.name,*[c.name for c in captions]])
 (d/'封装核验.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':validate()
