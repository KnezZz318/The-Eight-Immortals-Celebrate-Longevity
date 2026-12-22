from base import *
import av,hashlib
origmovie=mkv; movie=vid; fs=sr; samples=n; sec=tm
from collections import Counter
def run():
 print('READY',flush=True)
 ff('-n','-i',origmovie,'-i',audio,'-map','0:v:0','-map','1:a:0','-map','0:s','-map','0:t','-map_chapters','0','-map_metadata','0','-c','copy','-metadata','title=八仙庆寿 · 伴奏听校版','-metadata:s:a:0','language=zho','-metadata:s:a:0','title=三弦与过门听校 · 24 位 FLAC','-disposition:a:0','default','-disposition:s:0','default','-disposition:s:1','0',movie)
 print('muxed',flush=True)
 before=json.loads((prev/'工程/封装核验.json').read_text(encoding='utf8'))
 meta=json.loads(sp.check_output(['ffprobe','-v','error','-of','json','-show_chapters','-show_streams','-show_format',movie]))
 assert len(meta['chapters'])==13 and abs(float(meta['format']['duration'])-1028.04)<.0001
 assert [t['codec_name'] for t in meta['streams']]==['h264','flac','ass','ass','ttf','otf']
 assert [s['disposition']['default'] for s in meta['streams'][2:4]]==[1,0]
 assert int(meta['streams'][1]['bits_per_raw_sample'])==24
 hashes=[hashlib.sha256(),hashlib.sha256()]
 aud=hashlib.sha256()
 with av.open(str(audio)) as af:
  for q in af.demux(af.streams.audio[0]):
   if q.size:aud.update(q)
 n=0;offset=0;pts=[];lines=[[],[]]
 with av.open(str(movie)) as mf:
  for q in mf.demux():
   if not q.size:continue
   if q.stream.index in (0,1):hashes[q.stream.index].update(q)
   if q.stream.index==0:pts.append(q.pts)
   if q.stream.index==1:
    for a in q.decode():
     assert not a.is_corrupt
     offset=max(offset,abs(a.pts*float(a.time_base)-n/fs));n+=a.samples
   if q.stream.index in (2,3):
    ev=bytes(q).decode('utf8').split(',',1)[1]
    lines[q.stream.index-2].append((q.pts,q.pts+q.duration,ev))
 assert len(pts)==25701 and sorted(pts)==list(range(0,1028040,40))
 assert n==samples and offset<.00051
 assert hashes[0].hexdigest()==before['video_sha256'] and hashes[1].hexdigest()==aud.hexdigest()
 for k,path in enumerate([sub,sub.with_name('八仙庆寿 · 汇文明朝.ass')]):
  ref=[]
  for line in path.read_text(encoding='utf-8-sig').splitlines():
   if not line.startswith('Dialogue:'): continue
   layer,a,b,rest=line.split(':',1)[1].strip().split(',',3)
   ref.append((round(sec(a)*1000),round(sec(b)*1000),layer+','+rest))
  assert len(lines[k])==272 and Counter(ref)==Counter(lines[k]),(k,len(lines[k]),list((Counter(ref)-Counter(lines[k])).keys())[:1],lines[k][:1])
 info=dict(duration=n/fs,frames=len(pts),audio_samples=n,max_pts_offset_ms=round(offset*1e3,4),subtitle_events=list(map(len,lines)),video_sha256=hashes[0].hexdigest(),audio_sha256=hashes[1].hexdigest())
 (d/'封装核验.json').write_text(json.dumps(info,indent=2),encoding='utf8')
 print('DONE',n,len(pts),offset,flush=True)
if __name__=='__main__':run()
