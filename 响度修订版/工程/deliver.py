from lift import *
import hashlib, av
def preview():
 parts=[(50.4,56.4),(616.4,629.8),(748.6,772.6),(991.92,1022.52)]
 args=[];fs=[];streams=''
 for i,(a,b) in enumerate(parts,1):
  n=round((b-a)*44100)
  args.extend(['-ss',a,'-t',round(b-a,3),'-i',dst])
  fs.append(f'[{i}:a]atrim=end_sample={n},asetpts=N/SR/TB,afade=t=in:d=0.035,afade=t=out:st={n/44100-.05:.3f}:d=0.05[a{i}]')
  streams+=f'[a{i}]'
 fs.append(streams+'concat=n=4:v=0:a=1[aa]')
 for pass_no in range(2):
  ext=fs.copy()
  if pass_no:ext.append('[aa]volume=-0.40dB[guard]')
  ff('-y','-i',oldclip,*args,'-filter_complex',';'.join(ext),'-map','0:v:0','-map','[guard]' if pass_no else '[aa]','-c:v','copy','-c:a','aac','-b:a','288k','-movflags','+faststart','-metadata','title=八仙庆寿 · 增响版选段',clip)
  m=meter(clip)
  if m['dBTP']<=-.2:break
 print('clip',m,flush=True)
 assert m['dBTP']<0
 return m
def digest(p,index):
 with av.open(str(p)) as c:
  target=c.streams[index]
  n=0;h=hashlib.sha256()
  for pkt in c.demux(target):
   if pkt.size:
    h.update(pkt)
    n+=1
  return n,h.hexdigest()
def main():
 print('READY',flush=True)
 summary=preview()
 ff('-n','-i',vid,'-i',dst,'-map','0:v:0','-map','1:a:0','-map','0:s','-map','0:t','-map_chapters','0','-c','copy','-map_metadata','0','-metadata','title=八仙庆寿 · 增响版','-metadata:s:a:0','language=zho','-metadata:s:a:0','title=增响与低频修订 · 24 位 FLAC','-disposition:a:0','default','-disposition:s:0','default','-disposition:s:1','0',movie)
 print('muxed',flush=True)
 q=json.loads((r/'合成试看版/核验/封装核验.json').read_text(encoding='utf8'))
 v=digest(movie,0);a=digest(movie,1)
 assert v== (25701,q['video_packets_sha256']) and a==digest(dst,0)
 assert digest(clip,0)==digest(oldclip,0)
 with av.open(str(movie)) as c:
  assert len(c.streams.subtitles)==2 and len(c.streams)==6 and abs(c.duration/1.e6-1028.04)<.0005
  data=c.streams.audio[0]
  assert data.rate==44100
  n=0;err=0
  for frame in c.decode(data):
   err=max(err,abs(float(frame.pts*frame.time_base)*sr-n));n+=frame.samples
  assert err<23 and n==length
 s=json.loads(sp.check_output(['ffprobe','-v','error','-show_chapters','-show_streams','-of','json',movie]))
 assert len(s['chapters'])==13
 assert [st['disposition']['default'] for st in s['streams'][2:4]]==[1,0]
 for i in [2,3]:
  def subs(f):
   txt=sp.check_output(['ffmpeg','-v','error','-i',f,'-map','0:'+str(i),'-c','copy','-f','ass','-'])
   assert txt.count(b'Dialogue:')==272
   return txt
  assert subs(vid)==subs(movie)
 ff('-i',clip,'-f','null','-')
 report=dict(clip=summary,samples=n,max_offset_ms=round(err*1000/sr,4),video=v,flac=a,chapters=13,subtitle_tracks=2)
 (d/'交付核验.json').write_text(json.dumps(report,indent=2),encoding='utf8')
 print('done',n,err,flush=True)
if __name__=='__main__':main()
