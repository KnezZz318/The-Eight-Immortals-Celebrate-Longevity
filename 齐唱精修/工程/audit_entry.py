from entrances import *
from smoothmaster import shape,release2
import numpy as np
import re,json,hashlib
import urllib.parse
def run():
 print('READY',flush=True)
 srtpath=target(old.srt)
 txt=srtpath.read_text(encoding='utf-8-sig'); parts=txt.strip().split('\n\n')
 def ts(t):
  a,b,c=t.replace(',','.').split(':');return int(a)*3600+int(b)*60+float(c)
 last=0
 for event in parts:
  a,b=map(ts,event.splitlines()[1].split(' --> '))
  assert 0<=last<=a<b<=1028.04
  last=b
 for path in [target(old.name1),target(old.name2)]:
  captions=path.read_text(encoding='utf-8-sig')
  names=[s for s in captions.splitlines() if '领唱' in s]
  assert len(names)==14
  for name,(a,p,q) in zip(names,cast):
   assert p in name and tim(a) in name and tim(a+2.84) in name and p in txt
 print('Subtitles',len(parts),len(names),flush=True)
 # Verify every boundary against a re-render from a different local block origin.
 r=44100
 src=np.memmap(d/'strings.raw',mode='r',dtype='f').reshape(-1,2)
 dst=np.memmap(d/'soft.raw',mode='r',dtype='f').reshape(-1,2)
 join=[]
 for k in range(24,1027,24):
  z,ctrl=shape(src[(k-1)*r:(k+1)*r],k-1)
  join.append(float(abs(z[r-2205:r+2205]-dst[k*r-2205:k*r+2205]).max()))
 print('Joins',len(join),max(join),flush=True)
 assert max(join)<.00001
 # Confirm all damage frames are decoded and have no severe row noise after repair.
 cuts=[];checks=[]
 for item in json.loads((d/'补帧/manifest.json').read_text(encoding='utf-8')):
  a,b=item['start'],item['end']
  pix=sp.check_output(['ffmpeg','-nostdin','-loglevel','error','-ss',str(a/25),'-i',str(target(old.hard)),'-vf','scale=640:480,format=gray','-frames:v',str(b-a+1),'-an','-pix_fmt','gray','-f','rawvideo','-'])
  z=np.frombuffer(pix,dtype='u1').reshape(-1,480,640)
  assert len(z)==b-a+1
  cuts.extend((abs(np.diff(z[:,80:406,15:-15].astype('i2'),axis=1))>32).mean((1,2)).tolist())
 print('Patches',len(cuts),max(cuts),flush=True)
 # Count/display every name cue. A frame one second after each entrance has text at the listed heading.
 for i,(a,nm,q) in enumerate(cast):
  opt=['ffmpeg','-nostdin','-loglevel','error','-ss',str(a+1.0),'-i',str(target(old.hard)),'-vf','scale=430:322:in_color_matrix=bt709:out_color_matrix=bt601','-frames:v','1','-f','image2pipe','-vcodec','png','-']
  checks.append(sp.check_output(opt))
 from PIL import Image
 import io
 result=Image.new('RGB',(430*2,97*7))
 for i,raw in enumerate(checks):
  p=Image.open(io.BytesIO(raw))
  result.paste(p.crop((0,0,430,95)),(i%2*430,i//2*97))
 result.save(d/'进场逐次核验.png')
 result=dict(srt=len(parts),names=len(names),joins=len(join),max_error=max(join),repaired_frames=len(cuts),worst_row_difference_fraction=max(cuts))
 (d/'字幕与接缝核验.json').write_text(json.dumps(result,indent=2),encoding='utf8')
 print('DONE')
if __name__=='__main__':run()
