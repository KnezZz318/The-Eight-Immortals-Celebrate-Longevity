from render import *
import json,shutil
import titles
base=d.parents[1]/'行楷字幕版';base.mkdir(exist_ok=True)
hard=base/'八仙庆寿 · 行楷字幕.mp4'
soft=base/'八仙庆寿 · 双字幕无损音轨.mkv'
a1=base/'行楷.ass';a2=base/'汇文明朝.ass'
def make():
 text=ass.read_text(encoding='utf-8-sig')
 for alt,path,fn in [(0,a1,'ink.ass'),(1,a2,'type.ass')]:
  face='Huiwen-mincho Revised' if alt else 'STXingkai'
  styles=[]
  for l in text.splitlines():
   if l.startswith('Style: '):
    p=l.split(',')
    k=p[0][7:]
    if k in ['Reply','Solo']:
     p[1]=face;p[2]='69' if not alt else '71';p[13]='3.5';p[16]='3.1' if not alt else '3.2';p[17]='1.6'
    elif k=='Tune':
     p[1]='Huiwen-mincho Revised';p[2]='44';p[13]='2'
    elif k=='Mark':
     p[1]='Huiwen-mincho Revised';p[2]='50';p[16]='2.8'
    elif k=='Sub':p[1]='Huiwen-mincho Revised';p[2]='48'
    l=','.join(p)
   styles.append(l)
  path.write_text('\n'.join(styles)+'\n',encoding='utf-8-sig')
  shutil.copyfile(path,d/fn)
 shutil.copyfile(titles.srt,base/'八仙庆寿.srt')
def preview():
 make()
 for t in (125.1,435,439,1002):
  for fn in ['ink','type']:
   v=vf()+f',setpts=PTS+{t}/TB,ass={fn}.ass,setpts=PTS-STARTPTS,scale=800:600:in_color_matrix=bt709:out_color_matrix=bt601'
   still(t,v,fn+str(t)+'.png')
def encode():
 make()
 docs=['-threads','5','-i',picture,'-i',master,'-i',a1,'-i',a2,'-f','ffmetadata','-i','chapters.txt']
 graph='';previous='0:v'
 for i,m in enumerate(json.loads((d/'补帧/manifest.json').read_text(encoding='utf8'))):
  a=m['start'];b=m['end'];path=d/'补帧'/m['file']
  assert path.stat().st_size==(b+1-a)*460800
  docs+=['-f','rawvideo','-s','640x480','-pix_fmt','yuv420p','-framerate','25','-i',path]
  graph+=f'[{i+5}:v]setpts=PTS+{a}[fix{i}];[{previous}][fix{i}]overlay=0:0:eof_action=repeat:enable=between(n\\,{a}\\,{b})[rec{i}];'
  previous='rec'+str(i)
 graph+='['+previous+']'+vf()+',split=2[plain][copy];[copy]ass=ink.ass[burn]'
 cmd=[*docs,'-filter_complex_threads','5','-filter_complex',graph,
      '-map','[burn]','-map','1:a:0','-map_metadata','4','-map_chapters','4',*vopts,
      '-c:a','aac','-b:a','320k','-metadata:s:a:0','language=zho','-movflags','+faststart',hard,
      '-map','[plain]','-map','1:a:0','-map','2:s:0','-map','3:s:0','-map_metadata','4','-map_chapters','4',*vopts,
      '-c:a','copy','-c:s','copy','-metadata:s:a:0','language=zho','-metadata:s:a:0','title=齐唱修订 · 24 位 FLAC',
      '-metadata:s:s:0','language=zho','-metadata:s:s:0','title=华文行楷 · 曲牌与唱词',
      '-metadata:s:s:1','language=zho','-metadata:s:s:1','title=汇文明朝体 · 曲牌与唱词',
      '-disposition:s:0','default','-disposition:s:1','0',soft]
 run(cmd)
if __name__=='__main__':
 if '--go' in sys.argv:encode()
 else:preview()
