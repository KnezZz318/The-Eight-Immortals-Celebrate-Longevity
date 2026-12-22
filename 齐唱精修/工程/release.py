from grade import *
import re,shutil
import ink, titles, preview
from strings import newmaster,release
from titles import tim
hard=release/'八仙庆寿 · 行楷字幕.mp4'
soft=release/'八仙庆寿 · 双字幕无损音轨.mkv'
clip=release/'先看这一段 · 齐唱与卧牛.mp4'
name1=release/'八仙庆寿 · 行楷.ass'
name2=release/'八仙庆寿 · 汇文明朝.ass'
srt=release/'八仙庆寿 · 唱词.srt'
credits=[(13.62,15.87,'演唱','王辅仁'),(16.58,18.57,'演唱','何剑峰'),(19.20,21.26,'演唱','程学文'),(21.87,24.31,'演唱','章学楷'),
 (25.23,27.24,'演唱','庞贵生'),(27.78,29.96,'演唱','李仲山'),(30.37,32.10,'演唱','高吟'),(32.66,34.52,'演唱','高家兰'),
 (34.95,36.83,'演唱','李吉安'),(37.13,38.98,'演唱','胡玉民'),(40.30,42.56,'司鼓','谷麟铎'),(44.56,47.11,'三弦伴奏','刘宝光')]
def make():
 for source,out,filename in [(ink.base/'行楷.ass',name1,'ink.ass'),(ink.base/'汇文明朝.ass',name2,'type.ass')]:
  s=source.read_text(encoding='utf-8-sig')
  rows=[]
  for a,b,k,v in credits:
   # Brief cue follows the announcement. No face assignment or persistent lower third.
   tag=r'{\an4\pos(68,842)\fad(140,170)\fnHuiwen-mincho Revised\fs40\1c&H9DE7FF&\bord2.6\shad1}'+k+r'{\rSolo\fs61\bord3.1\1c&HE9FAFF&}　'+v
   rows.append(f'Dialogue: 2,{tim(a)},{tim(b)},Solo,,0,0,0,,{tag}')
  loc=s.index('Dialogue: 2,0:00:47.')
  s=s[:loc]+'\n'.join(rows)+'\n'+s[loc:]
  out.write_text(s,encoding='utf-8-sig');shutil.copyfile(out,d/filename)
 s=titles.srt.read_text(encoding='utf-8-sig').strip().split('\n\n')
 s=[p.split('\n',1)[1] for p in s]
 s[1:1]=[f'{tim(a,True)} --> {tim(b,True)}\n{k}　{v}' for a,b,k,v in credits]
 srt.write_text('\n\n'.join(str(i+1)+'\n'+item for i,item in enumerate(s))+'\n',encoding='utf-8-sig')
 if '--proof' in sys.argv:
  for t in (14.6,17.3,38,41.7,45.5):
   still(t,vf()+f',setpts=PTS+{t}/TB,ass=ink.ass,setpts=PTS-STARTPTS,scale=704:528:in_color_matrix=bt709:out_color_matrix=bt601',f'name{t}.png')
if __name__=='__main__':
 if '--preview' in sys.argv:
  preview.mp4=hard;preview.master=newmaster;preview.clip=clip
  preview.pairs=[(12.8,22.4),(60.,76.),(423.,445.8),(692.,705.6),(991.,1028.04)]
  preview.build()
 elif '--go' in sys.argv:
  ink.hard=hard;ink.soft=soft;ink.a1=name1;ink.a2=name2;ink.master=newmaster;ink.make=make;ink.encode()
 else:make()
