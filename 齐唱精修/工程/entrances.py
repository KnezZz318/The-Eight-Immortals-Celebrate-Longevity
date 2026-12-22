"""Entry titles are shown ONLY as the performer comes forward; chapter labels stay put."""
from release import *
import release as old
from smoothmaster import final,release2
import math,csv
cast=[(51.40,'王辅仁','岔曲头'),(225.64,'章学楷','罗江怨'),(302.44,'李吉安','罗江怨'),
 (376.24,'何剑峰','叠断桥'),(428.32,'程学文','叠断桥'),(475.88,'庞贵生','金钱莲花落'),
 (508.66,'高吟','金钱莲花落'),(536.75,'高家兰','柳青娘'),(590.48,'王辅仁','数唱'),
 (657.58,'胡玉民','倒推船'),(733.16,'王辅仁','数唱'),(815.56,'李吉安','靛花开'),(907.66,'李仲山','太平年'),(975.02,'王辅仁','岔曲尾')]
def target(p):return release2/p.name
def build():
 for original,pic in [(old.name1,'ink.ass'),(old.name2,'type.ass')]:
  body=original.read_text(encoding='utf-8-sig')
  events=[]
  face='STXingkai' if original==old.name1 else 'Huiwen-mincho Revised'
  for t,v,q in cast:
   x=40+42*len(q)+42+16
   tag=(r'{\an4\pos(%d,66)\fad(170,190)\fnHuiwen-mincho Revised\fs35\1c&HB9E5FF&\bord2.4\shad1}领唱'%x)+r'{\fn'+face+r'\fs50\1c&HEAFAFF&\bord2.6} '+v
   events.append('Dialogue: 3,'+tim(t)+','+tim(t+2.84)+',Solo,'+v+',0,0,0,,'+tag)
  body=body.strip()+'\n'+'\n'.join(events)+'\n'
  target(original).write_text(body,encoding='utf-8-sig')
  shutil.copyfile(target(original),d/pic)
 # SubRip has no dependable positioning. Place an extra line on the relevant cue.
 lines=old.srt.read_text(encoding='utf-8-sig').strip().split('\n\n')
 def parse(t):
  a,b,c=t.replace(',','.').split(':')
  return int(a)*3600+int(b)*60+float(c)
 cues=[]
 for l in lines:
  _,span,w=l.split('\n',2)
  a,b=map(parse,span.split(' --> '));cues.append([a,b,w])
 for t,v,q in cast:
  u=t+2.84;name='领唱　'+v
  # Sweep both boundaries; merge sub-0.38 s fragments into the adjacent name cue.
  for a,b,w in cues:
   if abs(t-a)<.38:t=a
   if abs(t-b)<.38:t=b
   if abs(u-a)<.38:u=a
   if abs(u-b)<.38:u=b
  marks=sorted(set([t,u]+[n for a,b,_ in cues for n in [a,b]]))
  new=[]
  for a,b in zip(marks,marks[1:]):
   c=(a+b)/2
   label=next((w for l,h,w in cues if l<=c<h),'')
   if t<=c<u:label=(name+'\n'+label).strip()
   if label:new.append([a,b,label])
  cues=new
 target(old.srt).write_text('\n\n'.join(f'{i+1}\n{tim(a,True)} --> {tim(b,True)}\n{w}' for i,(a,b,w) in enumerate(cues))+'\n',encoding='utf-8-sig')
 with (release2/'进场时刻.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['提示起点','提示终点','领唱','曲牌']);w.writerows([[tim(t),tim(t+2.84),v,q] for t,v,q in cast])
def encode():
 ink.a1=target(old.name1);ink.a2=target(old.name2);ink.hard=target(old.hard);ink.soft=target(old.soft)
 ink.master=final;ink.make=build;ink.encode()
if __name__=='__main__':
 if '--go' in sys.argv:encode()
 elif '--clip' in sys.argv:
  preview.mp4=target(old.hard);preview.master=final;preview.clip=target(old.clip)
  preview.pairs=[(12.8,19.2),(49.6,55.2),(63.8,76.),(423.,445.8),(692.,705.6),(973.4,980.8),(991.,1028.04)]
  preview.build()
 else:
  build()
  for t in [52,303,429,477,510,538,659,908,976]:
   still(t,vf()+f',setpts=PTS+{t}/TB,ass=ink.ass,setpts=PTS-STARTPTS,scale=576:432:in_color_matrix=bt709:out_color_matrix=bt601',f'entry{t}.png')
  print('DONE')
