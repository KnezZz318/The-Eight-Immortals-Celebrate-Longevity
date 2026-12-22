from preview import *
from PIL import Image, ImageDraw
import av,numpy as np
def img(p,t):
 with av.open(str(p)) as c:
  st=c.streams.video[0];c.seek(round(t/st.time_base),stream=st,backward=True)
  for fr in c.decode(st):
   if fr.time>=t-.001:return fr.to_image()
def main():
 show=Image.new('RGB',(3*400,3*300))
 ts=[52,619,626,750,765,769,1002,1005.6,1015]
 for i,t in enumerate(ts):
  shift=0
  for a,b in sections:
   if a<=t<b:break
   shift+=b-a
  st=shift+t-a; im=img(sample,st)
  show.paste(im.resize((400,300),Image.Resampling.LANCZOS),(400*(i%3),300*(i//3)))
 show.save(d/'实播抽检.jpg',quality=92)
 print('contact sheet ready')
 def data(p,sel=()):
  return np.frombuffer(ff(*sel,'-i',p,'-vn','-map','0:a:0','-ac',1,'-f','f32le','-'),np.float32)
 demo=data(sample);pos=0
 for a,b in sections:
  n=round((b-a)*44100);ref=data(audio,['-ss',a,'-t',round(b-a,2)])
  x=demo[pos+4410:pos+n-4410];y=ref[4410:n-4410]
  pos+=n
  r=float(np.corrcoef(x,y)[0,1]);print(a,b,'corr',round(r,6));assert r>.996
 ff('-i',sample,'-map','0:v','-map','0:a','-f','null','-')
 print('DONE',flush=True)
if __name__=='__main__':main()
