from grade import *
import av,numpy as np
from PIL import Image,ImageDraw
spans=[(335,351),(3116,3121),(19642,19647),(21864,21869),(23265,23286)]
def sample():
 result={}
 with av.open(str(picture)) as video:
  st=video.streams.video[0];st.thread_type='AUTO'
  for lo,hi in spans:
   video.seek(int((lo-.5)/25/st.time_base),stream=st)
   for f in video.decode(st):
    i=round(f.time*25)
    if i>hi:break
    if i<lo:continue
    result[i]=f.to_ndarray(format='yuv420p')
 return result
if __name__=='__main__':
 print('READY',flush=True)
 frames=sample()
 out=Image.new('RGB',(224*7,185*((len(frames)+6)//7)))
 pen=ImageDraw.Draw(out)
 for j,(i,y) in enumerate(frames.items()):
  rgb=av.VideoFrame.from_ndarray(y,format='yuv420p').to_image()
  pos=(j%7*224,j//7*185)
  out.paste(rgb.resize((224,168)),pos)
  pen.text((pos[0]+2,pos[1]+168),str(i),fill='white')
  pix=y[15:468,20:620].astype('f')
  noise=(abs(np.diff(pix,axis=0))>31).mean(axis=1)
  hits=np.where(noise>.18)[0]+15
  if len(hits):print(i,len(hits),min(hits),max(hits),round(noise.mean(),3))
 out.save(d/'dropouts.jpg',quality=92)
 np.savez(d/'rows.npz',**{str(i):x for i,x in frames.items()})
 print('DONE',flush=True)
