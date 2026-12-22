"""Traditional SD correction before resizing. Luma retained separately from chroma."""
from pathlib import Path
import subprocess as sp,sys
d=Path(__file__).resolve().parent;root=d.parent
prev=d.parents[1]/'精修混音版'
picture=d.parents[1]/'试制一版/工程/picture.mp4'
sr=44100;frames=25701
def vf(dx=1,dy=-4,scale=True,enhance=True):
 # Match the measured luma/chroma offset on the 4:2:0 planes, then remove outer tape margins.
 a=['crop=640:470:0:0',f'chromashift=cbh={dx}:crh={dx}:cbv={dy}:crv={dy}:edge=smear','crop=608:456:16:14']
 if enhance:
  a+=['hqdn3d=1.1:1.65:1.80:2.5',
    "lutyuv=y='if(lt(val,16),16+val*0.17,if(lt(val,190),18.72+(val-16)*0.982,189.588+(val-190)*0.982-0.00455*pow(val-190,2)))':u='128+(val-128)*0.86+0.75':v='128+(val-128)*0.845+0.35'",
    'unsharp=7:7:0.26:5:5:0']
 if scale:
  a+=['zscale=w=1280:h=960:f=spline36:min=bt470bg:m=bt709:pin=bt470bg:p=bt709:tin=smpte170m:t=bt709:rin=limited:r=limited:d=ordered','setsar=1','format=yuv420p']
 return ','.join(a)
def still(t,v,out):
 sp.run(['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-y','-ss',str(t),'-i',str(picture),'-an','-frames:v','1','-vf',v,'-update','1',str(d/out)],check=True,cwd=d)
def check():
 import numpy as np
 from edge import offsets
 # Track a single test source byte, measuring chromashift filter direction independently.
 q=np.zeros((720,640),dtype='uint8');c=q[480:].reshape(2,240,320);c[:,70,145]=188
 y=sp.check_output(['ffmpeg','-v','error','-f','rawvideo','-pix_fmt','yuv420p','-s','640x480','-i','-','-vf',vf().split(',')[1],'-f','rawvideo','-'],input=q.tobytes())
 p=np.frombuffer(y,dtype='u1')[640*480:].reshape(2,240,320)
 print('shift',np.where(p[0]==188),flush=True)
 for t in (60,435,451,887):
  still(t,vf()+',scale=640:480:in_color_matrix=bt709:out_color_matrix=bt601','grade%d.png'%t)
if __name__=='__main__':check()
