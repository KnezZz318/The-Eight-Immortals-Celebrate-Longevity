from base import *
from scipy.io import wavfile
from scipy.signal import resample_poly
if __name__=='__main__':
 y=raw(d/'render.f32')
 pieces=[];duration=0;index=0
 key=[]
 def export():
  global index,duration,pieces,key
  wavfile.write(d/f'listen_fill{index}.wav',14700,np.concatenate(pieces))
  print(index,round(duration,2),key,flush=True)
  index+=1;key=[];duration=0;pieces=[]
 for a,b,k,w in cues():
  if k!='Mark':continue
  x=resample_poly(part(y,a-.21,b+.20).mean(1),1,3)
  dur=len(x)/14700
  if duration+dur>14.8:export()
  win=step=np.sin(np.linspace(0,np.pi/2,360))**2
  x[:360]*=win;x[-360:]*=win[::-1]
  key.append(a);pieces.append(x);duration+=dur
 if pieces:export()
