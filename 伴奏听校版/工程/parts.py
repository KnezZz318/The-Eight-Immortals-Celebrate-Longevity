from survey_all import *
from scipy.io import wavfile
def listen_stat():
 t0=orig();v=guide();p=getp()
 for a in [65,383,445,834,879,1012,760,797]:
  test=d/f'test{a}.wav'
  if not test.exists():continue
  z=wavfile.read(test)[1]
  b=a+len(z)/sr
  f=spectral(part(t0,a,b),part(v,a,b),part(p,a,b),z)
  m=(f[:,1]>f[:,0])&(f[:,6]>1.e-5)
  if m.sum()<1:continue
  e=f[m].mean(0)
  print(a,'frames',m.sum(),'rel',round(float(db(e[6]/e[7])),2),'dB change',np.round([db(e[8]/e[6]),db(e[9]/e[7])],2),'p80',round(float(np.percentile(db(f[m,8]/f[m,6]),80)),2))
if __name__=='__main__':listen_stat()
