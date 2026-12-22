from base import *
from scipy.io import wavfile
from scipy.signal import butter,sosfiltfilt
times=[387,445,835,879,760,705,66,420,660,1013,228]
if __name__=='__main__':
 a=orig();v=guide()
 for i in times:
  x=part(a,i-1,i+8).mean(1)
  y=sosfiltfilt(butter(2,42,fs=sr,btype='high',output='sos'),x).astype('f')
  rem=(y-part(v,i-1,i+8))[sr:-sr]
  b=band(rem,230,3000)
  wavfile.write(d/f'guide{i}.wav',sr,(rem*min(.95/abs(rem).max(),3.0)).astype('f'))
  print(i,'main/guide/230-3000 residual',np.round([db(y.var()),db(part(v,i,i+7).var()),db(b.var())],1))
