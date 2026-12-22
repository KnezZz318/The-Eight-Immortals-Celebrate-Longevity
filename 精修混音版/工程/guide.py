"""UVR MDX HQ5 used only to estimate time-varying mix balance. No replacement audio."""
from pathlib import Path
import time,os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,onnxruntime as ort
from scipy.signal import butter,sosfiltfilt
from scipy.fft import rfft,irfft
d=Path(__file__).resolve().parent
sr=44100
x=np.memmap(d.parents[1]/'试制一版/工程/input.raw',mode='r',dtype='<f4').reshape(-1,2)[:round(1028.04*sr)]
y=sosfiltfilt(butter(2,42,fs=sr,btype='high',output='sos'),x,axis=0).astype('f')
model=r'D:/Users/Lenovo/AppData/Local/Programs/Ultimate Vocal Remover/models/MDX_Net_Models/UVR-MDX-NET-Inst_HQ_5.onnx'
op=ort.SessionOptions();op.intra_op_num_threads=7;op.inter_op_num_threads=1
op.add_session_config_entry('session.intra_op.allow_spinning','0')
sess=ort.InferenceSession(model,op,providers=['CPUExecutionProvider'])
name=sess.get_inputs()[0].name
B=5120; H=1024; L=255*H; pad=24*H;stride=L-2*pad
w=np.hanning(B+1)[:-1].astype('f')
xpad=np.pad(y,((pad,len(y)%stride+L),(0,0)),mode='reflect')
acc=np.zeros((len(y)+2*L,2),np.float32);weight=np.zeros(len(acc),np.float32)
den=np.zeros(L+B,np.float32)
for t in range(256):den[t*H:t*H+B]+=w*w
fade=np.sin(np.linspace(0,np.pi/2,pad*2))**2
mixw=np.ones(L,np.float32);mixw[:2*pad]=fade;mixw[-2*pad:]=fade[::-1]
mixw[:H*4]=0;mixw[-H*4:]=0
st=time.time()
print('READY',name,sess.get_inputs()[0].shape,flush=True)
for k,s in enumerate(range(0,len(y)+pad,stride)):
 segment=np.pad(xpad[s:s+L].T,((0,0),(B//2,B//2)),mode='reflect')*.22
 spec=rfft(np.lib.stride_tricks.sliding_window_view(segment,B,axis=1)[:,::H,:]*w,axis=-1)
 inp=spec[:,:,:2560].copy().view('f').reshape(2,256,2560,2).transpose(0,3,2,1).reshape(1,4,2560,256).copy()
 inp[:,:,:3]=0
 pred=sess.run(None,{name:inp})[0][0]
 Y=(pred[::2]+1j*pred[1::2]).transpose(0,2,1)
 out=irfft(np.pad(Y,((0,0),(0,0),(0,1))),axis=-1)*w
 a=np.zeros((2,L+B),np.float32)
 for i in range(5):
  v=out[:,i::5].reshape(2,-1)
  a[:,i*H:i*H+v.shape[1]]+=v
 inst=(a[:,B//2:-B//2]/den[B//2:-B//2]).T*(1.01/.22)
 acc[s:s+L]+=inst*mixw[:,None];weight[s:s+L]+=mixw
 if k%10==0:print(k,round(s/sr,1),'elapsed',round(time.time()-st,1),flush=True)
weight=weight[pad:pad+len(y)]
assert weight.min()>.28
inst=acc[pad:pad+len(y)]/weight[:,None]
assert np.isfinite(inst).all()
v=(y-inst).mean(1)
v.astype('f').tofile(d/'guide.f32')
print('DONE',len(v),float(np.std(v)),float(np.std(inst)),round(time.time()-st,1))
