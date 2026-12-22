from design import *
def ab():
 n=12*sr
 items=[]
 for p in [src,dst]:
  buf=sp.check_output(['ffmpeg','-v','error','-nostdin','-ss','703.6','-t','12','-i',str(p),*fmt,'-'])
  v=np.frombuffer(buf,'<f4').reshape(n,2).copy()
  edge=np.sin(np.linspace(0,np.pi/2,1764))**2
  v[:len(edge)]*=edge[:,None];v[-len(edge):]*=edge[::-1,None]
  items.append(v)
 out=dest/'11分45秒 · 先旧后新.flac'
 wave=np.concatenate(items).astype('<f4')
 sp.run(['ffmpeg','-nostdin','-v','error','-y',*fmt,'-i','-','-c:a','flac','-sample_fmt','s32','-bits_per_raw_sample','24',str(out)],input=wave.tobytes(),check=True)
 q=np.frombuffer(sp.check_output(['ffmpeg','-v','error','-i',str(out),*fmt,'-']),'<f4').reshape(-1,2)
 assert np.max(abs(q-wave))<1.4e-7
 print('seconds',len(q)/sr,'RMS change',round(float(db(np.std(q[n:])/np.std(q[:n]))),2),flush=True)
if __name__=='__main__':ab()
