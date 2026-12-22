from mastering import *
from scipy.signal import butter,sosfiltfilt
def main():
 y=excerpt(master,750,781);x=excerpt(target,750,781)
 assert np.array_equal(x[:8*sr],y[:8*sr]) and np.array_equal(x[22*sr:],y[22*sr:])
 met={}
 for k,sig in [('before',y),('after',x)]:
  # 100 ms peak and RMS changes relative to base on each side of the repair.
  b=sig.mean(1)
  windows=np.lib.stride_tricks.sliding_window_view(b,4410)[::441]
  curve=db(np.mean(windows**2,axis=1))
  band=sosfiltfilt(butter(3,[4500,8000],btype='bandpass',output='sos',fs=sr),b)
  sub={}
  for a,u in [(752.20,754.72),(764.28,766.88),(776.24,778.99)]:
   sl=slice(round((a-750)*sr),round((u-750)*sr))
   sub[str(a)]=round(float(db(band[sl].var()/b[sl].var())),2)
  met[k]=sub
  if k=='before':ref=curve
  else:
   err=curve-ref
   met['max_10ms_change_100ms_rms_difference_dB']=round(float(abs(np.diff(err)).max()),3)
   met['peak_near_boundary_delta_dBFS']=[round(float(db(np.max(abs(x[round((t-750)*sr)-441:round((t-750)*sr)+441]-y[round((t-750)*sr)-441:round((t-750)*sr)+441]))**2)),2) for t in (758,772)]
 before=decode(oldpath).copy()
 now=decode(previewpath).copy()
 for clip in [before,now]:
  n=round(sr*.025);w=.5-.5*np.cos(np.pi*np.arange(n)/(n-1))
  clip[:n]*=w[:,None];clip[-n:]*=w[::-1,None]
 seq=np.concatenate([before,now])
 dest=d/'12分45秒 · 先旧后新.flac'
 write(dest,seq)
 verify=decode(dest)
 assert len(verify)==30*sr and np.max(abs(verify-seq))<1.3e-7
 met['comparison_LUFS_dBTP']=[measure(verify[:15*sr]),measure(verify[15*sr:])]
 print(met,flush=True)
 (dirp/'衔接检查.json').write_text(json.dumps(met,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
