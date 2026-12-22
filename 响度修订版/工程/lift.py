from rumble import *
from scipy.io import wavfile
def envelope(p,up=5.45,ceil=-.90):
 # Allow transient reduction only where the requested gain would overshoot.
 g=control(p,up,ceiling=ceil,style=1.7)
 # Bound rate of recovery and approach in addition to the already smooth envelope.
 allowed=up-g
 for i in range(1,len(allowed)):
  allowed[i]=max(allowed[i],allowed[i-1]-.070)
 for i in range(len(allowed)-2,-1,-1):
  allowed[i]=max(allowed[i],allowed[i+1]-.101)
 w=gaussian_filter1d(allowed,3.7)
 return up-np.maximum(w,allowed)
def audition(y,g):
 for t in [1,50,424,704,760,889,1013]:
  n=9
  seg=y[sr*t:sr*(t+n)]
  z=next(render(seg,g[400*t:400*(t+n)]))
  wavfile.write(d/f'check{t}.wav',sr,z.astype('f'))
def stats(x,y):
 # Background and vocal band comparisons at matched gain.
 bands=[24,75,100,120,150,210,310,420,1100,3800]
 def info(signal):
  out=[]
  w=np.hanning(sr).astype('f')
  for a in range(0,len(signal)-sr,20*sr):
   sel=signal[a:a+20*sr];z=sel[:len(sel)//sr*sr].mean(1).reshape(-1,sr)
   spec=abs(rfft(z*w))**2/(sr**2*.1875)
   out.append(10*np.log10(np.add.reduceat(spec,bands,axis=1)+1.e-15))
  return np.concatenate(out)
 b=info(x);p=info(y);diff=p-b
 def rounded(a):return a.astype('d').round(2).tolist()
 return dict(bands_hz=bands,median_db=rounded(np.median(diff,axis=0)),strongest_10pc_db=rounded(np.array([np.median(delta[col>=np.percentile(col,90)]) for col,delta in zip(b.T,diff.T)])),weakest_20pc_db=rounded(np.array([np.median(delta[col<=np.percentile(col,20)]) for col,delta in zip(b.T,diff.T)])),events={str(k):rounded(diff[k,:5]) for k in [3,89,705,714,765,807,891]})
def master():
 print('READY',flush=True)
 p=newpeaks();y=readclean()
 g=envelope(p)
 # Avoid amplifying the existing lead-in bed and the noise between the spoken names.
 speech=y[:46*sr].mean(1).reshape(-1,441)
 rms=10*np.log10(np.mean(speech**2,axis=1)+1.e-15)
 floor=smoothstep((-25.5-sm(rms,5.5))/14.)
 t=(np.arange(len(floor))+.5)*.01
 reduction=sm(floor,11.5)*5.75*(1-smoothstep((t-44.9)/1.1))
 reduction=np.maximum(reduction,7.25*(1-smoothstep((t-1.75)/.635)))
 g[:46*400]-=np.interp((np.arange(46*400)+.5)/400,t,reduction)
 np.save(d/'gain.npy',g)
 info={'gain_mean_dB':round(float(g.mean()),3),'gain_p10_p50_p90':np.percentile(g,[10,50,90]).round(3).tolist(),'max_10ms_step_dB':round(float(abs(g[4:]-g[:-4]).max()),3),'projected_peak_dBTP':round(float((g+p).max()),3)}
 print(info,flush=True)
 audition(y,g)
 print('SAMPLES',flush=True)
 if '--test' in sys.argv:return
 tmp=d/'lift.f32'
 with tmp.open('wb') as f:
  for z in render(y,g):
   assert abs(z).max()<.935
   z.tofile(f)
 ff('-y',*fmt,'-i',tmp,'-c:a','flac','-sample_fmt','s32','-bits_per_raw_sample','24','-compression_level','5','-metadata','title=八仙庆寿 · 增响版',dst)
 print('FLAC',flush=True)
 info['level']=meter(dst)
 info['low']=stats(get(),y)
 info['net_at_playback']=stats(get(),np.memmap(tmp,'<f4','r',shape=(length,2)))
 print(info['level'],info['low']['median_db'],info['low']['strongest_10pc_db'],flush=True)
 (d/'响度与低频.json').write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf8')
 assert info['level']['dBTP']<-.6 and info['level']['LUFS']>=-6.5
 print('DONE',flush=True)
if __name__=='__main__':master()
