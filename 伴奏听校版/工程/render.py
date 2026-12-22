from balance import *
from survey_all import timing
from scipy.signal import sosfilt
import time
sys.path.insert(0,str(r/'响度修订版/工程'))
from design import meter
def main():
 print('READY',flush=True)
 x=orig();v=guide();y=getp()
 # Sequential read into contiguous arrays to avoid interleaving seeks across three large recordings.
 y=np.array(y);v=np.array(v);x=np.array(x)
 st=time.monotonic()
 print('loaded',flush=True)
 stride=H*441*2;pad=H*90
 fpath=d/'render.f32'
 maxpk=[];seams=[];drops=[]
 with fpath.open('wb') as out:
  for i in range(0,n,stride):
   a=max(i-pad,0);e=min(i+stride+pad,n)
   inc=delta(y[a:e],x[a:e],v[a:e],a/sr)
   ii=max(i-4410,0);ee=min(i+stride+4410,n)
   q,g=ceiling(y[ii:ee],inc[ii-a:ee-a])
   if ii<47*sr:
    stop=min(ee,47*sr)
    q[:stop-ii]=y[ii:stop]
   if ee>n-sr:
    left=max(ii,n-sr)
    q[left-ii:]=y[left:ee]
   if i:
    # The same signal has been processed twice through the independently padded windows.
    overlap=abs(tail-q[4410-441:4410+441]).max()
    seams.append([i,round(float(overlap),9)])
   tail=q[i-ii+stride-441:i-ii+stride+441].copy()
   c=q[i-ii:i-ii+stride]
   assert np.isfinite(c).all() and abs(c).max()<.934
   c.tofile(out);maxpk.append(float(abs(c).max()))
   drops.append(float(g.max()))
   if i%(stride*20)==0: print('progress',round(i/sr,1),round(time.monotonic()-st,1),'peak',round(max(maxpk),4),flush=True)
 print('max boundary error',max(k[1] for k in seams),'peak',max(maxpk),'max control',max(drops),flush=True)
 assert fpath.stat().st_size==n*8
 (d/'分段核验.json').write_text(json.dumps(dict(max_sample=max(maxpk),max_change=max(drops),overlaps=seams),indent=1),encoding='utf8')
 assert max(k[1] for k in seams)<.00005
 ff('-y',*fmt,'-i',fpath,'-c:a','flac','-compression_level','5','-sample_fmt','s32','-bits_per_raw_sample','24','-metadata','title=八仙庆寿 · 伴奏听校版',audio)
 print('encoded',flush=True)
 m=meter(audio)
 print(m,flush=True)
 assert m['dBTP']<=-.65 and abs(m['LUFS']+5.9)<=.28
 (d/'整曲响度.json').write_text(json.dumps(m,indent=2),encoding='utf8')
 print('DONE',flush=True)
if __name__=='__main__':main()
