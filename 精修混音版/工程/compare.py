"""Aligned and gain-matched listening excerpts. Only the page is level-matched."""
from master import d,sp,master,root,sr,np,re,json
import base64
old=d.parents[1]/'试制一版'
samples=[(418.954,26),(0,11),(334,12),(1016.04,12)]
raw=np.memmap(old/'工程/input.raw',dtype='<f4',mode='r').reshape(-1,2)
def get(path,t,seconds):
 return np.frombuffer(sp.check_output(['ffmpeg','-nostdin','-v','error','-ss',str(t),'-i',str(path),'-vn','-t',str(seconds),'-ac','2','-ar',str(sr),'-f','f32le','-']),dtype='<f4').reshape(-1,2)
def process(x,encode=False):
 cmd=['ffmpeg','-v','error' if encode else 'info','-nostats','-hide_banner','-f','f32le','-ar',str(sr),'-ac','2','-i','-']
 if encode:cmd+=['-c:a','flac','-sample_fmt','s16','-f','flac','-']
 else:cmd+=['-af','ebur128=framelog=verbose','-f','null','-']
 out=sp.run(cmd,input=x.astype('<f4').tobytes(),capture_output=True,check=True)
 if encode:return base64.b64encode(out.stdout).decode()
 return float(re.search(r'I:\s*([.0-9-]+) LUFS',out.stderr.decode(errors='replace').split('Summary:')[-1]).group(1))
def build():
 reels=[[],[],[]];waveforms=[];stats=[]
 for i,(t,dur) in enumerate(samples):
  p=round(t*sr);n=dur*sr
  y=[raw[p:p+n],get(old/'04 八仙庆寿 · 中席耳机试听 26秒.mp4',0,dur) if i==0 else get(old/'03 八仙庆寿 · 修复音频.flac',t,dur),get(master,t,dur)]
  assert all(len(a)==n for a in y)
  levels=[]
  for reel,a in zip(reels,y):
   l=process(a)
   norm=a*10**((-20-l)/20)
   assert abs(norm).max()<.92
   levels.append([l,process(norm)])
   reel.append(norm)
  bins=[max(abs(b)) for b in np.array_split(y[2].mean(axis=1),198)]
  waveforms.append(np.round(np.array(bins)/max(bins),3).tolist())
  stats.append(levels)
  print(i,levels,flush=True)
 payload=[process(np.concatenate(r),True) for r in reels]
 (d/'compare_levels.json').write_text(json.dumps(stats),encoding='utf8')
 txt=(d/'compare.template.html').read_text(encoding='utf8')
 (root/'同响度对照.html').write_text(txt.replace('__AUDIO__',json.dumps(payload)).replace('__BINS__',json.dumps(waveforms)),encoding='utf8')
 print('DONE',flush=True)
if __name__=='__main__':build()
