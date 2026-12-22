"""Check for new 400 ms loudness jumps and long dropouts on the actual decoded export."""
from master import *
from compare import old
def series(path):
 log=sp.run(['ffmpeg','-nostdin','-hide_banner','-nostats','-i',str(path),'-vn','-af','ebur128','-f','null','-'],capture_output=True,check=True).stderr.decode(errors='replace')
 z=np.array([list(map(float,m)) for m in re.findall(r't:\s*([.0-9]+)\s+TARGET.*?M:\s*([0-9.-]+)\s+S:\s*([0-9.-]+)',log)])
 assert len(z)==10280
 return z
if __name__=='__main__':
 print('READY',flush=True)
 x=series(old/'03 八仙庆寿 · 修复音频.flac')
 y=series(master)
 f=(x[:,0]>47)&(x[:,0]<1024)
 X=x[f,1];Y=y[f,1]
 measures={'frames':len(y),'window':'47s-1024s','median_new':float(np.median(Y)),'p01_p99_new':np.percentile(Y,[1,99]).tolist(),'short_term_10_90':np.percentile(y[f,2],[10,90]).tolist()}
 print(measures,flush=True)
 for h in (2,5,10):
  delta=Y[h:]-Y[:-h];base=X[h:]-X[:-h]
  # New jumps, not accent changes which were present in the recording.
  gap=np.abs(delta)-np.abs(base)
  k=np.argsort(-gap)[:6]
  new=(np.abs(delta)>=5)&(np.abs(base)<2)
  changes=[(round(float(y[f,0][q+h]),1),round(float(base[q]),2),round(float(delta[q]),2)) for q in k]
  print(h,'new >5 from <2',new.sum(),'top',changes,flush=True)
  measures[str(h*100)+'ms']=dict(new_abrupt_changes=int(new.sum()),largest_differences=changes)
 (d/'scan.json').write_text(json.dumps(measures,indent=2),encoding='utf8')
 print('DONE')
