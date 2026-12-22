import csv
from survey_all import *
from balance import rides
from inspect_music import one
def audit_table():
 print('READY',flush=True)
 live=np.array(getp());new=np.array(raw(d/'render.f32'))
 assert np.array_equal(live[:47*sr],new[:47*sr])
 # No rounding in the source-to-finished measurements. All sources share the P15 sample grid.
 p=np.load(d/'level_live.npy');origlevel=np.load(d/'level_orig.npy')
 q=timing(new);np.save(d/'level_new.npy',q)
 print('levels',flush=True)
 source=np.array(orig());v=np.array(guide())
 vals=[]
 for i in range(0,n,H*480):
  j=max(i-16*H,0);e=min(n,i+496*H)
  val=spectral(source[j:e],v[j:e],live[j:e],new[j:e])
  vals.append(val[(i-j)//H:(i-j)//H+480])
 feat=np.vstack(vals)
 np.save(d/'features_new.npy',feat)
 assert np.allclose(feat[:,:8],np.load(d/'feat.npy'),rtol=1e-3,atol=1e-7)
 print('features',flush=True)
 audit=[]
 for a,b,k,txt in nodes():
  lo=max(0,round((a*sr-N//2)/H));hi=max(lo+1,round((b*sr-N//2)/H))
  subset=feat[lo:hi]
  raw0=window(origlevel,a,b)
  old=window(p,a,b);after=window(q,a,b)
  ok=(subset[:,1]>subset[:,0])&(subset[:,6]>1e-5)&(subset[:,7]>1e-4)
  proxy=['','']
  if ok.sum()>=8 and ok.mean()>.08 and k in ['Solo','Reply']:
   z=subset[ok].mean(0)
   proxy=[round(float(db(z[8]/z[6])),2),round(float(db(z[9]/z[7])),2)]
  key={'rest':'句间','Mark':'曲式标记','Solo':'领唱或领接合','Reply':'合唱'}[k]
  manual=any(c<=(a+b)/2<=e for _,c,e,_,_ in rides)
  notes='单独修正' if manual else '随伴奏辨识度轻调' if proxy[0]!='' and proxy[0]>.1 else '保留原有强弱'
  audit.append([clock(a),clock(b),key,txt,*np.round([raw0[0],old[0],after[0],after[0]-old[0],after[2]-old[2],after[1]-old[1],after[3]-old[3]],2),*proxy,notes])
 with (dest/'逐段核查.csv').open('w',encoding='utf-8-sig',newline='') as fobj:
  w=csv.writer(fobj);w.writerow(['起点','终点','类型','内容','P15全混音 K电平','间隙版全混音 K电平','本版全混音 K电平','本版减间隙版 dB','390–2400 Hz 变化 dB','100–390 Hz 变化 dB','2500–6400 Hz 变化 dB','唱中伴奏占优频点估计变化 dB','唱中人声占优频点估计变化 dB','处理']);w.writerows(audit)
 for key in ['单独修正','随伴奏辨识度轻调','保留原有强弱']:
  print(key,sum(x[-1]==key for x in audit))
 print('manual',[(x[0],x[6],x[7]) for x in audit if x[-1]=='单独修正'])
 voice=[x for x in audit if x[11]!='']
 for key in ['领唱或领接合','合唱']:
  z=[x for x in voice if x[2]==key]
  print(key,len(z),np.median([[x[11],x[12]] for x in z],axis=0))
 print('tails',[(x[0],x[3],x[7]) for x in audit if x[7]<-.08 or x[7]>.6])
 print('target',one(part(new,760,771)))
 # Flag 100ms neighborhoods with newly introduced dips and compare section junctions.
 for a,b in [(0,47),(47,1025),(1025,1028)]:
  z=q[a*100:b*100,0];y=p[a*100:b*100,0]
  delta=10*np.log10((uniform_filter1d(z,10)+1e-10)/(uniform_filter1d(y,10)+1e-10))
  print(a,'worst100',a+delta.argmin()/100,round(float(delta.min()),3),round(float(delta.max()),3))
 seg={}
 for t in [373.12,534.5,764.28,801.64,905.9]:
  b=next(u for l,u,k,txt in nodes() if l==t)
  seg[t]=[list(map(float,np.round([window(arr,t-3,t-.14)[0],window(arr,t,b)[0],window(arr,b+.08,b+3.02)[0]],3))) for arr in [origlevel,p,q]]
 (d/'前后对照.json').write_text(json.dumps(seg,ensure_ascii=False,indent=2),encoding='utf8')
 print('DONE',flush=True)
if __name__=='__main__':audit_table()
