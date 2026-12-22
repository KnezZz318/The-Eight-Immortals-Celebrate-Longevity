from base import *
points=[(761.2,764.14),(763.36,764.14),(764.28,766.88),(766.96,769.9)]
bars=[(740.08,742.68),(752.2,754.72),(764.28,766.88),(776.24,778.99),(789.16,791.80)]
subbeats=[(764.28,764.65),(764.65,765.16),(765.16,765.64),(765.64,766.13),(766.13,766.65),(766.65,766.88)]
def one(y,start=760):
 p=powers(y)
 rows=np.array([stats(p,a,b,start) for a,b in points+subbeats])
 wide=rows[2]-rows[0]
 return {'lead_to_instrument':wide.round(3).tolist(),'lead_fill_choir':rows[:4].round(3).tolist(),'beat_data':rows[4:].round(3).tolist()}
def audit():
 out={}
 for a in earlier:
  y=get(a,760,771)
  test=one(y)
  out[str(a.name)]=test
  print(a.name,'lead,fill,chorus',np.round(np.array(test['lead_fill_choir'])[:,0],2),'delta',np.round(test['lead_to_instrument'],2),'beats',np.round(np.array(test['beat_data'])[:,0],2),flush=True)
 y=getp()
 z=[]
 for a,b in bars:
  p=powers(part(y,a-3.5,b+4))
  onebar=np.array([stats(p,u,v,a-3.5) for u,v in [(a-3.,a-.15),(a,b),(b+.12,b+3.)]])
  print(a,onebar[:,0].round(2),'bands',onebar[1].round(2),flush=True)
  z.append([a,onebar.round(3).tolist()])
 out['neighbors']=z
 meta=[]
 for a,b,k,label in cues():
  if k!='Mark' or a<60:continue
  p=powers(part(y,a-3.,b+2.7))
  levels=np.array([stats(p,u,v,a-3.) for u,v in [(a-2.75,a-.12),(a,b),(b+.12,b+2.4)]])
  meta.append([a,b,*levels[:,0].round(3).tolist(),round(float(levels[1,0]-.5*(levels[0,0]+levels[2,0])),3)])
 print('largest dips',sorted(meta,key=lambda x:x[-1])[:9])
 out['all_gaps']=meta
 (d/'过门逐级核查.json').write_text(json.dumps(out,ensure_ascii=False,indent=1),encoding='utf8')
if __name__=='__main__':audit()
