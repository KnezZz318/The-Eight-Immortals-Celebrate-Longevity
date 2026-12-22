from grade import *
import csv,json,collections
ass=root/'八仙庆寿 · 曲牌唱词.ass'
srt=root/'八仙庆寿 · 曲牌唱词.srt'
def rows():
 out=[[47.35,65.30,'岔曲头','过门','过门']]
 for key in ['start','middle','late','end']:
  for a,b,q,k,w in csv.reader((d/(key+'.tsv')).read_text(encoding='utf-8-sig').splitlines(),delimiter='\t'):
   a=float(a);b=float(b)
   assert a>=out[-1][1] and b>a and w and len(w)<=14
   if w=='不是你们':w='都是你们'
   if w=='斗大一个福寿字儿':w='斗大一幅寿字儿'
   if k=='和' and len(w)==1 and out[-1][4].endswith(w):w=out[-1][4]
   if w=='下一联，福如东海':out.append([a,b,q,k,w]);out.append([195.44,197.48,q,'过门','过门']);continue
   out.append([a,b,q,k,w])
 return out
def tim(t,side=False):
 h=int(t*100+.5)
 r='%02d:%02d:%02d,%03d'%(h//360000,h//6000%60,h//100%60,h%100*10) if side else '%d:%02d:%02d.%02d'%(h//360000,h//6000%60,h//100%60,h%100)
 return r
def head(face):
 def st(tag,font,size,fg,bd,sh,spc,bold=0):
  return f'Style: {tag},{font},{size},&H00{fg},&H000000FF,&H12141110,&H83201A16,{bold},0,0,0,100,100,{spc},0,1,{bd},{sh},5,0,0,0,1\n'
 return '''[Script Info]
Title: 八仙庆寿 · 单弦群曲
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 960
ScaledBorderAndShadow: yes
WrapStyle: 2
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
'''+st('Solo',face,72,'E9FAFF',3.8,2,2.4)+st('Reply',face,72,'94E2FF',3.8,2,2.4)+st('Mark','STLiti',46,'BCEBFF',2.6,1.5,3)+st('Tune','STLiti',43,'BDEAFF',0,0,2)+st('Title','STXingkai',110,'C3EFFF',4,2,9)+st('Sub','STKaiti',46,'F0FCFF',2.3,1,5)+''' 
[Events]
Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text
'''
def make(face='LXGW WenKai',sample=False):
 body=head(face)
 def write(a,b,style,text,x,y,z=2,fade=(65,60),extra=''):
  nonlocal body
  attr='{\\pos(%d,%d)\\fad(%d,%d)%s}'%(x,y,*fade,extra)
  body+=f'Dialogue: {z},{tim(a)},{tim(b)},{style},,0,0,0,,{attr}{text}\n'
 def label(a,b,q):
  w=round(len(q)*42+42);x=40
  # A narrow red cartouche kept out of the text and instrument areas.
  write(a,b,'Tune',f'm 0 0 l {w} 0 {w} 60 0 60',x,36,0,(170,140),r'\an7\p1\1c&H1D174C&\1a&H24&')
  write(a,b,'Tune',f'm 0 0 l 4 0 4 60 0 60',x,36,0,(170,140),r'\an7\p1\1c&H88CBEF&')
  write(a,b,'Tune',q,x+w//2+1,66,1,(170,140))
 data=rows()
 tunes=[]
 write(2.23,11.07,'Title','八仙庆寿',640,748,fade=(550,370))
 write(2.23,11.07,'Sub','单弦群曲 · 腰截',640,845,fade=(550,370))
 plain=[(2.23,11.07,'单弦八角鼓群曲《八仙庆寿》')]
 summaries=[];last=''
 for i,(a,b,q,k,w) in enumerate(data):
  new=q!=last
  if new:
   tunes.append([a,q]);last=q
  pos=plain[-1]
  info=('【'+q+'】') if new else ''
  if k=='过门' or k=='过板' or k=='卧牛':
   # Visual cue at entry, no persistent label replacing the instrumental performance.
   e=min(a+2.75,b) if k!='卧牛' else b
   write(a,e,'Mark','〔'+w+'〕',640,877,fade=(150,180))
   plain.append((a,e,info+'〔'+w+'〕'))
  else:
   text=w
   if k=='和':
    st='Reply'
    text='（'+w+'）'
   else:st='Solo'
   if k=='和' and q=='倒推船':
    # The group sustains the preceding final syllable. Keep the printed line in place.
    write(a,b,'Solo',w[:-1]+r'{\1c&H94E2FF&}'+w[-1],640,871,fade=(0,48))
    plain.append((a,b,info+'（'+w[-1]+'——）'))
   else:
    write(a,b,st,text,640,871,fade=(48,48))
    plain.append((a,b,info+text))
  summaries.append([tim(a),tim(b),q,k,w])
 for i,(a,q) in enumerate(tunes):
  b=tunes[i+1][0] if i+1<len(tunes) else 1022.1
  label(a+.03,b-.05,q)
 if sample:
  for i,font in enumerate(['LXGW WenKai','TsangerJinKai02 W04','STKaiti','STXingkai','Sino-Torch']):
   write(14,17,'Solo','众仙举目抬头看',640,150+i*150,extra=r'\fn'+font)
  (d/'font.ass').write_text(body,encoding='utf-8-sig');return
 ass.write_text(body,encoding='utf-8-sig')
 (d/'render.ass').write_text(body,encoding='utf-8-sig')
 srt.write_text('\n\n'.join(f'{i+1}\n{tim(a,True)} --> {tim(b,True)}\n{w}' for i,(a,b,w) in enumerate(plain))+'\n',encoding='utf-8-sig')
 with (d/'唱词时间表.tsv').open('w',encoding='utf-8-sig',newline='') as f:
  writer=csv.writer(f,delimiter='\t');writer.writerow(['起','止','曲牌','类型','实唱听校']);writer.writerows(summaries)
 chapters=[[0,'报幕']]+tunes
 meta=';FFMETADATA1\ntitle=八仙庆寿 · 单弦群曲\n'
 for i,(a,name) in enumerate(chapters):
  b=chapters[i+1][0] if i+1<len(chapters) else 1028.04
  meta+='[CHAPTER]\nTIMEBASE=1/1000\nSTART=%d\nEND=%d\ntitle=%s\n'%(round(a*1000),round(b*1000),name)
 (d/'chapters.txt').write_text(meta,encoding='utf8')
 print(len(plain),collections.Counter(v[3] for v in data),tunes)
if __name__=='__main__':
 make();make(sample=True)
