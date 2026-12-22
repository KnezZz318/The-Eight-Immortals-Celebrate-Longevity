from grade import *
import av
from PIL import Image, ImageDraw
def getimgs(times,width,out,cols):
 height=width*3//4
 canvas=Image.new('RGB',(cols*width,(height+20)*((len(times)+cols-1)//cols)))
 pen=ImageDraw.Draw(canvas)
 with av.open(str(picture)) as c:
  st=c.streams.video[0];st.thread_type='AUTO';last=-20
  for j,t in enumerate(times):
   if t-last>2.5 or t<=last:c.seek(int((t-.10)/st.time_base),stream=st)
   for f in c.decode(st):
    if f.time>=t-.015:
     rgb=f.to_image().resize((width,height))
     x=j%cols*width;y=j//cols*(height+20)
     canvas.paste(rgb,(x,y));pen.text((x+6,y+height+1),'%05.2f'%t,fill='white')
     break
   last=t
 canvas.save(d/(out+'.jpg'),quality=91)
if __name__=='__main__':
 print('READY')
 getimgs([10.5,12.2,13,14.4,15.4,16.3,16.9,17.8,18.9,19.7,20.9,21.9,23.5,25.7,26.6,27.8,29,30.9,32,33.5,35.7,37.8,39.2,41.4,43.8,45.9,48,58],350,'opening',4)
 getimgs([62,90,116,126,158,201,224,233,260,275,300,315,339,351,372,382,405,425,431,465,476,481,493,509,525,532,537,566],330,'cast1',4)
 getimgs([579,589,594,623,649,655,662,674,732,737,762,785,804,816,821,850,870,897,905,910,915,925,937,952,970,974,980,995,1007,1015,1020,1025],330,'cast2',4)
 print('DONE')
