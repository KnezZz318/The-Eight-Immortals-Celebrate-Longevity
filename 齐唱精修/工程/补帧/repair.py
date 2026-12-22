"""Local 25 fps YUV420 patches in the timebase of picture.mp4."""
from pathlib import Path
import numpy as np, av,json
from scipy.ndimage import map_coordinates,gaussian_filter
from PIL import Image,ImageDraw
d=Path(__file__).resolve().parent
with np.load(d.parent/'rows.npz') as cache:
 f={int(k):cache[k] for k in cache}
# One more natural frame at the end, after the last white tracking streak.
with av.open(str(d.parents[2]/'试制一版/工程/picture.mp4')) as c:
 stream=c.streams.video[0]
 c.seek(int(23286/(25*stream.time_base)),stream=stream)
 for frame in c.decode(stream):
  i=round(25*frame.time)
  if i==23287:f[i]=frame.to_ndarray(format='yuv420p');break
assert 23287 in f
def split(n):
 m=f[n]
 return [m[:480].astype('f'),*m[480:].reshape(2,240,320).astype('f')]
def pack(planes):
 return np.clip(np.rint(np.concatenate([a.ravel() for a in planes])),0,255).astype('u1').reshape(720,640)
def ease(z):
 u=np.clip(z,0,1)
 return u*u*(3-2*u)
def mix(a,b,q):return a+(b-a)*q
def draw(yuv):
 return av.VideoFrame.from_ndarray(yuv,format='yuv420p').to_image()
def grid(name,a,w=380,cols=3):
 h=w*3//4
 pic=Image.new('RGB',(w*cols,h*((len(a)+cols-1)//cols)));dr=ImageDraw.Draw(pic)
 for i,(n,frame) in enumerate(sorted(a.items())):
  u,v=(i%cols)*w,(i//cols)*h
  pic.paste(draw(frame).resize((w,h)),(u,v));dr.text((u+16,v+16),str(n),stroke_width=2,stroke_fill='black')
 pic.save(d/(name+'.jpg'),quality=94)
def strip_replace(n,lower,upper,anchor,ramp=14):
 # Feather only the damaged scanline band. In the worst case the whole frame is dirty.
 out=[]
 for k,(old,ref) in enumerate(zip(split(n),split(anchor))):
  y=np.arange(len(old))[:,None]*(1 if k==0 else 2)
  t=ease((y-lower+ramp)/ramp)*ease((upper+ramp-y)/ramp)
  out.append(mix(old,ref,t))
 return {n:pack(out)}
def mend(a,lo,hi):
 a[lo:hi]=np.linspace(a[lo-1],a[hi],hi+2-lo)[1:-1]
def pan():
 # Camera-pan mosaic. The singer entering from the left at frame 338 is the man
 # at the right of 345, approximately 478 pixels apart. The last tile (350) matches
 # the left part of 345 after ~197 pixels of horizontal and ~16 pixels of vertical travel.
 keys=[335,345,350]
 tiles=[split(n) for n in keys]
 for k in range(3):
  s=1 if k==0 else 2
  mend(tiles[0][k],415//s,429//s)
  mend(tiles[2][k],114//s,129//s)
  tiles[1][k]=gaussian_filter(tiles[1][k],(1.85/s,4.8/s))
  tiles[2][k]=gaussian_filter(tiles[2][k],(.37/s,1.35/s))
 # Suppress burst noise in the curtain without washing out the faces.
 curtain=ease((124-gaussian_filter(tiles[1][2],2.2))/23)
 for k in range(3):
  s=1 if k==0 else 2
  m=curtain.repeat(2,0).repeat(2,1) if k==0 else curtain
  old=tiles[1][k]
  tiles[1][k]=mix(old,gaussian_filter(old,(5/s,7/s)),m)
 # Camera trajectory inferred from surviving curtain pleats and the actors.
 travel=[0,38,77,118,173,237,308,384,460,528,595,647,698,737,768,795,828]
 vertical=[0,1,2,3,5,8,11,15,19,23,26,30,34,38,41,42,42]
 output={}
 for n in range(336,351):
  t=n-335;out=[]
  for k in range(3):
   s=1 if k==0 else 2
   y,x=np.mgrid[:480:s,:640:s].astype('f')
   px=x-travel[t];py=y-vertical[t]
   pieces=[]
   for i,(origin,level) in enumerate([(0,0),(595,26),(795,42)]):
    u=np.clip(px+origin,9,631)/s;v=np.clip(py+level,14,471)/s
    pieces.append(map_coordinates(tiles[i][k],[v,u],order=1,mode='nearest'))
   # Feather the joins in curtain/background regions, not on a face.
   w1=ease((px+1)/43);w2=ease((px+496)/62)
   z=mix(mix(pieces[2],pieces[1],w2),pieces[0],w1)
   if n<339:
    ylimit={336:383,337:356,338:216}[n]
    # Retain useful original motion on the entering side and the moving hand.
    src=split(n)[k]
    if n==338:src=gaussian_filter(src,(1.1/s,1.7/s))
    keep=(1-ease((y-ylimit+48)/48))*ease((x-6)/12)*ease((634-x)/12)
    if n==338:keep*=.57
    z=mix(z,src,keep)
   if n==350:z=mix(z,tiles[2][k],.93)
   out.append(z)
  output[n]=pack(out)
 return output
def last():
 # Two intact source images, aligned via visible head tilt and vertical camera drift.
 # No face generator or external imagery. More of the original source at either end.
 A=split(23268);B=split(23287)
 output={}
 def motion(y,x):
  face=ease((x-264)/63)*ease((494-x)/60)*ease((y-57)/54)*ease((307-y)/56)
  secondary=ease((y-287)/60)*ease((228-x)/46)
  drift=ease((y-18)/80)*ease((471-y)/38)
  # The measured shoulder motion differs from the head motion.
  dx=(1.65+.0045*x+4.4*secondary)*drift
  dy=(-26.4-.0026*x+1.8*secondary)*drift
  dx0=5.0-.157*(y-187)+.009*(x-383)
  dy0=-4.8+.152*(x-383)+.071*(y-187)
  return mix(dx,dx0,face),mix(dy,dy0,face)
 for n in range(23269,23287):
  k=n-23268
  t=ease((k-1)/18)
  out=[]
  for j,(a,b) in enumerate(zip(A,B)):
   s=1 if j==0 else 2
   y,x=np.mgrid[:480:s,:640:s].astype('f')
   # Invert the interpolated coordinates by fixed point iterations.
   yy,xx=y,x
   for _ in range(4):
    dx,dy=motion(yy,xx)
    xx=x-t*dx;yy=y-t*dy
   xa=xx/s;ya=yy/s;xb=(xx+dx)/s;yb=(yy+dy)/s
   u=map_coordinates(a,[ya,xa],order=1,mode='nearest')
   v=map_coordinates(b,[yb,xb],order=1,mode='nearest')
   alpha=ease((k-3)/12)
   face=ease((x-268)/52)*ease((498-x)/54)*ease((y-65)/52)*ease((298-y)/40)
   alpha=mix(alpha,ease((k-6)/5),face)
   # The bottom few lines reveal new detail as the frame moves up.
   alpha=mix(alpha,1.,ease((y-437)/28)*ease((k-1)/4))
   alpha*=1-ease((24-y)/15)*(1-ease((k-14)/5))
   out.append(mix(u,v,alpha))
  output[n]=pack(out)
 return output
if __name__=='__main__':
 patches=[pan(),strip_replace(3118,-1,481,3117),strip_replace(19644,228,331,19643),strip_replace(21866,0,214,21865),last()]
 manifest=[]
 for group in patches:
  start=min(group);end=max(group);assert sorted(group)==list(range(start,end+1))
  file=f'patch_{start:05d}_{end:05d}.yuv'
  buf=np.stack([group[n] for n in range(start,end+1)])
  assert buf.shape==(end-start+1,720,640) and buf.dtype==np.uint8
  buf.tofile(d/file)
  assert (d/file).stat().st_size==460800*len(buf)
  manifest.append(dict(start=start,end=end,file=file))
  print(start,end,file)
  if len(group)>1:grid(f'proof_{start}',{start-1:f[start-1],**group,end+1:f[end+1]},376,4)
 grid('proof_singles',{k:v for group in patches[1:4] for n in group for k,v in [(n-1,f[n-1]),(n,group[n]),(n+1,f[n+1])]},430)
 grid('proof_faces',{k:v for k,v in patches[-1].items() if k in [23270,23274,23276,23278,23280,23284]},640,2)
 (d/'manifest.pending.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
 (d/'manifest.pending.json').replace(d/'manifest.json')
