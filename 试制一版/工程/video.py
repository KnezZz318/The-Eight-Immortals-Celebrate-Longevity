"""P15 frame-accurate chroma restoration. All outputs stay under this edition."""
from pathlib import Path
import csv, subprocess as sp, time, json
from collections import deque
import numpy as np
import av
from scipy.ndimage import gaussian_filter1d,maximum_filter1d

here=Path(__file__).resolve().parent
src=here.parent.parent
movie=src/'八仙庆寿 高质版/176699367-1-160.mp4'
flags={}
with (src/'八仙庆寿_P15_顶部品红条候选时码.csv').open(encoding='utf-8-sig') as h:
    for r in list(csv.reader(h))[1:]:
        for k in range(int(r[0]),int(r[1])+1): flags[k]=(int(r[0])-1,int(r[1])+1)
assert len(flags)==590
def careful_fix(y,bank,k):
    # Protect luma, current-frame detail and local motion. Use only unflagged adjacent chroma.
    p,n=flags[k]
    other=[v for v in (p,n) if v in bank]
    if not other: return 0
    uv=y[480:].reshape(2,240,320)[:,:21,:]
    ref=[bank[v][480:].reshape(2,240,320)[:,:21,:].astype('f') for v in other]
    d=[np.abs(bank[v][32:148:2,32:608:2].astype('f')-y[32:148:2,32:608:2]).mean() for v in other]
    r=ref[int(np.argmin(d))] if abs(d[0]-d[-1])>4 else sum(ref)/len(ref)
    delta=uv[1].astype('f')-r[1]
    # Limit repair to chroma rows with a broad positive red displacement.
    md=np.median(delta[:,28:-28],axis=1)
    mask=np.clip((md-5)/23,0,1)
    mask=maximum_filter1d(mask,3)
    local=gaussian_filter1d(delta,2,axis=1)
    mix=mask[:,None]*np.clip((local-1)/19,0,1)
    if mix.max()<.5:return 0
    old=y[:480].copy()
    uv[:]=np.rint(uv*(1-mix)+r*mix).clip(0,255).astype('uint8')
    assert np.array_equal(old,y[:480])
    return int((mix>.5).sum())
filt='deblock=filter=weak:block=8:alpha=0.07:beta=0.04,atadenoise=0a=0.008:0b=0.015:1a=0.03:1b=0.06:2a=0.03:2b=0.06:s=5,crop=586:476:28:0,zscale=w=640:h=480:f=spline36:min=bt470bg:m=bt470bg:pin=bt470bg:p=bt470bg:tin=smpte170m:t=smpte170m:rin=limited:r=limited,eq=saturation=0.94,setsar=1,format=yuv420p'
out=here/'picture.mp4'
cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','yuv420p','-video_size','640x480','-framerate','25','-i','pipe:0','-vf',filt,'-c:v','libx264','-threads','6','-preset','medium','-crf','15','-tune','film','-g','100','-color_range','tv','-colorspace','bt470bg','-color_primaries','bt470bg','-color_trc','smpte170m','-an',str(out)]
print('READY VIDEO',flush=True)
start=time.time()
enc=sp.Popen(cmd,stdin=sp.PIPE,bufsize=1024*1024)
bank={};stats={}
def emit(i):
    y=bank[i]
    if i in flags:stats[i]=careful_fix(y,bank,i)
    enc.stdin.write(y.tobytes())
    if i%2500==0:print('frame',i,'elapsed',round(time.time()-start,1),flush=True)
    bank.pop(i-3,None)
try:
    with av.open(str(movie)) as c:
        st=c.streams.video[0];st.thread_type='AUTO'
        for k,v in enumerate(c.decode(st)):
            assert abs(float(v.time)-k/25)<.00002
            bank[k]=v.to_ndarray(format='yuv420p').copy()
            if k>=3:emit(k-3)
        for i in range(k-2,k+1):emit(i)
finally:
    enc.stdin.close()
    code=enc.wait()
assert k+1==25701 and code==0
summary={'frames':k+1,'flagged':len(flags),'repaired':sum(x>0 for x in stats.values()),'unmodified':[i for i,x in stats.items() if not x],'filter':filt}
print(summary,flush=True)
(here/'picture_stats.json').write_text(json.dumps({**summary,'pixels':stats}),encoding='utf8')
