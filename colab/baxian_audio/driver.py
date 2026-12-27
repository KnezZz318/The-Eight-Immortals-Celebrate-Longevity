"""Eight Immortals | GPU restoration experiment. Run on P15 and the reviewed R1 master."""
from pathlib import Path
import hashlib, json, os, shutil, subprocess as sp, re, time
import numpy as np
import torch
from engine import SR, TILE, TOTAL, tile, level, match
from learn import train, banks
from blind import build
from excerpts import EXAMPLES, SPANS

HASHES={'P15.m4a':'2c6d5c04bebf506957860c0b22ac72d380bc56e5c2b9cc5df302a01061234732',
        'R1.flac':'f4c66212a581c0145002ac277cac8abda6c41ee7c7601019163e143b6acfb693'}
PROFILES={'CHECK':(1250,[23],24,80),'MEGA':(4000,[23,83,149],32,96)}
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as stream:
  for data in iter(lambda:stream.read(1024*1024),b''):h.update(data)
 return h.hexdigest()
def ff(*args):
 sp.run(['ffmpeg','-v','error','-xerror','-nostdin','-y',*map(str,args)],check=True)
def meter(p):
 data=sp.run(['ffmpeg','-nostdin','-nostats','-hide_banner','-i',str(p),'-vn','-af','ebur128=peak=true:framelog=verbose','-f','null','-'],capture_output=True,check=True).stderr.decode(errors='replace').split('Summary:')[-1]
 return {key:float(re.search(k+r'\s*([+-]?[0-9.]+)',data).group(1)) for key,k in zip(['LUFS','LRA','dBTP'],['I:','LRA:','Peak:'])}
def publish(path,dest):
 dest=Path(dest);dest.parent.mkdir(exist_ok=True,parents=True)
 if path.resolve()==dest.resolve():return
 other=dest.with_suffix(dest.suffix+'.inprogress')
 shutil.copyfile(path,other)
 if sha(other)!=sha(path):raise IOError('Copy mismatch '+str(path))
 os.replace(other,dest)
def inputs(source,cache):
 cache.mkdir(exist_ok=True,parents=True)
 music=[]
 for name,key in HASHES.items():
  local=cache/name;dst=cache/(name+'.raw')
  if not local.exists() or sha(local)!=key:
   pieces=[source/name] if (source/name).is_file() else [source/(name+'.001'),source/(name+'.002')]
   if not all(p.is_file() for p in pieces):raise FileNotFoundError('缺少音频输入，请确认 Drive 账号及目录 '+str(pieces))
   with open(local,'wb') as out:
    for p in pieces:
     with open(p,'rb') as f:shutil.copyfileobj(f,out,length=1024*1024)
   if sha(local)!=key:raise ValueError('输入与指定母带的 SHA-256 不一致 '+name)
  ff('-i',local,'-map','0:a:0','-ac',2,'-ar',SR,'-f','f32le',dst)
  x=np.memmap(dst,'<f4','r').reshape(-1,2)
  if name=='R1.flac' and len(x)!=TOTAL:raise ValueError('R1 时长异常')
  if not TOTAL<=len(x)<TOTAL+4096:raise ValueError('P15 采样数异常')
  music.append(x[:TOTAL])
 src,mix=music
 mid=src.mean(1)
 p=np.mean((mid>.70)|(mid<-.54))
 assert .28<p<.30, ('输入电平错误',p)
 # Check timing with raw decoded audio, including the end of the programme.
 from scipy.signal import correlate
 for t in [10,326,764,1018]:
  a=mid[t*SR:(t+1)*SR];b=mix[t*SR:(t+1)*SR].mean(1)
  if abs(correlate(a,b,method='fft').argmax()-len(a)+1)>1:raise ValueError('时间基准异常')
 return src,mid,mix
def train_all(mid,checkpoints,profile):
 steps,seeds,bs,_=PROFILES[profile]; X=banks(mid,SPANS)
 print('训练与独立验证窗口数',*[len(v) for v in X],flush=True)
 nets=[];logs={}
 for seed in seeds:
  model,hist=train(X,checkpoints,'cuda',steps,seed,bs)
  logs[seed]=hist
  if max(i['val_median_db'] for i in hist)>0:nets.append(model)
 if not nets:raise ValueError('所有学习模型均未通过模拟验证，保留 R1')
 return nets,logs
def run(source,work,output,profile='MEGA',full=True,choice='consensus',local_models=None):
 if not torch.cuda.is_available():raise RuntimeError('请选择 GPU 运行时。')
 if profile not in PROFILES:raise ValueError(profile)
 torch.set_num_threads(2)
 print('GPU',torch.cuda.get_device_name(0),'PyTorch',torch.__version__,flush=True)
 t0=time.time();work=Path(work);source=Path(source)
 version=hashlib.sha256(b''.join((Path(__file__).parent/f).read_bytes() for f in ['gpu_restore.py','learn.py','engine.py','driver.py','excerpts.py'])).hexdigest()[:10]
 root=Path(output)/(profile+'_'+version)
 root.mkdir(parents=True,exist_ok=True)
 src,mid,mix=inputs(source,work)
 nets,history=train_all(mid,local_models or root/'models',profile)
 chunks=root/'blocks';chunks.mkdir(exist_ok=True)
 def compute(k):
  b=k*TILE;e=min(len(src),b+TILE)
  p=chunks/('%03d.npy'%k)
  if p.is_file():
   try:
    v=np.load(p,allow_pickle=False)
    if v.shape==(3,e-b) and v.dtype==np.float32 and np.isfinite(v).all() and sha(p)==p.with_suffix('.sha256').read_text():return v
   except (ValueError,OSError,EOFError):pass
  y=tile(k,mid,mix,nets,'cuda',PROFILES[profile][-1])
  tmp=work/'block.npy';np.save(tmp,y)
  shutil.copyfile(tmp,p)
  p.with_suffix('.sha256').write_text(sha(tmp))
  return y
 names=['R1 母带','多尺度迭代','自监督网络','两者一致处']
 # Use the exact same sample grid and tile calculations for the reel and the full master.
 clips=[];diff=[]
 for a,b,title,note in EXAMPLES:
  lo=a*SR;hi=b*SR;A=lo//TILE;B=(hi-1)//TILE
  residual=np.hstack([compute(k) for k in range(A,B+1)])[:,lo-A*TILE:hi-A*TILE]
  dry=mix[lo:hi];versions=[match(dry)]
  for c in residual:versions.append(match(dry+c[:,None]))
  clips.append(dict(title=title,start=a,note=note,versions=versions))
  diff.append(dict(start=a,end=b,title=title,matched_K=[round(float(level(q)),3) for q in versions],relative_change_dB=[round(float(10*np.log10(max(1e-14,np.mean(c**2)/np.mean(dry**2)))),2) for c in residual]))
  print('试听',a,title,flush=True)
 page=build(work/'listen.html',clips,names)
 publish(page,root/'listen.html')
 del clips
 result=dict(profile=profile,code=version,model_count=len(nets),validation=history,comparisons=diff)
 def report():
  result['seconds']=round(time.time()-t0,2)
  (root/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 report()
 print('试听页已生成',root/'listen.html',flush=True)
 if not full:return root
 k_choice=['solver','learned','consensus'].index(choice)
 dst=work/'candidate.raw'
 count=(TOTAL+TILE-1)//TILE;peak=0.
 with open(dst,'wb') as file:
  for k in range(count):
   delta=compute(k)[k_choice]
   start=k*TILE;captured=mix[start:start+len(delta)]
   y=captured+delta[:,None]
   if not np.isfinite(y).all():raise ValueError('非有限值')
   y.astype('<f4').tofile(file);peak=max(peak,float(abs(y).max()))
   if k%8==0:print('全曲',k+1,'/',count,flush=True)
 assert dst.stat().st_size==TOTAL*8
 master=work/('Baxian_R2_'+choice+'.flac')
 # A constant safety trim only. Measure the encoded result and 192k AAC round trip.
 trim=min(0.,-2.2-20*np.log10(peak))
 for _ in range(3):
  ff('-f','f32le','-ar',SR,'-ac',2,'-i',dst,'-af',f'volume={trim:.6f}dB','-c:a','flac','-sample_fmt','s32','-bits_per_raw_sample','24',master)
  m=meter(master);aac=work/'aac_check.m4a'
  ff('-i',master,'-c:a','aac','-b:a','192k',aac)
  d=meter(aac)
  risk=max(m['dBTP']+2.,d['dBTP']+1.)
  if risk<=0:break
  trim-=risk+.16
 else:raise ValueError('真峰值未通过')
 probe=json.loads(sp.check_output(['ffprobe','-v','error','-select_streams','a','-show_streams','-of','json',str(master)]))['streams'][0]
 assert (int(probe['sample_rate']),int(probe['channels']),int(probe['duration_ts']),int(probe['bits_per_raw_sample']))==(SR,2,TOTAL,24)
 result[choice]=dict(flac=m,AAC192=d,trim_dB=trim,hash=sha(master),samples_per_channel=TOTAL)
 publish(master,root/master.name)
 report()
 print(root/master.name,result[choice],flush=True)
 return root
