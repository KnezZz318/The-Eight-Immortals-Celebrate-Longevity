"""Recording-specific declipper. Original live audio only, no pretrained voice prior."""
import os, time, math, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
SR=44100
WIN=3072
def banks(mid, spans, threshold=.023):
 # Entire 10 second blocks are held out. Never train on the listening examples.
 bins=[[],[]]; occ=[[],[]]
 for second in range(0,len(mid)//SR-1,10):
  x=mid[second*SR:min((second+10)*SR,len(mid))]
  if len(x)<SR:continue
  y=np.lib.stride_tricks.sliding_window_view(x,WIN)[::WIN//3]
  center=second+(np.arange(len(y))*int(WIN//3)+WIN/2)/SR
  hit=((y>=.695)|(y<=-.535)).mean(1)
  ok=(hit<threshold)&(np.std(y,axis=1)>.044)&(center>2.55)&(center<1025)
  for p,q in spans:ok&=~((center>p-.5)&(center<q+.5))
  val=int(second//10%5==2)
  if ok.any():bins[val].append(y[ok].copy());occ[val].extend(hit[ok])
 if any(not z for z in bins):raise ValueError('Too few independent windows. Check P15 input gain and timebase.')
 return [np.concatenate(z) for z in bins]

def simulate(x):
 # Add known, asymmetric extra clipping to relatively intact material.
 # The target is this excerpt BEFORE the extra processing, not an undamaged master.
 b=x.size(0)
 def u(lo,hi):return torch.empty((b,1),device=x.device).uniform_(lo,hi)
 x=x-x.mean(-1,keepdim=True)
 x=torch.where(u(0,1)<.5,x,-x)
 x=x/x.square().mean(1,keepdim=True).clamp_min(1e-7).sqrt()*u(.31,.76)
 x=x.clamp(-2.1,2.4)
 pos=u(.706,.759); neg=u(.543,.601);knee=u(.001,.092)
 y=x
 for sign,top in ((1,pos),(-1,neg)):
  excess=(sign*y-(top-knee)).clamp_min(0)
  y=y+sign*(knee*torch.tanh(excess/knee)-excess)
 # Slight smearing and ringing near the rails. This is an approximation, not an AAC emulator.
 wav=F.avg_pool1d(y[:,None,:],5,stride=1,padding=2).squeeze(1)
 y=y+(wav-y)*u(-.22,.50)+torch.randn_like(y)*u(.0004,.015)
 return y,x,pos-.033,neg-.029

class Residual(nn.Module):
 def __init__(self, k, d):
  super().__init__()
  self.c=nn.Conv1d(k,k,5,dilation=d,padding=2*d)
  self.b=nn.Conv1d(k,k,1)
 def forward(self,x):return x+.45*self.b(F.silu(self.c(x)))
class Repair(nn.Module):
 def __init__(self,k=48):
  super().__init__()
  self.core=nn.Sequential(nn.Conv1d(12,k,7,padding=3),*[Residual(k,i) for i in [1,2,4,8,16,32,64,1]],nn.Conv1d(k,4,7,padding=3))
  nn.init.constant_(self.core[-1].bias,-1.9)
 def forward(self,x,p=.70,n=.54):
  length=x.shape[-1]; B=x.shape[0]
  plus=((x-p+.035)/.065).clamp(0,1)
  minus=((-x-n+.035)/.065).clamp(0,1)
  inp=torch.stack([x,plus,minus],1)
  z=self.core(inp.reshape(B,3,-1,4).transpose(-1,-2).reshape(B,12,-1))
  delta=F.softplus(z.transpose(1,2).reshape(B,length).float()).clamp(max=1.35)
  return x+(plus-minus)*delta

def scores(pred,src,target):
 err=(pred-target).square().mean(-1)
 base=(src-target).square().mean(-1)
 return 10*torch.log10((base+1e-10)/(err+1e-10))
def spec(x,n):
 win=torch.hann_window(n,device=x.device)
 return torch.stft(x,n,n//4,window=win,center=False,normalized=True,return_complex=True).abs()
def train(banks,root,device='cuda',steps=3500,seed=23,bs=32):
 t0=time.monotonic()
 root=Path(root);root.mkdir(exist_ok=True,parents=True)
 tag=f'net_{seed}_{steps}_{bs}'
 ready=root/(tag+'.pt');progress=root/(tag+'.partial')
 net=Repair().to(device)
 if ready.exists():
  ck=torch.load(ready,map_location=device,weights_only=True)
  net.load_state_dict(ck['best'])
  print('loaded',ready.name,ck['log'][-1],flush=True)
  return net.eval(),ck['log']
 X,V=[torch.from_numpy(a).to(device) for a in banks]
 torch.manual_seed(18801)
 with torch.no_grad():
  val=simulate(V[torch.randint(len(V),(128,),device=device)])
 torch.manual_seed(seed)
 net=Repair().to(device)
 opt=torch.optim.AdamW(net.parameters(),lr=.0018,weight_decay=.0002)
 use_bf=(device=='cuda' and torch.cuda.is_bf16_supported())
 begin=0;best=None;bestscore=-100;log=[]
 if progress.exists():
  ck=torch.load(progress,map_location=device,weights_only=True)
  net.load_state_dict(ck['net']);opt.load_state_dict(ck['opt'])
  begin,best,bestscore,log=[ck[k] for k in ('step','best','bestscore','log')]
  torch.manual_seed(seed+begin)
 def write(path,obj):
  temp=path.with_suffix('.writing');torch.save(obj,temp);os.replace(temp,path)
 for i in range(begin,steps):
  lr=.00016+.00154*(.5+.5*math.cos(math.pi*i/steps))
  opt.param_groups[0]['lr']=lr
  batch=X[torch.randint(len(X),(bs,),device=device)]
  y,x,p,n=simulate(batch)
  opt.zero_grad(set_to_none=True)
  with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=use_bf):
   pred=net(y,p,n)
  delta=(pred-x)[:,64:-64]
  loss=delta.abs().mean()+.54*delta.square().mean()
  k=(256,512,1024)[i%3]
  loss+=.24*((spec(pred,k)+1e-5).sqrt()-(spec(x,k)+1e-5).sqrt()).abs().mean()
  loss.backward()
  nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
  opt.step()
  if i+1 in (1,steps) or (i+1)%250==0:
   with torch.no_grad():
    vy,vx,p,n=val
    yp=net(vy,p,n)
    db=scores(yp,vy,vx)
    metric=float(db.median())
    if metric>bestscore:
     bestscore=metric; best={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    log.append(dict(step=i+1,val_median_db=round(metric,3),val_p10_db=round(float(db.quantile(.10)),3),best_db=round(bestscore,3),seconds=round(time.monotonic()-t0,1)))
    print('seed',seed,log[-1],flush=True)
    if (i+1)%250==0:
     write(progress,dict(step=i+1,net=net.state_dict(),opt=opt.state_dict(),best=best,bestscore=bestscore,log=log))
 if best is None:raise RuntimeError('No valid neural result')
 write(ready,dict(best=best,log=log))
 if progress.exists():progress.unlink()
 net.load_state_dict(best)
 return net.eval(),log

@torch.inference_mode()
def predict(net,x,device,shifts=(0,1,2,3)):
 # Context overlap exceeds the convolution receptive field, preserving sample alignment.
 out=[]
 for shift in shifts:
  pad=1536; stride=8192
  ext=np.pad(x,(pad+shift,pad+stride),mode='reflect').astype('f')
  frames=np.lib.stride_tricks.sliding_window_view(ext,stride+pad*2)[::stride]
  res=[]
  for k in range(0,len(frames),16):
   a=torch.as_tensor(frames[k:k+16].copy(),device=device)
   res.append(net(a)[:,pad:-pad].cpu().numpy().ravel())
  out.append(np.concatenate(res)[shift:shift+len(x)])
 return np.mean(out,axis=0).astype('f')
