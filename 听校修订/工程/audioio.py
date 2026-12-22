from pathlib import Path
import subprocess as sp,re,json,numpy as np
root=Path(__file__).resolve().parents[2]
d=root/'听校修订'
g=root/'Gemini_交接/听校'
sr=44100
source=root/'八仙庆寿 高质版/176699367-1-160.mp4'
master=root/'进场提示版/八仙庆寿 · 弦声版.flac'
fmt=['-f','f32le','-ar','44100','-ac','2']
def ff(*cmd,data=None):
 return sp.run(['ffmpeg','-nostdin','-hide_banner','-nostats',*map(str,cmd)],input=data,capture_output=True,check=True)
def decode(p,start=0,end=None):
 cmd=[] if not start else ['-ss',str(start)]
 t=[] if end is None else ['-t',str(end-start)]
 return np.frombuffer(ff('-v','error',*cmd,'-i',p,*t,'-map','0:a:0',*fmt,'-').stdout,'<f4').reshape(-1,2)
def measure(x):
 cmd=('-i',x) if isinstance(x,Path) else (*fmt,'-i','-')
 raw=None if isinstance(x,Path) else np.asarray(x,'<f4').tobytes()
 s=ff(*cmd,'-vn','-af','ebur128=peak=true:framelog=verbose','-f','null','-',data=raw).stderr.decode('utf8','replace').split('Summary:')[-1]
 return [float(re.search(p+r'\s*([.+0-9-]+)',s).group(1)) for p in ('I:','Peak:')]
def write(p,x,amp=0):
 ff('-v','error','-y',*fmt,'-i','-','-af',f'volume={amp:.6f}dB:precision=double','-c:a','flac','-sample_fmt','s32','-bits_per_raw_sample','24',p,data=np.asarray(x,'<f4').tobytes())
def excerpt(p,t=759,u=774):
 x=decode(p,t,u); assert len(x)==(u-t)*sr
 return x
def audition(target,x,lufs=-16):
 v,pk=measure(x)
 gain=min(lufs-v,-1.5-pk)
 write(target,x,gain)
 v2,pk2=measure(target)
 assert abs(v2-lufs)<.16 and pk2< -1.4
 return (v,pk,round(gain,2),v2,pk2)
if __name__=='__main__':
 lines=['# 12:45 听校','', '两个文件均取全片 12:39.00–12:54.00，片内 00:06 对应 12:45。只加恒定增益便于听辨，未修复该段。原声及当前成片均保留。','', '| 文件 | 源响度 LUFS | 源真峰 dBTP | 固定增益 dB | 复测 LUFS | 复测 dBTP |','|---|---:|---:|---:|---:|---:|']
 for p,tag in [(source,'A_原始P15.flac'),(master,'B_进场版.flac')]:
  vals=audition(g/tag,excerpt(p))
  print(tag,vals)
  lines.append('| '+' | '.join([tag,*map(str,vals)])+' |')
 lines.extend(['','原字幕在片内 00:05.28–00:07.88 标为过门，约 00:07.96 接齐唱。请以实际起音校订。只记时间与听感，声音交 Codex 处理。'])
 (g/'听校说明.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
