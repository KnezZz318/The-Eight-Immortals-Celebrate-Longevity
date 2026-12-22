from grade import *
from titles import ass
master=root/'八仙庆寿 · 齐唱修订.flac'
mp4=root/'八仙庆寿 · 曲牌字幕版.mp4'
mkv=root/'八仙庆寿 · 可选字幕无损音轨.mkv'
clip=root/'先看这一段 · 齐唱与卧牛.mp4'
vopts=['-c:v','h264_nvenc','-preset','p5','-rc','vbr','-cq','17','-b:v','0','-g','75','-bf','3','-spatial-aq','1','-aq-strength','6','-color_range','tv','-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709','-pix_fmt','yuv420p']
def run(cmd):
 print('READY render',flush=True)
 with (d/'render.log').open('wb') as log:
  p=sp.Popen(['ffmpeg','-y','-nostdin','-hide_banner','-nostats','-stats_period','8','-progress','pipe:1',*map(str,cmd)],cwd=d,stdout=sp.PIPE,stderr=log)
  for line in p.stdout:
   if line.startswith(b'frame=') or line.startswith(b'speed='):print(line.decode().strip(),end=' ',flush=True)
  if p.wait():
   print((d/'render.log').read_text(encoding='utf8',errors='replace')[-1750:]);raise RuntimeError(p.returncode)
 print('DONE',flush=True)
if __name__=='__main__':
 cmd=['-threads','5','-i',picture,'-i',master,'-i',ass,'-f','ffmetadata','-i','chapters.txt',
      '-filter_complex_threads','5','-filter_complex','[0:v]'+vf()+',split=2[plain][copy];[copy]ass=render.ass[burn]',
      '-map','[burn]','-map','1:a:0','-map_metadata','3','-map_chapters','3',*vopts,
      '-c:a','aac','-b:a','320k','-metadata:s:a:0','language=zho','-movflags','+faststart',mp4,
      '-map','[plain]','-map','1:a:0','-map','2:s:0','-map_metadata','3','-map_chapters','3',*vopts,'-c:a','copy','-c:s','copy',
      '-metadata:s:a:0','language=zho','-metadata:s:a:0','title=齐唱修订 · 24 位 FLAC','-metadata:s:s:0','language=zho','-metadata:s:s:0','title=曲牌、唱词与过门','-disposition:s:0','default',mkv]
 run(cmd)
