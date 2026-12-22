from pathlib import Path
import subprocess as sp, re, json, hashlib, sys
from collections import Counter
d=Path(__file__).resolve().parent
dest=d.parent
root=dest.parent
g=root/'Gemini_校勘与画面'
video=g/'画面/八仙庆寿 · 无字画面母版_C2幕布修复.mp4'
audio=root/'听校修订/八仙庆寿 · 过门听校版.flac'
captions=[g/('字幕/八仙庆寿 · '+font+'.ass') for font in ['行楷','汇文明朝']]
old=root/'进场提示版/八仙庆寿 · 双字幕无损音轨.mkv'
fonts=[Path('C:/Windows/Fonts/STXINGKA.TTF'),Path('C:/Users/Lenovo/AppData/Local/Microsoft/Windows/Fonts/Huiwen-minchonew.otf')]
ch=root/'齐唱精修/工程/chapters.txt'
movie=dest/'八仙庆寿 · C2画面与新音轨.mkv'
sample=dest/'先看这一段 · C2字幕与声音.mp4'
def run(cmd):
 p=sp.run(list(map(str,cmd)),capture_output=True,cwd=d)
 if p.returncode: raise RuntimeError(p.stderr.decode('utf8','replace')[-1200:])
 return p.stdout
def ff(*args):
 return run(['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-xerror',*args])
def probe(p):
 return json.loads(run(['ffprobe','-v','error','-show_streams','-show_chapters','-show_format','-of','json',p]))
def events(s):
 return [line.split(',',9) for line in s.splitlines() if line.startswith('Dialogue:')]
def plain(line):
 return re.sub(r'\{[^}]*\}','',line)
def time(t):
 h,m,s=t.split(':')
 return int(h)*3600+int(m)*60+float(s)
def check():
 rows=[events(p.read_text(encoding='utf-8-sig')) for p in captions]
 for q in rows:
  assert len(q)==272 and all(0<=time(l[1])<time(l[2])<=1028.04 for l in q)
  v=''.join(l[9] for l in q)
  for key,num in [('领唱',14),('（合）',42),('〔卧牛〕',1),('〔过门〕',39),('真有这千年的灵芝',1),('诸事你们',1),('更有这千年的灵芝',0),('都是你们',0)]:
   assert v.count(key)==num,(key,v.count(key))
  assert all(r'\i0' in l[9] for l in q if '（合）' in l[9])
  tunes=[l for l in q if l[3]=='Tune' and r'\p1' not in l[9]]
  names=re.findall(r'^title=(.*)$',ch.read_text(encoding='utf-8-sig'),flags=re.M)[2:]
  assert [plain(l[9]) for l in tunes]==names,([plain(l[9]) for l in tunes],names)
 assert [[l[1],l[2],l[3],plain(l[9])] for l in rows[0]]==[[l[1],l[2],l[3],plain(l[9])] for l in rows[1]]
 print('PASS input ASS',len(rows[0]),len(tunes),flush=True)
def mux():
 check()
 args=['-n','-i',video,'-i',audio,'-i',captions[0],'-i',captions[1],'-f','ffmetadata','-i',ch,'-map','0:v:0','-map','1:a:0','-map','2:s:0','-map','3:s:0','-map_metadata','-1','-map_chapters','4','-c','copy','-metadata','title=八仙庆寿 · 单弦群曲','-metadata:s:v:0','title=原舞台 · C2 幕布修复','-metadata:s:a:0','title=过门听校版 · 24 位 FLAC','-metadata:s:a:0','language=zho','-disposition:v:0','default','-disposition:a:0','default']
 for i,name in enumerate(['华文行楷','汇文明朝']):
  args.extend([f'-metadata:s:s:{i}',f'title={name} · 曲牌、领合与进场',f'-metadata:s:s:{i}','language=zho',f'-disposition:s:{i}','default' if i==0 else '0'])
 for i,font in enumerate(fonts):
  args.extend(['-attach',font,f'-metadata:s:t:{i}','filename='+font.name,f'-metadata:s:t:{i}','mimetype='+['application/x-truetype-font','application/vnd.ms-opentype'][i]])
 ff(*args,movie)
 print('muxed',movie.stat().st_size,flush=True)
if __name__=='__main__':mux()
