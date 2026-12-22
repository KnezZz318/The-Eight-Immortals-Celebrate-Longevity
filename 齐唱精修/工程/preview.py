from render import *
from pathlib import Path
import json
# Use the actual mastered level. No normalization or added effects on the preview.
pairs=[(60.,76.),(423.,445.8),(692.,705.6),(991.,1028.04)]
def build():
 print('READY preview',flush=True)
 args=['ffmpeg','-v','error','-nostdin','-y'];filters=[];ids=''
 for i,(t,b) in enumerate(pairs):
  u=round(b-t,3)
  args+=['-ss',str(t),'-t',str(u),'-threads','2','-i',str(mp4),'-ss',str(t),'-t',str(u),'-i',str(master)]
  filters.append(f'[{2*i}:v:0]trim=end_frame={round(u*25)},setpts=PTS-STARTPTS,fade=t=in:d=0.16,fade=t=out:st={u-.20:.2f}:d=0.20[v{i}]')
  filters.append(f'[{2*i+1}:a:0]atrim=end_sample={round(u*44100)},asetpts=PTS-STARTPTS,afade=t=in:d=0.10,afade=t=out:st={u-.18:.2f}:d=.18[a{i}]'.replace('d=.18','d=0.18'))
  ids+=f'[v{i}][a{i}]'
 filters.append(ids+f'concat=n={len(pairs)}:v=1:a=1[pre][ao];[pre]scale=960:720:flags=lanczos[vo]')
 options=vopts.copy()
 options[options.index('-cq')+1]='21'
 args+=['-filter_complex_threads','4','-filter_complex',';'.join(filters),'-map','[vo]','-map','[ao]','-map_chapters','-1','-map_metadata','-1',*options,'-c:a','aac','-b:a','288k','-movflags','+faststart',str(clip)]
 sp.run(args,check=True)
 r=json.loads(sp.check_output(['ffprobe','-v','error','-show_entries','stream=codec_name,nb_frames,duration:format=duration','-of','json',str(clip)]))
 assert len(r['streams'])==2 and abs(float(r['format']['duration'])-sum(b-t for t,b in pairs))<.002
 print(r,flush=True)
 assert abs(float(r['streams'][0]['duration'])-sum(b-t for t,b in pairs))<.002
 sp.run(['ffmpeg','-v','error','-xerror','-nostdin','-i',str(clip),'-f','null','-'],check=True)
 for t in [6,22,41,53,63,76]:
  sp.run(['ffmpeg','-v','error','-y','-nostdin','-ss',str(t),'-i',str(clip),'-frames:v','1','-vf','scale=704:528:in_color_matrix=bt709:out_color_matrix=bt601','-update','1',str(d/('frame'+str(t)+'.png'))],check=True)
 print('DONE',flush=True)
if __name__=='__main__':build()
