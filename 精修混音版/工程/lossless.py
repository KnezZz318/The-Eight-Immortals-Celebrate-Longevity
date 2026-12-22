"""Optional video with the exact mastered stereo PCM and no additional audio coding."""
from master import *
from qc import vh,streams
import hashlib
full=root/'八仙庆寿 · 无损音轨.mkv'
def pcmhash(path):
 return sp.check_output(['ffmpeg','-v','error','-nostdin','-xerror','-i',str(path),'-map','0:a:0','-c:a','pcm_s24le','-f','hash','-hash','sha256','-']).decode().strip()
def start():
 print('READY mux',flush=True)
 run('-i',picture,'-i',master,'-map','0:v:0','-map','1:a:0','-c','copy','-metadata','title=八仙庆寿 · 单弦群曲','-metadata:s:a:0','title=精修混音 · 24 位 FLAC','-metadata:s:a:0','language=zho',full)
 info=streams(full)
 assert info[0]['codec_name']=='h264' and info[1]['codec_name']=='flac'
 assert info[1]['bits_per_raw_sample']=='24'
 assert all(float(s['start_time'])==0 for s in info)
 print(info,flush=True)
 dur=float(sp.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(full)]))
 assert abs(dur-1028.04)<.001
 vhash=vh(full);assert vhash==json.loads((d/'qc.json').read_text(encoding='utf8'))['video_payload']
 hash1=pcmhash(master)
 hash2=pcmhash(full);assert hash1==hash2
 print('duration',dur,'PCM',hash1,'picture',vhash,flush=True)
 (d/'lossless_check.json').write_text(json.dumps(dict(streams=info,picture=vhash,pcm24=hash1,duration=dur),indent=2),encoding='utf8')
 print('DONE')
if __name__=='__main__':start()
