from pathlib import Path
import base64, json, re
here=Path(__file__).resolve().parent
out=here.parent
def text(f):return f.read_text(encoding='utf8')
def b64(f):return base64.b64encode(f.read_bytes()).decode('ascii')
page=text(here/'hall.template.html')
room=here/'room'
meta=text(room/'params.json')
tracks=list(json.loads(meta)['seats'])+['old','dry']
pack='\n'.join('<script type="application/octet-stream" id="sound-'+s+'">'+b64(room/(s+'.wav'))+'</script>' for s in tracks)
lib=text(out/'资源'/'three.min.js')
license_info=text(out/'资源'/'three.LICENSE.txt')
lib=re.sub(r'</script',r'<\\/script',lib,flags=re.I)
page=page.replace('/*THREE_LIB*/','/*\n'+license_info+'\n*/\n'+lib+'\n').replace('/*ROOM_META*/',meta)
page=page.replace('/*SCENE_JS*/',text(here/'hall.js')+'\n'+text(here/'stage.js')).replace('/*PLAYER_JS*/',text(here/'play.js'))
page=page.replace('__VIDEO__',b64(next(out.glob('04*.mp4')))).replace('<!--SOUND_DATA-->',pack)
fb=here/'seat.jpg'
if fb.exists():page=page.replace('__FALLBACK__','data:image/jpeg;base64,'+b64(fb))
dst=out/'02 八仙庆寿 · 三维礼堂换座试听.html'
dst.write_text(page,encoding='utf8')
print(dst.name,dst.stat().st_size)
