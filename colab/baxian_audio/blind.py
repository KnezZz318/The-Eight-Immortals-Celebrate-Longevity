"""Build a self-contained listening page from level-matched stereo excerpts."""

import base64
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave

import numpy as np


SR = 44100


def _overview(a):
    # The same reference envelope stays on screen for every choice, including blind trials.
    n = len(a)
    idx = np.linspace(0, n, min(560, n) + 1, dtype=int)
    peaks = np.maximum.reduceat(np.abs(a).max(axis=1), idx[:-1])
    return np.rint(100 * (peaks / max(1e-8, float(peaks.max()))) ** 0.70).astype(int).tolist()


def _encode(path, x, scale, ffmpeg):
    # Do not touch the incoming arrays. All choices use the same safety gain and fades.
    y = np.multiply(x, scale, dtype=np.float32)
    k = min(len(x) // 2, int(0.007 * SR))
    if k:
        fade = np.sin(np.linspace(0, np.pi / 2, k))[:, None] ** 2
        y[:k] *= fade
        y[-k:] *= fade[::-1]
    raw = np.rint(y, out=y).clip(-32768, 32767, out=y).astype("<i2").tobytes()
    if ffmpeg:
        # A seekable output gives browsers FLAC with a complete STREAMINFO header.
        subprocess.run(
            [ffmpeg, "-v", "error", "-nostdin", "-y", "-f", "s16le", "-ar", str(SR),
             "-ac", "2", "-i", "pipe:0", "-c:a", "flac", "-compression_level", "5",
             "-map_metadata", "-1", "-f", "flac", str(path)],
            input=raw, check=True,
        )
    else:
        with wave.open(str(path), "wb") as w:
            w.setparams((2, 2, SR, 0, "NONE", "not compressed"))
            w.writeframes(raw)


def build(outpath, clips, labels):
    """Write standalone UTF-8 HTML. Each version must be (samples, 2) at 44.1 kHz.

    Titles, notes and labels are displayed as text. Blind mode shuffles independently
    per excerpt. Its picks live in the browser tab only.
    """
    labels = [str(x) for x in labels]
    if not clips or not 3 <= len(labels) <= 6:
        raise ValueError("请提供至少一个选段和 3 至 6 个版本名。")
    path = Path(outpath)
    path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    catalog = []
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        doc = Path(tmp) / "listen.html"
        track = Path(tmp) / ("listen.flac" if ffmpeg else "listen.wav")
        with doc.open("wb") as f:
            f.write(_HEAD.encode())
            for i, clip in enumerate(clips):
                versions = clip["versions"]
                start = float(clip["start"])
                if len(versions) != len(labels) or not math.isfinite(start) or start < 0:
                    raise ValueError(f"第 {i+1} 段的版本数或起始时间有误。")
                n = len(versions[0])
                peak = 1.0
                for x in versions:
                    if n < 2 or x.shape != (n, 2) or not np.isfinite(x).all():
                        raise ValueError(f"第 {i+1} 段须为等长、无非有限值的双声道音频。")
                    peak = max(peak, float(x.max()), -float(x.min()))
                catalog.append(dict(title=str(clip["title"]), start=start, note=str(clip.get("note", "")),
                                    duration=n / SR, peaks=_overview(versions[0])))
                for j, x in enumerate(versions):
                    _encode(track, x, 32768.0 / peak, ffmpeg)
                    f.write(f'<script type="application/octet-stream" id="a{i}-{j}">'.encode())
                    with track.open("rb") as source:
                        while chunk := source.read(3 * 65536):
                            f.write(base64.b64encode(chunk))
                    f.write(b"</script>\n")
            data = json.dumps(dict(clips=catalog, labels=labels), ensure_ascii=False, separators=(",", ":"))
            f.write(b'<script type="application/json" id="catalog">')
            f.write(data.replace("<", r"\u003c").encode())
            f.write(b"</script>\n")
            f.write(_PLAYER.encode())
        doc.replace(path)
    return path


_HEAD = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light">
<title>八仙庆寿 · 等响听校</title>
<style>
:root{--ink:#1d342f;--muted:#656a61;--paper:#f6f3eb;--line:#d9d8ce;--red:#a33827;--gold:#f6c57e;--serif:"Songti SC","STSong","Noto Serif SC","SimSun",serif}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:var(--paper);font:15px/1.6 "PingFang SC","Microsoft YaHei",system-ui,sans-serif}
button,input{font:inherit;color:inherit;cursor:pointer}button{background:none;border:0;padding:0}button:focus-visible,input:focus-visible{outline:3px solid #d78542;outline-offset:4px}
button,input{-webkit-tap-highlight-color:transparent}button{transition:background-color .16s,border-color .16s}button:hover{border-color:#95998c}
.wrap{width:min(1140px,92%);margin:auto}.row,header,.tools,.nav,.transport,.times,.cap,.brand,.opt,.actions{display:flex;align-items:center;gap:12px}
header,.times,.cap,.transport,footer{justify-content:space-between}
header{padding:36px 0 26px;border-bottom:1px solid var(--line)}.seal{width:46px;height:53px;flex:none}
h1,h2,h3,p{margin:0}h1,h2{font-family:var(--serif);letter-spacing:.06em;line-height:1.3}
h1{font-size:35px}h2{font-size:clamp(23px,2.5vw,31px);overflow-wrap:anywhere}
.eyebrow,.mini,.nav,.hint,footer{font-size:13px;color:var(--muted)}.eyebrow{letter-spacing:.16em}.mini,.digits,time,kbd{font-family:Consolas,"SFMono-Regular",monospace;font-variant-numeric:tabular-nums}
.nav,.tools{flex-wrap:wrap}.toggle{border:1px solid #c5c7bc;border-radius:40px;padding:8px 16px;font-weight:600;font-size:14px}
.toggle[aria-pressed=true]{background:var(--red);color:white;border-color:var(--red)}.toggle:before{content:"";display:inline-block;width:8px;height:8px;border-radius:100%;background:#95998c;margin-right:7px;vertical-align:2px}
.toggle[aria-pressed=true]:before{background:#ffdb95}
main{display:grid;grid-template-columns:minmax(235px,26%) minmax(0,1fr);gap:32px;margin:30px 0}
aside{min-width:0;grid-column:1;grid-row:1}article{min-width:0;grid-column:2;grid-row:1}
.cap{margin:0 0 14px}.cap h3{font-size:16px;letter-spacing:.08em}.count{color:var(--red);font-size:13px;letter-spacing:.03em}
#list{overflow:auto;max-height:clamp(420px,65vh,740px);scrollbar-width:thin;border-top:1px solid var(--line)}
.opt{width:100%;text-align:left;gap:15px;padding:15px 10px;border-bottom:1px solid var(--line);border-left:3px solid transparent}
.opt:hover{background:#edece4}.opt[aria-current=true]{border-left-color:var(--red);background:#eee8dc}.opt[aria-current=true] b{color:var(--red)}
.opt b{font:16px/1.3 var(--serif);font-weight:bold;overflow-wrap:anywhere}.meta{display:block;font-size:12px;color:var(--muted);margin-top:3px}.pin{color:var(--red);margin-left:auto;flex:none;font:14px Consolas,monospace}
.deck{background:linear-gradient(128deg,#203e38,#152e2a);border-radius:18px;padding:28px 32px 24px;color:#fffaf0;box-shadow:0 9px 22px #112c2012}
.deck .cap{margin:0 0 10px;color:#c8d8c9;font-size:13px}.deck .cap .digits{color:var(--gold);letter-spacing:.1em}
#note{margin-top:9px;min-height:24px;color:#c9d8d0;font-size:14px;overflow-wrap:anywhere}
.track{position:relative;margin:18px 0 6px;height:103px}canvas,#seek{display:block;width:100%;height:100%}
#seek{position:absolute;inset:0;padding:0;margin:0;opacity:0}.track:focus-within{outline:1px dashed var(--gold);outline-offset:6px}
.times{font-size:13px;color:#c3d4cb}.times .digits{color:var(--gold);font-size:20px;margin-left:7px}
.transport{border-top:1px solid #ffffff26;margin-top:18px;padding-top:17px}
.transport button{display:inline-flex;align-items:center;justify-content:center}.icon{width:34px;height:34px;border-radius:50%}.icon:hover{background:#ffffff1b}
svg{width:20px;height:20px;fill:none;stroke:currentColor;stroke-linecap:round;stroke-linejoin:round;stroke-width:1.75}
#play{width:48px;height:48px;border-radius:50%;color:var(--ink);background:var(--gold)}#play:hover{background:#ffda9d}
#play svg{width:23px;height:23px;fill:currentColor;stroke:none}
#loop{font-size:13px;gap:6px;border-radius:25px;padding:6px 12px;color:#e2e6df;border:1px solid #ffffff38}
#loop[aria-pressed=true]{color:var(--gold);border-color:#f6c57e80;background:#ffd39a0b}
.volume{gap:7px}.volume input{width:94px;accent-color:var(--gold)}.volume svg{width:17px}
.versions{margin:26px 0 16px}.versions .cap{flex-wrap:wrap}.actions{gap:14px}.action{color:var(--red);font-size:14px}
.action:hover{text-decoration:underline}#grid{display:grid;grid-template-columns:repeat(var(--cols),minmax(0,1fr));gap:10px}
.choice{position:relative;display:flex;gap:12px;align-items:center;background:#fffdf8;border:1px solid #d4d5c9;border-radius:12px;padding:16px 12px;text-align:left;min-height:76px;font-size:14px;line-height:1.5;overflow-wrap:anywhere}
.choice[aria-pressed=true]{box-shadow:inset 0 0 0 1px var(--red);background:#faeae0;color:#872918;border-color:var(--red)}
.letter{font:24px Georgia,serif;border-right:1px solid #d4d5c9;padding-right:12px}
.choice strong{font-weight:600}.choice small{display:block;color:var(--muted);font-size:11px;margin-bottom:2px}
.choice.picked:after{content:"★";position:absolute;right:5px;top:1px;color:var(--red);font-size:12px}
.hint{margin-top:13px;min-height:1.6em}#status{color:#902b1a;font-size:14px;margin:12px 0;overflow-wrap:anywhere}
footer{display:flex;flex-wrap:wrap;gap:10px 24px;border-top:1px solid var(--line);padding:18px 0 35px}
kbd{display:inline-block;padding:0 5px;border-radius:4px;background:#eae7de;color:var(--ink);font-size:12px}
@media(max-width:940px){main{gap:20px}.deck{padding:23px}.choice{gap:8px;padding:13px 10px}.letter{padding-right:8px}.volume input{width:72px}.tools{gap:7px}}
@media(max-width:790px){main{display:flex;flex-direction:column;gap:16px;margin-top:20px}aside{order:2}#list{max-height:none}header{padding:20px 0 16px}.seal{width:35px;height:43px}h1{font-size:28px}.nav .hint{display:none}footer .keys{display:none}}
@media(max-width:560px){.deck{padding:19px 16px}.track{height:75px}.transport,.tools{gap:5px}.volume{display:none}.eyebrow{font-size:11px}.toggle{font-size:13px;padding:7px 12px}.nav{gap:6px}.choice{min-height:63px}.letter{font-size:21px}#grid{grid-template-columns:repeat(2,minmax(0,1fr))}.times .digits{font-size:17px}.versions .cap{gap:7px}.cap h3{font-size:15px}.hint{font-size:12px}}
</style></head><body>
<div class="wrap">
<header><div class="brand">
<svg class="seal" viewBox="0 0 46 53" aria-hidden="true"><rect width="46" height="53" rx="5" fill="#a33827" stroke="none"/><g stroke="#fff1d9" stroke-width="1.4"><path d="M11 17 Q23 21 35 17 M11 33 Q23 29 35 33 M17 8 V44 M23 7 V45 M29 8 V44"/></g></svg>
<div><div class="eyebrow">单弦群曲 · 等响听校</div><h1>八仙庆寿</h1></div></div>
<div class="nav"><span id="mode" class="hint">显示版本名</span><button type="button" id="blind" class="toggle" aria-pressed="false">开启盲听</button></div>
</header>
<main>
<article>
<section class="deck" aria-label="选段播放器">
<div class="cap"><span id="ordinal" class="digits"></span><span id="state" role="status"></span></div>
<h2 id="title"></h2><p id="note"></p>
<div class="track"><canvas id="wave" aria-hidden="true"></canvas><input id="seek" type="range" min="0" max="1" value="0" step="0.001" aria-label="选段播放位置"></div>
<div class="times"><span>原片<time id="time" class="digits"></time></span><time id="span"></time></div>
<div class="transport">
<div class="tools">
<button id="prev" class="icon" title="上一段（↑）" aria-label="上一段"><svg viewBox="0 0 24 24"><path d="M5 5v14m14-14L9 12l10 7Z"/></svg></button>
<button id="play" title="播放或暂停（空格）" aria-label="播放"><svg viewBox="0 0 24 24"><path id="glyph" d="M6 3L21 12L6 21Z"/></svg></button>
<button id="next" class="icon" title="下一段（↓）" aria-label="下一段"><svg viewBox="0 0 24 24"><path d="M19 5v14M5 5l10 7L5 19Z"/></svg></button>
<button id="home" class="icon" title="从头播放（R）" aria-label="从头播放"><svg viewBox="0 0 24 24"><path d="M3 10a9 9 0 1 1 1 7M3 4v6h6"/></svg></button>
</div>
<button id="loop" aria-pressed="true" title="循环本段（L）"><svg viewBox="0 0 24 24"><path d="m16 2 4 4-4 4M4 12V9q0-3 3-3h13M8 22l-4-4 4-4m12-2v3q0 3-3 3H4"/></svg>循环</button>
<label class="row volume"><svg viewBox="0 0 24 24"><path d="M3 9h4l5-4v14l-5-4H3ZM16 8q4 4 0 8M19 4q7 8 0 16"/></svg><input id="volume" aria-label="音量" type="range" min="0" max="1" step=".01" value=".75"></label>
</div></section>
<div id="status" role="alert" hidden></div>
<section class="versions"><div class="cap"><h3>切换版本</h3><div class="actions">
<button class="action" id="reset" hidden>恢复原序</button><button class="action" id="pick">☆ 标记首选</button></div></div>
<div id="grid"></div><p class="hint" id="help"></p></section>
</article>
<aside><div class="cap"><h3>听校选段</h3><span id="count" class="count"></span></div><div id="list"></div></aside>
</main>
<footer><span class="keys"><kbd>空格</kbd> 播放 / 暂停　<kbd id="numbers"></kbd> 切换版本　<kbd>← →</kbd> 移动 1 秒　<kbd>↑ ↓</kbd> 换段　<kbd>L</kbd> 循环　<kbd>B</kbd> 盲听</span>
<span>离线播放 · 44.1 kHz / 16 bit · 立体声</span></footer>
</div>
<noscript>请在支持 JavaScript 和 Web Audio 的浏览器中打开。</noscript>
"""


_PLAYER = r"""<script>
'use strict';
const $=id=>document.getElementById(id);
const {clips,labels}=JSON.parse($('catalog').textContent);
const identity=()=>labels.map((_,i)=>i);
const letter=i=>String.fromCharCode(65+i), pad=n=>String(n).padStart(2,'0');
function fmt(t,detail=true){
  const n=Math.round(t*100);
  return pad(Math.floor(n/6000))+':'+pad(Math.floor(n/100)%60)+(detail?'.'+pad(n%100):'');
}
const make=(tag,cls,text)=>{const e=document.createElement(tag);e.className=cls;e.textContent=text;return e};
const clip=()=>clips[index], dur=()=>clip().duration, order=()=>orders[index];
let index=0, slot=0, orders=clips.map(identity), picks=clips.map(()=>null), blind=false, revealed=false;
let ctx, volume, active=null, loaded=null, loading=null, request=0;
let offset=0, wantsPlay=false, repeat=true, scrubbing=false, raf=0;
const FADE=.018;
const selected=()=>order()[slot];
$('grid').style.setProperty('--cols',labels.length===4?2:3);
$('numbers').textContent='1–'+labels.length;
const buttons=labels.map((_,i)=>{
  const b=make('button','choice','');
  const text=document.createElement('span');
  text.append(make('small','',''),make('strong','',''));
  b.append(make('span','letter',letter(i)),text);
  b.onclick=()=>choose(i);
  $('grid').append(b);return b;
});
const rows=clips.map((c,i)=>{
  const b=make('button','opt',''), t=document.createElement('span');
  t.append(make('b','',c.title), make('span','meta digits',fmt(c.start)+'  ·  '+c.duration.toFixed(1)+' s'));
  b.append(make('span','mini',pad(i+1)),t,make('span','pin',''));
  b.onclick=()=>move(i);$('list').append(b);return b;
});
function show(){
  $('ordinal').textContent=pad(index+1)+' / '+pad(clips.length);
  $('title').textContent=clip().title;
  $('note').textContent=blind?'先听同一句的不同版本，标记首选后再揭晓。':clip().note;
  $('mode').textContent=blind?'各段独立随机排序':revealed?'已揭晓 · 保留盲听顺序':'显示版本名';
  $('blind').textContent=blind?'揭晓版本':'开启盲听';
  $('blind').setAttribute('aria-pressed',blind);
  $('reset').hidden=!revealed;
  $('help').textContent=blind?'每段可选一个首选。揭晓时保留字母顺序和播放位置。':
    '点选版本可在同一位置切换。拖动波形定位，首选标记仅在本页保留。';
  $('pick').textContent=picks[index]===selected()?'★ 取消首选':'☆ 标记首选';
  $('count').textContent=clips.length+' 段 · 已选 '+picks.filter(p=>p!==null).length;
  buttons.forEach((b,i)=>{
    b.setAttribute('aria-pressed',i===slot);
    b.classList.toggle('picked',picks[index]===order()[i]);
    b.querySelector('small').textContent='按 '+(i+1)+(picks[index]===order()[i]?' · 首选':'');
    b.querySelector('strong').textContent=blind?'版本 '+letter(i):labels[order()[i]];
  });
  rows.forEach((b,i)=>{
    b.setAttribute('aria-current',i===index);
    b.lastChild.textContent=picks[i]===null?'':'★ '+letter(orders[i].indexOf(picks[i]));
  });
  $('seek').max=dur();
  update();
}
function choose(i){
  if(i<0||i>=labels.length)return;
  slot=i; blend(); show();
}
$('pick').onclick=()=>{picks[index]=picks[index]===selected()?null:selected();show()};
$('blind').onclick=()=>{
  blind=!blind; revealed=!blind;
  if(blind){
    // Marks from an identified trial must not disclose the new arrangement.
    picks.fill(null);
    orders=clips.map(()=>{
      const a=identity();
      for(let i=a.length-1;i>0;i--){const j=Math.floor(Math.random()*(i+1));[a[i],a[j]]=[a[j],a[i]]}
      return a;
    });
    choose(0);
  }else show();
};
$('blind').title='开启新一轮盲听会清空上轮首选';
$('reset').onclick=()=>{slot=selected();orders=clips.map(identity);revealed=false;show()};
function pos(){
  if(!active)return offset;
  const t=active.at+Math.max(0,ctx.currentTime-active.start);
  return repeat?t%dur():Math.min(t,dur());
}
// Every source starts on the same sample clock. Complementary linear ramps avoid
// boosting correlated versions. Interpolate current values even on rapid key presses.
function blend(){
  if(!active)return;
  const g=active, now=ctx.currentTime;
  const mix=Math.min(1,Math.max(0,(now-g.changed)/FADE));
  g.gains.forEach((node,i)=>{
    const gain=node.gain, v=g.from[i]+(g.to[i]-g.from[i])*mix;
    g.from[i]=v;g.to[i]=+(i===selected());
    gain.cancelScheduledValues(now);
    gain.setValueAtTime(v,now);gain.linearRampToValueAtTime(g.to[i],now+FADE);
  });
  g.changed=now;
}
function stopGraph(){
  if(!active)return;
  const g=active, now=ctx.currentTime;active=null;
  const p=g.bus.gain;
  p.cancelScheduledValues(now);p.setValueAtTime(Math.max(0,Math.min(1,(now-g.born)/.009)),now);
  p.linearRampToValueAtTime(0,now+.009);
  g.sources[0].onended=()=>g.bus.disconnect();
  g.sources.forEach(s=>s.stop(now+.011));
}
function decode(i){
  if(loaded&&loaded.i===i)return Promise.resolve(loaded.buffers);
  if(loading&&loading.i===i)return loading.promise;
  const job={i};loading=job;
  job.promise=(async()=>{
    const buffers=[];
    for(let j=0;j<labels.length;j++){
      if(loading!==job)return null;
      const text=$('a'+i+'-'+j).textContent;
      let bytes;
      if(Uint8Array.fromBase64)bytes=Uint8Array.fromBase64(text);
      else{
        const raw=atob(text);bytes=new Uint8Array(raw.length);
        for(let k=0;k<raw.length;k++)bytes[k]=raw.charCodeAt(k);
      }
      buffers.push(await ctx.decodeAudioData(bytes.buffer));
    }
    if(loading===job)loaded={i,buffers};
    return buffers;
  })().finally(()=>{if(loading===job)loading=null});
  return job.promise;
}
async function play(){
  const token=++request;
  wantsPlay=true;$('status').hidden=true;update();
  try{
    if(!ctx){
      const AC=window.AudioContext||window.webkitAudioContext;
      try{ctx=new AC({sampleRate:44100})}catch(e){ctx=new AC()}
      volume=ctx.createGain();volume.gain.value=+$('volume').value;volume.connect(ctx.destination);
    }
    await ctx.resume();
    if(token!==request)return;
    const buffers=await decode(index);
    if(token!==request||!buffers)return;
    if(offset>=dur()-.001)offset=0;
    const bus=ctx.createGain();bus.connect(volume);
    const gains=[], sources=[], target=identity().map(i=>+(i===selected()));
    buffers.forEach((buf,i)=>{
      const s=ctx.createBufferSource(),g=ctx.createGain();
      s.buffer=buf;s.loop=repeat;g.gain.value=target[i];s.connect(g);g.connect(bus);
      sources.push(s);gains.push(g);
    });
    const start=ctx.currentTime+.012;
    active={bus,gains,sources,start,born:start,at:offset,from:target.slice(),to:target,changed:start};
    bus.gain.setValueAtTime(0,start);bus.gain.linearRampToValueAtTime(1,start+.009);
    sources[0].onended=()=>{
      if(!active||active.bus!==bus)return;
      bus.disconnect();active=null;wantsPlay=false;offset=dur();update();
    };
    sources.forEach(s=>s.start(start,offset));update();
  }catch(err){
    if(token!==request)return;
    stopGraph();wantsPlay=false;update();$('status').hidden=false;
    $('status').textContent='无法解码或播放本段。请将完整网页保存到本机，用新版 Chrome、Edge 或 Firefox 打开。 '+err.message;
  }
}
function pause(){
  ++request; offset=pos();stopGraph();wantsPlay=false;update();
}
function jump(t,run=wantsPlay){
  ++request;stopGraph();offset=Math.max(0,Math.min(t,dur()));scrubbing=false;
  if(run)play();else update();
}
function move(i){
  i=(i+clips.length)%clips.length;
  if(i===index){jump(0);return}
  ++request; stopGraph();loaded=null;loading=null;index=i;offset=0;scrubbing=false;
  $('status').hidden=true;show();
  const list=$('list'), r=rows[i].getBoundingClientRect(), frame=list.getBoundingClientRect();
  if(r.top<frame.top)list.scrollTop+=r.top-frame.top;
  if(r.bottom>frame.bottom)list.scrollTop+=r.bottom-frame.bottom;
  if(wantsPlay)play();
}
$('play').onclick=()=>wantsPlay?pause():play();
$('prev').onclick=()=>move(index-1);$('next').onclick=()=>move(index+1);
$('home').onclick=()=>jump(0,true);
$('volume').oninput=e=>{if(volume)volume.gain.setTargetAtTime(+e.target.value,ctx.currentTime,.01)};
$('loop').onclick=()=>{
  const t=pos(); repeat=!repeat;$('loop').setAttribute('aria-pressed',repeat);
  if(active){
    active.at=t;active.start=Math.max(active.start,ctx.currentTime);
    active.sources.forEach(s=>s.loop=repeat);
  }
};
$('seek').oninput=e=>{
  if(!scrubbing){++request;stopGraph();scrubbing=true}
  offset=+e.target.value;update();
};
$('seek').onchange=e=>jump(+e.target.value);
document.addEventListener('keydown',e=>{
  if(e.metaKey||e.altKey||e.ctrlKey||e.isComposing)return;
  const k=e.key.toLowerCase();
  if(e.target===$('volume')&&k.startsWith('arrow'))return;
  if(e.repeat&&!['arrowleft','arrowright'].includes(k))return;
  if(k===' ')$('play').click();
  else if(k>='1'&&k<='6'&&k.length===1)choose(+k-1);
  else if(k==='arrowleft'||k==='arrowright')jump(pos()+(k==='arrowleft'?-1:1)*(e.shiftKey?.1:1));
  else if(k==='arrowdown'||k==='arrowup')move(index+(k==='arrowdown'?1:-1));
  else if(k==='b')$('blind').click();
  else if(k==='l')$('loop').click();
  else if(k==='r')$('home').click();
  else return;
  e.preventDefault();
});
function draw(progress){
  const c=$('wave'), w=c.clientWidth, h=c.clientHeight, dpr=Math.min(2,window.devicePixelRatio||1);
  if(!w||!h)return;
  if(c.width!==Math.round(w*dpr)||c.height!==Math.round(h*dpr)){
    c.width=Math.round(w*dpr);c.height=Math.round(h*dpr);
  }
  const pen=c.getContext('2d');pen.setTransform(dpr,0,0,dpr,0,0);pen.clearRect(0,0,w,h);
  const peaks=clip().peaks, n=Math.min(Math.floor(w/3),peaks.length), step=w/n;
  for(let i=0;i<n;i++){
    const value=peaks[Math.floor(i*peaks.length/n)], height=Math.max(2,value*(h-9)/100);
    pen.fillStyle=i/n<progress?'#f6c57e':'#80a79a';
    pen.fillRect(i*step,(h-height)/2,Math.max(1,step-1.1),height);
  }
  pen.fillStyle='#fff8dc';pen.fillRect(Math.min(w-2,w*progress),0,2,h);
}
function tick(){
  const t=pos();
  if(!scrubbing)$('seek').value=t;
  $('time').textContent=fmt(clip().start+t);
  $('seek').setAttribute('aria-valuetext',fmt(clip().start+t));
  $('span').textContent=fmt(t,false)+' / '+fmt(dur());
  draw(t/dur());
  if(active)raf=requestAnimationFrame(tick);
}
function update(){
  $('state').textContent=scrubbing?'正在定位':wantsPlay?(active?'正在播放':'正在读取选段…'):(offset>=dur()?'本段结束':offset?'已暂停':'就绪');
  $('play').setAttribute('aria-label',wantsPlay?'暂停':'播放');
  $('glyph').setAttribute('d',wantsPlay?'M5 4H10V20H5ZM14 4H19V20H14Z':'M6 3L21 12L6 21Z');
  cancelAnimationFrame(raf);tick();
}
window.addEventListener('resize',()=>draw(pos()/dur()));
show();
</script></body></html>
"""
