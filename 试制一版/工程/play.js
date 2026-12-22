// Self-contained, local browser playback. Seven 26 s buffers start at the same sample.
document.addEventListener('DOMContentLoaded',async()=>{
 const $=id=>document.getElementById(id)
 const movie=$('movie'),p=$('play'),seek=$('seek'),vol=$('vol'),wave=$('wave'),lens=26
 const labels={front:'第 1 排 · 前排',left:'第 5 排 · 左席',center:'第 5 排 · 中席',right:'第 5 排 · 右席',back:'第 10 排 · 后排'}
 const qAll=q=>Array.from(document.querySelectorAll(q)),tracks=[...Object.keys(labels),'old','dry']
 let hall=null,seat='center',wide=false,track='hall',muted=false,playing=false,ready=false,at=0,clock0=0,ctx,master,requestPlay=false
 const nodes=[],gains={},buffers={}
 const key=()=>track==='hall'?seat:track
 function warning(s){$('notice').style.display='block';$('notice').textContent=s}
 function bytes(id){
   let code=$(id).textContent.trim()
   let v=Uint8Array.fromBase64?Uint8Array.fromBase64(code):Uint8Array.from(atob(code),c=>c.charCodeAt(0))
   $(id).remove();return v
 }
 movie.src=URL.createObjectURL(new Blob([bytes('source-video')],{type:'video/mp4'}))
 movie.muted=true;movie.playsInline=true
 movie.addEventListener('loadedmetadata',()=>{movie.currentTime=at})
 $('expand').onclick=()=>{if(document.fullscreenElement)document.exitFullscreen();else if(movie.requestFullscreen)movie.requestFullscreen();else movie.webkitEnterFullscreen?.()}
 const rows=$('rows')
 for(let i=0;i<7;i++){let r=document.createElementNS('http://www.w3.org/2000/svg','path');r.setAttribute('d','M16 '+(26+i*18)+'q134 -19 268 0');rows.appendChild(r)}
 function fallback(){
  $('scene').style.display='none'; $('still').style.display='block'
  $('still').src='__FALLBACK__'
  $('orbit').disabled=true;$('eye').disabled=true;$('reset').disabled=true
  warning('当前浏览器未开启 WebGL，暂用舞台预览图。换座与声音切换仍可使用。')
 }
 try{hall=buildHall($('scene'));hall.draw(0,false,seat,false)}catch(err){console.error(err);fallback()}
 function setview(v){wide=v;$('eye').setAttribute('aria-pressed',!v);$('orbit').setAttribute('aria-pressed',v);hall?.reset()}
 $('eye').onclick=()=>setview(false);$('orbit').onclick=()=>setview(true);$('reset').onclick=()=>hall?.reset()
 $('info').onclick=()=>$('about').showModal();$('close').onclick=()=>$('about').close()
 function update(){
  $('seatLabel').textContent=track==='hall'?labels[seat]:track==='dry'?'修复原位':'原录音'
  for(let x of qAll('[data-seat]'))x.setAttribute('aria-pressed',track==='hall'&&x.dataset.seat===seat)
  for(let x of qAll('[data-track]'))x.setAttribute('aria-pressed',x.dataset.track===track)
  if(!ready)return
  const now=ctx.currentTime
  for(const k of tracks){
   const n=gains[k].gain
   n.cancelScheduledValues(now);n.setValueAtTime(n.value,now);n.linearRampToValueAtTime(k===key()?1:0,now+.075)
  }
 }
 for(let x of qAll('[data-seat]'))x.onclick=()=>{seat=x.dataset.seat;track='hall';update();hall?.reset()}
 for(let x of qAll('[data-track]'))x.onclick=()=>{track=x.dataset.track;update()}
 function setVolume(){if(master)master.gain.setTargetAtTime(muted?0:+vol.value,ctx.currentTime,.01)
 $('speaker').setAttribute('d',muted||+vol.value===0?'M16 9L22 15M22 9L16 15':'M16 8q4 4 0 8M19 5q7 7 0 14')}
 $('mute').onclick=()=>{muted=!muted;setVolume()}; vol.oninput=()=>{muted=false;setVolume()}
 function time(){return playing?Math.min(lens,Math.max(at,ctx.currentTime-clock0)):at}
 function icon(){
  $('symbol').setAttribute('d',playing?'M6 4H10V20H6ZM14 4H18V20H14Z':'M7 4L20 12L7 20Z')
  p.setAttribute('aria-label',playing?'暂停':'播放')
 }
 function cancel(){
  for(const n of nodes){try{n.stop();n.disconnect()}catch(e){}}
  nodes.length=0
 }
 function pause(){
  requestPlay=false
  at=time();playing=false;cancel();movie.pause();movie.playbackRate=1;icon()
 }
 function begin(){
  cancel();if(at>=lens-.03)at=0
  const t0=ctx.currentTime+.035
  for(const k of tracks){
   const n=ctx.createBufferSource();n.buffer=buffers[k];n.connect(gains[k]);n.start(t0,at);nodes.push(n)
  }
  clock0=t0-at;playing=true
  if(Math.abs(movie.currentTime-at)>.008)movie.currentTime=at
  movie.play().catch(e=>{if(e.name!=='AbortError')warning('请允许浏览器播放内嵌视频。')})
  icon()
 }
 async function play(){
  if(playing){pause();return}
  requestPlay=true;await ctx.resume()
  if(ready&&requestPlay)begin()
 }
 p.onclick=play
 function jump(v){at=Math.min(26,Math.max(0,v));movie.currentTime=at;if(playing)begin()}
 let dragPlay=false
 seek.onpointerdown=()=>{dragPlay=playing;if(playing)pause()}
 seek.oninput=()=>jump(+seek.value)
 function enddrag(){if(dragPlay&&!playing){dragPlay=false;play()}}
 seek.onpointerup=enddrag;seek.onchange=enddrag
 for(const b of qAll('[data-time]'))b.onclick=()=>{jump(+b.dataset.time);if(!playing)play()}
 document.addEventListener('keydown',e=>{
  if($('about').open||e.target.tagName==='INPUT'||e.ctrlKey||e.metaKey)return
  if(e.code==='Space'){e.preventDefault();if(!e.repeat)play()}
  if(e.code==='ArrowLeft'||e.code==='ArrowRight'){e.preventDefault();jump(time()+(e.code==='ArrowLeft'?-2:2))}
 })
 document.addEventListener('visibilitychange',()=>{if(document.hidden&&playing)pause()})
 function stamp(value){const n=Math.floor(value+.00001);return String(n/60|0).padStart(2,'0')+':'+String(n%60).padStart(2,'0')}
 function plot(t){
  const w=wave.clientWidth,h=wave.clientHeight,dpr=Math.min(devicePixelRatio,2)
  if(w<=0)return
  if(wave.width!==Math.round(w*dpr)||wave.height!==Math.round(h*dpr)){wave.width=Math.round(w*dpr);wave.height=Math.round(h*dpr)}
  const c=wave.getContext('2d')
  c.setTransform(dpr,0,0,dpr,0,0);c.clearRect(0,0,w,h)
  let x=w*t/lens
  for(let i=0;i<w;i+=3){
   c.fillStyle=i<=x?'#ffd398':'#51796d'
   let a=INFO.env[Math.floor(INFO.env.length*i/w)]*(h-7)
   c.fillRect(i,(h-a)/2,1.8,a)
  }
  c.fillStyle='#ffdf9d';c.fillRect(Math.min(x,w-2),.5,2,h-1)
 }
 let lastTick=-1,prev=-1
 function tick(tt){
  requestAnimationFrame(tick)
  const t=time()
  if(t>=lens&&playing){pause();at=26}
  if(tt-lastTick>50||t!==prev&&!playing){
   if(playing&&movie.readyState>=2&&!movie.seeking){
    const delta=t-movie.currentTime
    if(Math.abs(delta)>.16)movie.currentTime=t
    else movie.playbackRate=Math.abs(delta)>.025?1+Math.max(-.08,Math.min(.08,delta*.95)):1
   }
   if(!dragPlay)seek.value=t
   $('elapsed').textContent=stamp(t);$('filmTime').textContent=stamp(418.96+t)
   const line=t<5.17?['台前领唱','黑衫收腔，众人接唱']:t<8.36?['众人应和','前一位退下，三弦与鼓板相接']:t<9.1?['过门','浅色长衫的演员走到台前']:t<14.83?['铁拐李','听起音和三弦的衔接']:t<18.1?['众人应和','台前稍歇，后排接腔']:t<22.51?['领唱再入','听第二句“铁拐李”的字头']:['众人应和','众声相接，弦音仍在']
   $('phrase').textContent=line[0];$('lineStatus').textContent=line[1]
   plot(t);prev=t;lastTick=tt
  }
  if(hall)hall.draw(t,wide,seat,playing)
 }
 requestAnimationFrame(tick)
 try{
  ctx=new AudioContext({sampleRate:44100})
  master=ctx.createGain();master.connect(ctx.destination)
  setVolume()
  await Promise.all(tracks.map(async k=>{
    gains[k]=ctx.createGain();gains[k].connect(master);gains[k].gain.value=0
    buffers[k]=await ctx.decodeAudioData(bytes('sound-'+k).buffer)
    if(Math.abs(buffers[k].duration-lens)>.021)throw new Error('clip duration')
  }))
  ready=true;update()
  document.body.dataset.ready='yes'
  if(requestPlay)begin()
 }catch(err){console.error(err);p.disabled=true;movie.controls=true;movie.muted=false;warning('浏览器无法载入换座音轨，可直接播放旁边的中席录像。')}
})
