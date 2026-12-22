
// The cast is a positional study, with deliberately unidentifiable carved figures.
const people=[],heads=[]
const palette=[0x46382c,0x24354b,0xbfc2bd,0x79503e,0x33495c,0x253f58,0x938779,0x586fa1,0x6e4737,0x34394a,0x735145,0x30466a]
const coords=[[-4.98,-2.72],[-3.94,-2.98],[-2.93,-3.18],[-1.99,-3.31],[-1.11,-3.62],[-.26,-2.73],[.96,-2.54],[2,-3.64],[2.97,-3.21],[3.89,-2.97],[4.68,-2.46],[5.03,-1.58]]
const skin=0xd29a70
function performer(i,x,z){
 let g=group(scene,x,.83,z),c=palette[i],chair=i===6, ag=group(g)
 let theta=-x*.067
 g.rotation.y=theta
 const shadow=plane(g,0,.016,0,1.28,.94,shade);shadow.rotation.x=-pi/2
 const body=geom('robe',()=>new T.LatheGeometry([[.01,.11],[.259,.12],[.256,.22],[.217,.72],[.196,1.04],[.21,1.27],[.227,1.34],[.185,1.395],[.113,1.43],[0,1.425]].map(v=>new T.Vector2(...v)),20))
 if(chair){ag.position.y=-.345;ag.scale.y=.955;box(g,0,.405,-.14,.45,.55,.45,0x6c3320)}
 mesh(ag,body,c,0,0,0)
 cyl(ag,0,1.426,0,.118,.092,c)
 for(let side of [-1,1]){
   ball(g,.102*side,.067,chair?.31:.074,.084,.056,.164,0x20191d)
   if(chair)rod(g,[side*.12,.56,0],[side*.13,.17,.22],.11,c)
 }
 let trim=[0xb7945e,0x8894a8,0xe1cdb0][i%3]
 rod(ag,[.013,.2,.255],[.011,1.36,.215],.008,trim)
 for(let y of [.88,1.03,1.18,1.32])rod(ag,[-.05,y,.214],[.053,y,.214],.009,trim)
 let head=group(ag,0,1.47,0);heads.push(head)
 ball(head,0,.143,0,.155,.197,.154,skin)
 ball(head,0,.18,-.052,.161,.181,.139,[0xaca697,0xe2ccaa,0x3a2b24,0x65564b][i%4])
 if(i%3===1)ball(head,0,.304,-.092,.144,.072,.132,0xbeb4a5)
 for(let side of [-1,1]){
   ball(head,side*.147,.122,.003,.026,.041,.026,skin)
   ball(head,side*.055,.161,.144,.014,.011,.009,0x3d291f)
   if(i===11)mesh(head,new T.TorusGeometry(.042,.006,5,20),0x34211d,side*.058,.157,.157)
 }
 let mouth=ball(head,0,.068,.137,.029,.007,.006,0x763b2d)
 let hands=[]
 for(let side of [-1,1]){
 let h=group(ag,side*.196,1.326,.006)
 let lo=[side*.093,-.328,.055]
 let hand=chair&&side===1?[.156,.062,.372]:[side*-.043,(i===1||i===5||i===2)?-.202:-.285,.322]
 rod(h,[0,0,0],lo,.102,c);ball(h,...lo,.105,.11,.106,c)
 rod(h,lo,hand,.094,c);ball(h,...hand,.058,.061,.054,skin)
 cyl(h,hand[0],hand[1]-.029,hand[2]-.065,.091,.052,0xe8d6ae).rotation.x=1.17
 hands.push(h)
 }
 if(i===1||i===7||i===10){
  let u=hands[1];let ring=cyl(u,-.008,-.128,.35,.142,.056,gold);ring.rotation.x=1.35
  cyl(u,-.008,-.124,.386,.115,.012,0xebc995).rotation.x=1.35
 }else if(i===5){
  for(let side of [-1,1])rod(ag,[side*.18,1.06,.27],[side*.068,1.26,.47],.011,0xcb945a)
 }else if(chair){
  let a=group(g,0,.61,.36);a.rotation.z=-.62
  cyl(a,0,0,0,.19,.136,0x331d15).rotation.x=1.57
  cyl(a,0,0,.075,.16,.021,0xdbb78c).rotation.x=1.57
  rod(a,[0,.16,0],[0,1.31,0],.031,0x46271c)
  for(let k=0;k<3;k++){rod(a,[-.095,1.14+k*.068,0],[.094,1.14+k*.068,0],.014,0x261916);rod(a,[(k-1)*.012,-.09,.09],[(k-1)*.012,1.27,.028],.003,0xf8d996)}
 }
 const ring=mesh(g,new T.RingGeometry(.4,.423,56),new T.MeshBasicMaterial({color:0xfed27e,transparent:true,opacity:.84,side:T.DoubleSide}),0,.022,0)
 ring.rotation.x=-pi/2
 people.push({g,head,hands,mouth,x,z,ag,ring})
}
coords.forEach((p,i)=>performer(i,...p))
let table=group(flat,-.24,.832,-2.022)
box(table,0,.44,0,1.54,.87,.676,0xa51c19)
box(table,0,.89,0,1.62,.088,.74,0x691511)
for(let j of [.13,.757,.819])box(table,0,j,.352,1.51,.016,.019,gold)
sign(table,0,.462,.361,1.31,.332,'群贤共乐')
for(let i=0;i<21;i++)cyl(table,-.722+i*.072,.708,.364,.012,.085,gold)
cyl(table,-.11,1.03,0,.189,.18,0x69331b)
cyl(table,-.11,1.128,0,.2,.034,0xe6bd75)
for(let i=0;i<18;i++)ball(table,-.11+Math.sin(i*2*pi/18)*.191,1.079,Math.cos(i*2*pi/18)*.191,.012,.013,.012,gold)
for(let x of [-.56,.57]){cyl(table,x,1,0,.051,.131,0xfbf3dc);cyl(table,x,1.069,0,.064,.019,0xffedd9)}
const bgLight=new T.HemisphereLight(0xfff1d5,0x75505a,1.22);scene.add(bgLight)
const sun=new T.DirectionalLight(0xffdbb9,1.5);sun.position.set(-2.3,6,4.1);scene.add(sun)
function pt(x,y,z,c,p,r){let l=new T.PointLight(c,p,r,1.65);scene.add(l);l.position.set(x,y,z);return l}
for(let xx of [-4.4,0,4.4])pt(xx,3.4,-4.06,0x8ff5c6,5,4.3)
for(let s of [-1,1]){
 pt(s*5.8,4.36,1.11,0xff944c,12,6.5)
 pt(s*5.65,3.6,7.0,0xe7763e,4,6)
}
const follow=pt(-1.75,3.92,.37,0xffebbb,9,5.4)
// Combine static geometry into batches to keep camera changes responsive.
flat.updateMatrixWorld(true)
let pool=new Map()
for(const o of flat.children){
 const key=o.geometry.uuid+'|'+o.material.uuid
 if(!pool.has(key))pool.set(key,[])
 pool.get(key).push(o)
}
for(const arr of pool.values()){
 const base=arr[0],im=new T.InstancedMesh(base.geometry,base.material,arr.length)
 arr.forEach((m,i)=>im.setMatrixAt(i,m.matrixWorld));scene.add(im)
}
scene.remove(flat)
const sm=(a,b,t)=>{let u=Math.max(0,Math.min(1,(t-a)/(b-a)));return u*u*(3-2*u)}
let last=-1,key='center',wide=false,drag=false,dx=0,dy=0,mx=0,my=0,dist=1,dirty=true
let pos=new T.Vector3(),target=new T.Vector3(),look=new T.Vector3(),dest=new T.Vector3(),fov=42
let first=true,oldtime=0,seat='center'
function resize(){
 let w=canvas.clientWidth,h=canvas.clientHeight
 if(!w||!h)return
 gl.setSize(w,h,false);cam.aspect=w/h;dirty=true
}
new ResizeObserver(resize).observe(canvas);resize()
canvas.addEventListener('pointerdown',e=>{drag=true;mx=e.clientX;my=e.clientY;canvas.setPointerCapture(e.pointerId)})
canvas.addEventListener('pointermove',e=>{if(!drag)return
 dx=Math.max(-1,Math.min(1,dx+(mx-e.clientX)*.004));dy=Math.max(-1,Math.min(1,dy+(e.clientY-my)*.005))
 mx=e.clientX;my=e.clientY;dirty=true
})
canvas.addEventListener('lostpointercapture',()=>drag=false)
canvas.addEventListener('wheel',e=>{e.preventDefault();dist=Math.min(1.38,Math.max(.65,dist+e.deltaY*.001));dirty=true},{passive:false})
function reset(){dx=dy=0;dist=1;dirty=true}
canvas.ondblclick=reset
function draw(t,mode,current,playing){
 const now=performance.now(),elapsed=now-oldtime
 if(elapsed<32&&!dirty)return
 if(mode!==wide||current!==seat){wide=mode;seat=current;reset()}
 if(!dirty&&Math.abs(t-last)<.001)return
 oldtime=now;last=t
 let sl=INFO.seats[seat]
 if(wide){
  pos.set(Math.sin(.36+dx*.97)*13*dist,5.65+dy*3,5.4+Math.cos(.36+dx*.97)*11*dist)
  pos.y=Math.min(6.23,Math.max(3.6,pos.y));pos.x=Math.min(6.65,Math.max(-6.65,pos.x))
  dest.set(0,1.49,2.5);fov=cam.aspect<1.46?63:53
 }else{
  pos.set(...sl);dest.set(dx*4+(sl[0]*.16),2.36+dy*2.3,-2.5)
  fov=2*Math.atan(Math.max(4.33,6.88/cam.aspect)/(sl[2]+1.3))*180/pi*dist
  fov=Math.max(29,Math.min(fov,85))
 }
 const ease=first||window.matchMedia('(prefers-reduced-motion:reduce)').matches?1:1-Math.exp(-Math.min(elapsed,70)/143)
 if(first){cam.position.copy(pos);look.copy(dest)}
 cam.position.lerp(pos,ease);look.lerp(dest,ease);cam.lookAt(look)
 cam.fov+=(fov-cam.fov)*ease;cam.updateProjectionMatrix()
 first=false
 Object.entries(dots).forEach(([k,m])=>{m.visible=wide;m.scale.setScalar(k===seat?1.47:.57)})
 const tx=sm(4.95,8.4,t),ty=sm(7.48,10.1,t)
 const lead=t<5.17?1:(t>=9.1&&t<14.83)||(t>18.1&&t<22.51)?2:-1
 const choir=(t>=5.17&&t<8.28)||(t>=14.83&&t<=18.1)||t>=22.51
 const strength=INFO.env[Math.min(INFO.env.length-1,Math.floor(t*10))]||0
 for(let i=0;i<people.length;i++){
  let p=people[i],front=(i===1?1-tx:i===2?ty:0)
  let mark=lead===i,talk=mark||(choir&&i!==5&&i!==6)
  if(i===1||i===2){let xyz=INFO.sources[i===1?'first':'second']
    p.g.position.set(p.x+(xyz[0]-p.x)*front+.08*Math.sin(front*pi),.83+.026*Math.abs(Math.sin(front*3*pi)),p.z+(xyz[2]-p.z)*front)
    p.g.rotation.y=-p.x*.06*(1-front)+.08*Math.sin(1.36*t)*front
  }
  p.ring.visible=mark||talk
  p.ring.material.opacity=mark?.96:.32
  p.ring.scale.setScalar(mark?1.20+.08*strength:.75)
  p.mouth.scale.y=talk?.012+.023*strength:.006
  p.head.rotation.x=.035*Math.sin(t*2+i)+(i===1?.36*(sm(5,6,t)-sm(6.2,7.35,t)):0)
  p.head.rotation.y=Math.sin(t*.94+i)*.073
  p.hands[0].rotation.x=i===5?.32*Math.cos(t*10):i===6?.13*Math.sin(t*19):mark?-.48-.36*Math.sin(t*2.05):0
  p.hands[1].rotation.x=i===5?.24*Math.cos(t*8.5):mark?-.14-.12*Math.sin(t*2.68):0
 }
 follow.position.x=t<8?-2.15:-1.24
 gl.render(scene,cam)
 dirty=cam.position.distanceToSquared(pos)>.00001||look.distanceToSquared(dest)>.00001||Math.abs(cam.fov-fov)>.003
}
return {draw,reset}
}
