// Spatial model: metres, X right, -Z stage. 12 simplified stage figures.
function buildHall(canvas){
const T=THREE,scene=new T.Scene(),cam=new T.PerspectiveCamera(43,1,.05,90)
const gl=new T.WebGLRenderer({canvas,antialias:true,alpha:false,powerPreference:'high-performance',preserveDrawingBuffer:true})
gl.setPixelRatio(Math.min(1.6,devicePixelRatio))
gl.outputColorSpace=T.SRGBColorSpace
scene.background=new T.Color(0x1d1010);scene.fog=new T.FogExp2(0x2b1711,.018)
const flat=new T.Group();scene.add(flat)
const mats=new Map(), shapes=new Map(),pi=Math.PI
function mat(c){
 if(c.isMaterial)return c
 if(!mats.has(c))mats.set(c,new T.MeshStandardMaterial({color:c,roughness:.76,metalness:.03}))
 return mats.get(c)
}
const lit=c=>new T.MeshBasicMaterial({color:c})
const gold=new T.MeshStandardMaterial({color:0xe5b365,metalness:.38,roughness:.36}),warm=lit(0xffc77d),white=lit(0xffe3aa)
function geom(id,fn){if(!shapes.has(id))shapes.set(id,fn());return shapes.get(id)}
function mesh(parent,g,c,x,y,z){const m=new T.Mesh(g,mat(c));parent.add(m);m.position.set(x,y,z);return m}
function box(parent,x,y,z,w,h,d,c){let m=mesh(parent,geom('cube',()=>new T.BoxGeometry()),c,x,y,z);m.scale.set(w,h,d);return m}
function ball(parent,x,y,z,a,b,d,c){let m=mesh(parent,geom('sphere',()=>new T.SphereGeometry(1,16,12)),c,x,y,z);m.scale.set(a,b,d);return m}
function cyl(parent,x,y,z,r,h,c){let m=mesh(parent,geom('cyl',()=>new T.CylinderGeometry(1,1,1,24)),c,x,y,z);m.scale.set(r,h,r);return m}
function rod(parent,p,q,r,c){
 const a=new T.Vector3(...p),b=new T.Vector3(...q),delta=b.clone().sub(a),v=cyl(parent,...a.add(b).multiplyScalar(.5).toArray(),r,delta.length(),c)
 v.quaternion.setFromUnitVectors(new T.Vector3(0,1,0),delta.normalize());return v
}
function group(parent,x=0,y=0,z=0){let g=new T.Group();parent.add(g);g.position.set(x,y,z);return g}
function paint(w,h,fn){let c=document.createElement('canvas');c.width=w;c.height=h;fn(c.getContext('2d'),w,h)
let t=new T.CanvasTexture(c);t.colorSpace=T.SRGBColorSpace;t.anisotropy=4;return t}
function plane(parent,x,y,z,w,h,material){let obj=mesh(parent,geom('plane',()=>new T.PlaneGeometry()),material,x,y,z);obj.scale.set(w,h,1);return obj}
function gradient(c){return paint(128,128,(g,w,h)=>{let b=g.createRadialGradient(64,64,0,64,64,63);b.addColorStop(0,c);b.addColorStop(.35,c+'85');b.addColorStop(1,c+'00');g.fillStyle=b;g.fillRect(0,0,w,h)})}
const shade=new T.MeshBasicMaterial({map:gradient('#140807'),transparent:true,depthWrite:false,opacity:.82})
const glow=new T.SpriteMaterial({map:gradient('#ffc779'),transparent:true,depthWrite:false,opacity:.24,blending:T.AdditiveBlending})
function halo(x,y,z,r){let a=new T.Sprite(glow);a.position.set(x,y,z);a.scale.setScalar(r);scene.add(a)}
function sign(parent,x,y,z,w,h,s,color='#ffe3a5',bg='#00000000',font='KaiTi'){
 let map=paint(1024,256,(g,W,H)=>{g.fillStyle=bg;g.fillRect(0,0,W,H);g.fillStyle=color;g.textAlign='center';g.textBaseline='middle';g.font='bold 194px '+font+',STKaiti,SimSun,serif'
 ;[...s].forEach((v,i)=>g.fillText(v,(i+.5)*W/s.length,H*.54))})
 return plane(parent,x,y,z,w,h,new T.MeshBasicMaterial({map,transparent:true,depthWrite:false}))
}
// Painted timber and brass proscenium
let seed=129871
function rand(){seed=(seed*16807)%2147483647;return seed/2147483647}
const wood=new T.MeshStandardMaterial({map:paint(1024,512,(g,w,h)=>{
 for(let j=0;j<24;j++){
  let yy=j*h/24;g.fillStyle='hsl('+(22+rand()*5)+' 44% '+(34+rand()*7)+'%)';g.fillRect(0,yy,w,h/24+.5)
  for(let k=0;k<32;k++){g.fillStyle=rand()>.5?'#ffd3a120':'#29050921';g.fillRect(rand()*w,yy+rand()*h/24,rand()*250,.7)}
  g.fillStyle='#3714107a';g.fillRect(0,yy,w,.9);g.fillRect(rand()*w,yy,1,h/24)
 }}),roughness:.52})
box(flat,0,.393,-2.5,14.8,.85,5.6,0x5c2418)
plane(flat,0,.823,-2.5,14.8,5.63,wood).rotation.x=-pi/2
for(let yy of [.12,.66,.77])box(flat,0,yy,.32,14.8,.035,.055,gold)
for(let i=-12;i<=12;i++){
 box(flat,i*.55,.38,.33,.49,.35,.035,0x421914)
 box(flat,i*.55,.38,.354,.13,.13,.014,gold).rotation.z=.7854
}
for(let k=-10;k<=10;k++){
 cyl(flat,k*.56,.84,.11,.081,.044,0x62402a)
 ball(flat,k*.56,.874,.11,.057,.031,.057,warm)
}
const curtain=(x,y,z,w,h,folds,depth,c)=>{
 let g=new T.PlaneGeometry(w,h,folds*12,4),p=g.attributes.position
 for(let k=0;k<p.count;k++){
 const u=(p.getX(k)/w+.5),v=p.getY(k)/h,theta=2*pi*folds*u+.6*Math.sin(u*27+v*.35)
 p.setZ(k,depth*(Math.sin(theta)+.22*Math.sin(2*theta+.5))*(1.2-v*.36))
 }
 g.computeVertexNormals()
 mesh(flat,g,new T.MeshStandardMaterial({color:c,roughness:.85,side:T.DoubleSide}),x,y,z)
}
curtain(0,3.45,-5.03,14.75,5.81,34,.088,0x0c7563)
for(let side of [-1,1]){
 curtain(side*6.22,3.43,-.61,1.75,5.38,5,.118,0x8f221e)
 curtain(side*6.59,3.24,-2.65,1.45,5.17,4,.115,0x5c1015)
 box(flat,side*6.15,2.44,-.35,1.59,.18,.14,gold)
 box(flat,side*6.98,3.32,-.15,.28,6.63,.64,0x66201c)
 for(const f of [-.12,.12])box(flat,side*6.98+f,3.22,.179,.027,6.3,.04,gold)
 for(let yy of [.9,1.03,5.4,5.55])box(flat,side*6.98,yy,-.12,.38,.086,.7,gold)
}
box(flat,0,6.03,-.32,14.8,1.8,.8,0x481610)
curtain(0,5.53,-.002,13.66,1.36,38,.072,0x922621)
for(let i=-3;i<=3;i++){
 let x=i*1.94
 for(let b=0;b<2;b++){
 let pts=Array.from({length:23},(_,k)=>new T.Vector3(x+(k/22-.5)*1.94,5.18-.45*Math.sin(Math.PI*k/22)-.078*b,.122))
 mesh(flat,new T.TubeGeometry(new T.CatmullRomCurve3(pts),25,.018,6,false),gold,0,0,0)
 }
 for(let side of [-1,1]){cyl(flat,x+.962*side,4.98,.12,.043,.42,gold)}
}
box(flat,0,5.58,.17,3.72,.93,.18,gold)
box(flat,0,5.58,.281,3.61,.82,.065,0x12372f)
sign(flat,0,5.58,.324,3.16,.72,'群贤共乐')
for(let side of [-1,1])for(let i=0;i<6;i++){
 let a=2.28+i*.718
 box(flat,side*a,6.43,.126,.54,.42,.038,0x1a3e35)
 box(flat,side*a,6.43,.15,.24,.24,.04,gold).rotation.z=.785
 box(flat,side*a,6.43,.18,.16,.16,.025,0x27352c).rotation.z=.785
}
for(let yy of [6.16,6.71])box(flat,0,yy,.1,14.75,.053,.11,gold)
box(flat,0,6.96,5.05,15.08,.25,22,0x341e1d)
for(let side of [-1,1]){
 box(flat,side*7.43,3.4,5.3,.12,7.2,21,0x55352b)
 for(let k=0;k<8;k++){
 let zz=k*2.25+.4
 box(flat,side*7.27,3.42,zz,.21,7,.19,0x451716)
 box(flat,side*7.15,3.42,zz,.025,7,.045,gold)
 box(flat,side*7.33,3.54,zz+1.1,.055,3.38,1.72,0x31534a)
 for(let dy of [-1.73,1.73])box(flat,side*7.282,3.53+dy,zz+1.1,.042,.045,1.84,gold)
 for(let j=-3;j<=3;j++)box(flat,side*7.28,3.53,zz+1.1+j*.24,.04,3.47,.043,0x5b3526)
 }
 for(let y of [1.5,1.68,5.62])box(flat,side*7.24,y,6,.18,.105,20,gold)
 for(let j=0;j<4;j++){
  let z=1.2+j*4.5, x=6.59*side
  cyl(flat,x,5.35,z,.022,3.1,gold)
  cyl(flat,x,4.04,z,.23,.52,warm)
  for(let k of [-1,1])cyl(flat,x,4.04+k*.28,z,.256,.049,gold)
  cyl(flat,x,3.54,z,.033,.43,0xbe3e21)
  halo(x,4,z,2.5)
 }
}
for(let i=0;i<7;i++){
 let z=.7+i*2.25
 box(flat,0,6.65,z,14.8,.24,.23,0x602617)
 for(let xx of [-5,0,5])box(flat,xx,6.518,z,1.51,.031,.13,warm)
}
// Ten ascending rows, two aisles. The dots are actual selectable listener positions.
box(flat,0,0,8.5,15,.12,17,0x301d1c).rotation.x=-.075
const chairs=[]
for(let j=0;j<10;j++){
 let z=3.65+j*1.1, y=j*.09
 box(flat,0,y-.10,z,14.7,.21,1.13,0x4b1a1b)
 for(let a of [-2.45,2.45]){box(flat,a,y+.018,z,.8,.034,1.1,0x873331);box(flat,a,y+.041,z-.5,.76,.018,.04,gold)}
 for(let i=-8;i<=8;i++){
 if(Math.abs(i)===3)continue
 let x=i*.855
 const col=(j%2===1?0x892d2b:0x75211f)
 box(flat,x,y+.32,z,.706,.162,.57,col)
 box(flat,x,y+.715,z+.302,.726,.78,.17,col).rotation.x=.13
 ball(flat,x,y+1.081,z+.356,.366,.09,.088,col)
 box(flat,x,y+.652,z+.407,.594,.47,.071,0x512720).rotation.x=.13
 box(flat,x,y+.832,z+.457,.118,.05,.014,gold)
 box(flat,x+.368,y+.535,z,.053,.07,.63,0x7b472a)
 }
}
const dots={}
for(const [key,pos] of Object.entries(INFO.seats)){
 let g=group(scene,pos[0],pos[1]+.18,pos[2])
 ball(g,0,0,0,.142,.142,.142,white)
 mesh(g,new T.TorusGeometry(.208,.022,6,30),warm,0,0,0)
 dots[key]=g
}
