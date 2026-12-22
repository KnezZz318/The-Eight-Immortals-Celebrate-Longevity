from guard import *
import base64
from scipy.signal import welch
from scipy.ndimage import gaussian_filter1d
channels=['current','Guarded','Consensus','ASPADE','SSPADE','LPC','Knee','raw']
names=['A　成片','B　保守重建','多法中值','A-SPADE','S-SPADE','LPC','非线性','P15 原录音']
def package():
 print('READY page',flush=True)
 template=(pre/'compare.template.html').read_text(encoding='utf8')
 # P15 raw stereo, at the same gain target; no loud playback of the source file.
 p15=np.memmap(d.parents[2]/'试制一版/工程/input.raw',mode='r',dtype='f').reshape(-1,2)
 reels=[[] for _ in names]; measured=[]; envelope=[];plots=[];tables=[]
 for a,b in trials:
  output(p15[a*r:b*r],dest/f'{a}_raw.flac')
  traces=[];table=[]
  for i,key in enumerate(channels):
   y=load(a,key)
   assert len(y)==(b-a)*r and np.max(abs(y))<.95
   log=sp.run(['ffmpeg','-hide_banner','-nostdin','-nostats','-i',str(dest/f'{a}_{key}.flac'),'-af','ebur128=framelog=verbose','-f','null','-'],capture_output=True,check=True).stderr.decode(errors='replace').split('Summary:')[-1]
   lufs=float(re.search(r'I:\s*([-0-9.]+)',log).group(1))
   measured.append([a,key,lufs]);assert abs(lufs+16)<.11
   x=y.mean(1)
   reels[i].append(y)
   table.append(stats(y))
   if not i:
    bins=[max(abs(t)) for t in np.array_split(x,198)]
    envelope.append(np.round(np.array(bins)/max(bins),3).tolist())
   f,p=welch(x,r,nperseg=8192,noverlap=6144)
   bins=np.geomspace(80,11000,240)
   trace=np.interp(bins,f,10*np.log10(1e-14+gaussian_filter1d(p,1.35)))
   traces.append(np.round(trace,2).tolist())
  plots.append(traces);tables.append(table)
 path=dest/'各版实测.csv'
 rows=[line for line in csv.reader(path.read_text(encoding='utf-8-sig').splitlines()) if line[2]!='raw']
 for j,(a,b) in enumerate(trials):
  y=load(a,'raw')
  rows.append([a,b,'raw',measured[j*8+7][2],*stats(y),''])
 assert len(rows)==25
 with path.open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(rows)
 payload=[]
 for reel in reels:
  z=np.concatenate(reel)
  buf=sp.run(['ffmpeg','-v','error','-nostdin','-f','f32le','-ac','2','-ar','44100','-i','-','-c:a','flac','-sample_fmt','s16','-f','flac','-'],input=z.astype('f').tobytes(),capture_output=True,check=True).stdout
  payload.append(base64.b64encode(buf).decode())
 print(len(measured),'measured',set(q[2] for q in measured),flush=True)
 (d/'equal.json').write_text(json.dumps(measured),encoding='utf8')
 s=template.replace('同响度对照','齐唱 · 波形重建试听')
 s=s.replace('</style>',""".versions {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:7px}
 .versions button{font-size:15px;padding:10px 3px;font-variant-numeric:tabular-nums}
 .versions button[aria-pressed=true]{background:#80392d}
 h1{font-family:STXingkai,KaiTi,serif;font-weight:400}
 #plot{height:142px;margin-top:6px}.caption{display:flex;justify-content:space-between;gap:8px;font-size:13px;color:#665d54;flex-wrap:wrap;margin:10px 0 0}
 #metrics{color:#80392d;font-variant-numeric:tabular-nums}
 summary{margin-top:20px;cursor:pointer;color:#454c42;font-size:15px}
 @media(max-width:570px){.versions{grid-template-columns:repeat(2,minmax(0,1fr))}nav button{flex:1 1 26%;font-size:13px}header small{max-width:48%}.versions button{font-size:14px;padding:7px}#plot{height:120px}}
 </style>""")
 s=re.sub('<div class="versions".*?</div>','<div class="versions" aria-label="试听版本">'+''.join('<button>'+n+'</button>' for n in names)+'</div>',s)
 s=s[:s.index('<footer>')]+'''<details open><summary>同段频谱与快速起伏</summary><div class="caption"><span>灰色为 A，朱色为当前版本</span><span id="metrics"></span></div><canvas id="plot" width="1140" height="220"></canvas></details>
 <footer><p id="src">24 份试听分别匹配到 −16 LUFS。A 是实际成片，B 只在众和处少量混入多种算法共同预测的波形。其余选项是独立实验。所有试验都保留原来的节奏和音高。</p>
 <p>空格播放或暂停，按 A、B 切换，数字键 1–8 按屏幕顺序选版本。拖动上面的成片波形可以重听同一个字。</p>
 <p>快速起伏测量 1.6–4.2 kHz 内每秒 3–11 次的强弱变化，含乐器和自然拍频。数值小不一定更好听。频谱按整段计算，横轴为频率，纵轴为功率谱密度。</p><p id="error" role="status"></p></footer>
 </main><script>
 const waves=__BINS__,audio64=__AUDIO__,plots=__PLOTS__,table=__TABLE__;
 const clips=[
 ['07:04–07:25','铁拐李',0,21,'听“哎呦”接腔的颗粒感，也听领唱字头有没有变钝。'],
 ['11:35–11:45','倒推船',21,10,'听“驻”的长腔，分辨每次换气和持续的低频颤动。'],
 ['16:53–17:02','岔曲尾',31,9,'听“寿字儿”到“挂在堂前”，注意众声、板点和尾音。']];
 '''+s[s.index('const $='):]
 s=s.replace('version=2','version=0').replace('select(2);choose(0);','select(0);choose(0);')
 s=re.sub(r"  ?\$\('#src'\)\.textContent=.*?;\n"," drawPlot();\n",s)
 s=s.replace('version=v;versions','version=v;drawPlot();versions')
 s=s.replace("else if(['1','2','3'].includes(e.key))select(+e.key-1)","else if(/^[1-8]$/.test(e.key))select(+e.key-1);else if(e.key.toLowerCase()==='a')select(0);else if(e.key.toLowerCase()==='b')select(1)")
 s=s.replace('function display()',"""function drawPlot(){
 const ctx=$('#plot').getContext('2d');ctx.clearRect(0,0,1140,220);ctx.font='19px sans-serif';
 let Y=v=>Math.max(8,Math.min(184,8+(-v-18)*176/84));
 for(let n of [-20,-50,-80]){ctx.fillStyle='#d6d1c5';ctx.fillRect(58,Y(n),1035,1);ctx.fillStyle='#665d54';ctx.fillText(String(n),5,Y(n)+7)}
 for(let f of [100,200,500,1000,2000,5000,10000]){let x=58+1035*Math.log(f/80)/Math.log(11000/80);ctx.fillText(f<1000?String(f):(f/1000)+'k',x-13,211)}
 for(let v of [0,version]){ctx.strokeStyle=v==0&&version!=0?'#797b71':'#a84230';ctx.lineWidth=v==0&&version!=0?3.8:2.4;ctx.beginPath();plots[idx][v].forEach((db,i)=>ctx.lineTo(58+i*1035/239,Y(db)));ctx.stroke()}
 let data=table[idx][version];$('#metrics').textContent='快速起伏 '+data[0].toFixed(2)+' dB　峰均比 '+data[3].toFixed(1)+' dB';
 }
 function display()""")
 if "原录音取自 P15" in s:raise RuntimeError('old caption')
 for k,v in [('__BINS__',envelope),('__TABLE__',tables),('__PLOTS__',plots),('__AUDIO__',payload)]:s=s.replace(k,json.dumps(v))
 (dest.parent/'齐唱 · 等响对照.html').write_text(s,encoding='utf8')
 print('DONE',flush=True)
if __name__=='__main__':package()
