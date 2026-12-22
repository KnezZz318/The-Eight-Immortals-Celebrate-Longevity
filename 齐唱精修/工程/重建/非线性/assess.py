"""Read-only P15 measurements plus deterministic two-tone tests.
Run with python -B assess.py. Only writes the accompanying Markdown report.
"""
import sys,os
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
 os.environ[k]='1'
from pathlib import Path
import numpy as np
from nonlin import restore
d=Path(__file__).resolve().parent
sr=44100
x=np.memmap(d.parents[3]/'精修混音版/工程/before.f32',dtype='<f4',mode='r')
def segment(t,u):return x[round(t*sr):round(u*sr)]
regions=[(424,445),(695,705),(1013,1022),(65.38,76.2)]
def flank(sig,threshold,rail):
 # fit isolated monotone flank from preceding unsaturated trend
 i=np.flatnonzero((sig[1:]>=threshold-.045)&(sig[:-1]<threshold-.045))
 i=i[(i>7)&(i<len(sig)-9)]
 windows=sig[i[:,None]+np.arange(-4,8)]
 slope=np.diff(windows[:,:5],axis=1)
 g=(np.min(slope,axis=1)>.018)&(np.max(slope,axis=1)<.132)&(np.ptp(slope,axis=1)<.04)&(np.min(windows[:,8:],axis=1)>threshold-.002)
 w=windows[g]
 if not len(w):return None
 velocity=(w[:,4]-w[:,1])/3
 # two samples beyond the sub-knee endpoint
 ex=w[:,4,None]+velocity[:,None]*np.arange(1,5)
 measured=w[:,5:9]
 widths=np.arange(0.,.089,.002)
 err=[]
 for s in widths:
  pred=np.minimum(ex,rail) if not s else ex-s*np.logaddexp(0.,(ex-rail)/s)
  err.append(float(np.mean(abs(measured-pred))))
 return len(w),round(float(widths[np.argmin(err)]),3),round(err[0],4),round(min(err),4),round(err[9],4)


def mode(sig,t):
 h,e=np.histogram(sig,bins=t+np.arange(-.12,.122,.004))
 return (e[h.argmax()]+.002)
def db(y):return 10*np.log10(max(1e-19,float(y)))
def frequencies(v):
 n=4096
 f=np.fft.rfftfreq(n,d=1/sr)
 z=np.fft.rfft(v[:len(v)//n*n].reshape(-1,n)*np.hanning(n))
 p=np.mean(abs(z)**2,axis=0)/n**2/.1875
 return np.array([db(p[(f>=a)&(f<b)].sum()) for a,b in [(80,300),(500,930),(1450,5200),(15000,sr//2)]])
def simulate(f,g,h,noise,level=.7,rails=(.734,.570)):
 t=np.arange(sr,dtype=float)/sr
 y=level*(np.sin(2*np.pi*f*t)+.95*np.sin(2*np.pi*g*t+.8))
 p,n=rails
 a=np.clip(y,-n,p) if not h else y-h*np.logaddexp(0,(y-p)/h)+h*np.logaddexp(0,(-y-n)/h)
 if noise:a+=np.random.default_rng(9601).normal(0,noise,len(y))
 a=a.astype('f')
 z=restore(a)
 lines=np.unique(abs(np.array([f-g,f+g,2*f-g,2*g-f,2*f+g,2*g+f])))
 def measure(b):
  F=abs(np.fft.rfft(b.astype(float)))**2
  im=db(F[lines].sum()/(F[f]+F[g]))
  snr=db((y*y).sum()/((b-y)**2).sum())
  return im,snr
 return np.array([*measure(a),*measure(z)])
def report():
 result=[]
 def add(v):result.append(v)
 add("""# P15 非对称过载反演候选

## 录音与输入

源为 `精修混音版/工程/before.f32`，44.1 kHz 原中声道，左右分数延迟校正后取平均，未做第一版的均衡、响度或削波修补。电平采用浮点满刻度单位。以下时标以 P15 视频起点计。

对正、负两侧分别用宽度 0.004 的等距直方图寻找平台众数。近轨定义为样本大于 +0.70 或小于 −0.54。比率是触及判定区的样本占比，不能直接当成已损坏的百分比。

| 起止秒 | 正峰众数 | 负峰众数 | 近正轨 | 近负轨 | 两侧总计 |
|---|---:|---:|---:|---:|---:|""")
 for a,b in regions:
  y=segment(a,b)
  pos,neg=np.mean(y>.7),np.mean(y<-.54)
  add(f'| {a}–{b} | +{mode(y,.70):.3f} | −{mode(-y,.54):.3f} | {pos:.2%} | {neg:.2%} | {pos+neg:.2%} |')
 add("""
## 软膝模型与估计边界

把每个符号翻到正半轴，以 `r` 为平台上限，`w` 为膝宽。单边模型为 `f(u) = u − w log(1 + exp((u − r)/w))`。膝宽趋于零时为硬限幅。候选取正、负平台幅值各 0.734、0.570。观测量达到门限附近时，直接套逆函数会把微小涟漪急剧放大。

只取进入平台前连续四个样本差在 0.018–0.132、差值极差小于 0.04、进入后第 4–7 点仍在近轨区的单调斜坡。以进入前的最后三个差分均值外推四点，拟合硬削波和膝宽 0.002 至 0.088 间隔 0.002 的静态模型。反向时间复测可发现两侧边沿偏差。表内误差为正向四点的平均绝对误差。

| 起止秒 | 极性 | 正向 / 反向坡段数 | 正向 / 反向最优膝宽 | 硬限幅误差 | 最优膝宽误差 | 默认 0.018 误差 |
|---|---|---:|---:|---:|---:|---:|""")
 for a,b in regions:
  for tag,s,t,r in [('正',1,.70,.734),('负',-1,.54,.570)]:
   y=segment(a,b)*s
   u=flank(y,t,r);v=flank(y[::-1],t,r)
   add(f'| {a}–{b} | {tag} | {u[0]} / {v[0]} | {u[1]:.3f} / {v[1]:.3f} | {u[2]:.4f} | {u[3]:.4f} | {u[4]:.4f} |')
 add("""
最优膝宽对方向敏感，斜坡的自然弯曲、后级滤波及 AAC 涟漪也可能解释其中的改善。无法由现有文件唯一识别真实硬件、各级先后或饱和曲线。反演选择偏保守的 0.018 以减轻对尚未饱和的肩部放大，既保留静态软膝的近似，又避免在平台内部使用发散的逆映射。

`nonlin.restore(x, pos=.70, neg=.54, sr=44100)` 只接收单声道浮点原幅度。进入平台的判定取正负门限各自减去约 0.054，另检查实际峰值。每个候选区的两端用肩部静态逆映射和多步差分估计斜率，再用受限的三次曲线插值。过短、过长、峰值不足、首尾缺少上下文的片段减弱或跳过。校正差值通过 49 点对称窗化滤波器，约束在 12.5 kHz 以内并抑制台阶伪高频。原输入全带旁路叠加。没有总线均衡、自动电平或限幅。输出超过浮点 1.0 很正常，必须在最终定标前保持浮点。

## 原录音前后比较

下面的分贝差以相同数字增益、未对齐响度计算。频带功率用 4096 点 Hann 窗估计。原带无干净参考，频带电平下降不等同于真实失真下降。

| 起止秒 | 直流均值前 / 后 | 输出绝对峰值 | 总 RMS 差 dB | 80–300 Hz | 500–930 Hz | 1450–5200 Hz | 15 kHz 以上 |
|---|---:|---:|---:|---:|---:|---:|---:|""")
 for a,b in regions:
  y=segment(a,b);z=restore(y)
  assert z.shape==y.shape and z.dtype==np.float32 and np.isfinite(z).all()
  delta=frequencies(z)-frequencies(y)
  change=db(np.mean(z*z)/np.mean(y*y))
  add(f'| {a}–{b} | {np.mean(y):+.4f} / {np.mean(z):+.4f} | {max(abs(z)):.3f} | {change:+.2f} | '+' | '.join(f'{v:+.2f}' for v in delta)+' |')
 add("""
候选会明显改变原始频谱重心。缩小差值的混入量或与其他候选等响度比较更稳妥。不要直接按原样转整型或以超出满刻度的声音试听。

## 双音与互调

每个测试 1 秒，双音均为整数 Hz，幅度为 0.70 与 0.665，第二音初相 0.8 弧度。默认模拟上、下限各 +0.734 与 −0.570。若表内指定后加噪声，则为标准差对应数值的高斯白噪声，随机种子 9601，只是稳定性扰动。二阶和三阶互调 IMD 以两基频功率和为参考，求 `|f−g|, f+g, |2f−g|, |2g−f|, 2f+g, 2g+f` 六条谱线功率和的分贝值。理想双音在这些谱线上没有分量。SNR 直接比较模拟前的已知干净波形，未后调增益。二者只适用于模拟。

| 双音 Hz | 膝宽 | 后加噪声 | 原 IMD dBc | 反演 IMD dBc | 原 SNR dB | 反演 SNR dB |
|---|---:|---:|---:|---:|---:|---:|""")
 for f,g in ((653,811),(160,179),(341,463),(127,631),(1121,1793)):
  for w,noise in ((0,0),(.018,0),(.035,.015)):
   u,v,z,h=simulate(f,g,w,noise)
   add(f'| {f} + {g} | {w:.3f} | {noise:.3f} | {u:.2f} | {z:.2f} | {v:.2f} | {h:.2f} |')
 held=np.array([simulate(f,g,w,n,level,rails) for f,g in ((280,603),(176,192),(564,873),(428,710),(256,781)) for w,n in ((0,.012),(.029,.018),(.060,.014)) for level in (.45,.68,.93) for rails in ((.718,.562),(.747,.586))])
 di=held[:,0]-held[:,2];sn=held[:,3]-held[:,1]
 add(f"""
补充 90 组未用来调参的组合。双音 280+603、176+192、564+873、428+710、256+781 Hz，首音幅度 0.45、0.68、0.93，次音幅度取首音的 95%。膝宽与后加噪声标准差分别成对取 0/0.012、0.029/0.018、0.060/0.014。模拟平台改为 +0.718、−0.562 或 +0.747、−0.586，反演仍用默认值。IMD 降幅的中位数为 {np.median(di):.2f} dB，最小 {di.min():.2f} dB，改善 {np.sum(di>0)} 组。SNR 改善中位数为 {np.median(sn):.2f} dB，最小 {sn.min():.2f} dB，改善 {np.sum(sn>0)} 组。模拟仅能说明模型相近时的行为。叠唱、拨弦、礼堂混响和编码误差都超出双音假设。

## 复测

在本目录运行 `python -B assess.py` 可重新生成此报告。脚本使用单线程 NumPy。""")
 v=restore(segment(424,445))
 for a in [424.1,433.96,443.96]:
  y=segment(a,a+.19)
  i=round((a-424)*sr)
  assert np.array_equal(restore(y)[300:-300],v[i+300:i+len(y)-300])
 for n in [0,5,16,448,44100]:
  for level in [-1.,0.,1.]:
   y=np.full(n,level,dtype='f')
   assert np.array_equal(restore(y),y)
 f=(.15*np.sin(2*np.pi*711*np.arange(sr)/sr)).astype('f')
 assert np.array_equal(restore(f),f)
 add('边界复测通过。三处截段含两个内部 10 秒分块点，舍去两侧各 300 个上下文采样后与整段结果逐样本一致。长度 0、5、16、448、44100 的常值输入保持原样，幅度 0.15 的 711 Hz 正弦也保持原样。')
 (d/'非线性反演.md').write_text('\n'.join(result)+'\n',encoding='utf8')
 print('PASS',len(held),'median IMD delta',round(float(np.median(di)),2))
if __name__=='__main__':report()
