from bench import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,fontManager
from matplotlib.ticker import MaxNLocator
from scipy.signal import welch
from guard import load,dest
font='C:/Windows/Fonts/msyh.ttc'
fontManager.addfont(font)
plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':'#655D55','ytick.color':'#655D55','axes.facecolor':'#FAF9F6','figure.facecolor':'#FAF9F6','font.size':11,'legend.frameon':False})
print('READY figures',flush=True)
g=next(z for z in artificial() if z[:3]==('Mixed',36,'hard'))
ref,y=g[3:];result=methods(y);recovered=result['Consensus']
fig,axs=plt.subplots(3,1,figsize=(11,10))
fig.subplots_adjust(left=.09,right=.965,top=.839,bottom=.084,hspace=.78)
fig.text(.068,.945,'八仙庆寿　/　波形重建的证据与边界',color='#2d3730',size=21,weight='bold')
fig.text(.07,.907,'上图有已知参考，下面两图来自实录。所有方法沿用相同时标。',color='#686159',size=11)
colors=['#253733','#BA4C38','#327894','#9D7841']
for ax in axs:ax.grid(color='#E4DED5',lw=.65);ax.set_axisbelow(True)
ax=axs[0]
# Preselected center of the 1 s mixture, away from boundaries.
k=slice(22050,22050+520);t=np.arange(520)*1000/r
for i,(z,label) in enumerate([(ref,'模拟过载前'),(y,'硬削波后'),(recovered,'多法中值估计')]):
 ax.plot(t,z[k],color=colors[i],lw=[2.2,1.65,1.8][i],linestyle=['-','--','-'][i],label=label)
ax.set_xlim(0,t[-1]);ax.set_ylabel('幅度');ax.set_xlabel('毫秒')
ax.set_title('01   人工损坏  /  混合素材，36% 硬削波',loc='left',fontsize=14,pad=13);ax.legend(loc='lower right',bbox_to_anchor=(1,1),ncol=3,fontsize=9)
ax=axs[1];a=695
for i,(key,label) in enumerate([('current','成片 A'),('Guarded','保守重建 B'),('Consensus','多法中值')]):
 x=load(a,key).mean(1);z=x[int(7.15*r):int(9.32*r)]
 f,p=welch(z,r,nperseg=32768,noverlap=24576)
 j=(f>=118)&(f<=895)
 ax.plot(f[j],10*np.log10(1e-14+p[j]),color=colors[i],lw=[2.7,1.75,1.1][i],label=label)
ax.set_xlim(118,895);ax.set_ylim(-78,-13);ax.set_ylabel('dB / Hz');ax.set_xlabel('频率（Hz）')
ax.set_title('02   “驻”尾长音  /  11:42.15 至 11:44.32',loc='left',fontsize=14,pad=13);ax.legend(loc='lower right',bbox_to_anchor=(1,1),ncol=3,fontsize=9)
ax=axs[2]
data=list(csv.reader((dest/'各版实测.csv').read_text(encoding='utf-8-sig').splitlines()))[1:]
for i,(key,label) in enumerate([('current','成片 A'),('Guarded','保守重建 B'),('Consensus','多法中值')]):
 v=[float(z[4]) for z in data if z[2]==key];x=np.arange(3)+.245*(i-1)
 bars=ax.bar(x,v,width=.21,color=colors[i],label=label);ax.bar_label(bars,fmt='%.2f',padding=3,size=10)
ax.set_ylim(0,3.25);ax.set_ylabel('起伏有效值（dB）')
ax.set_xticks(range(3),['07:04–07:25   叠断桥','11:35–11:45   倒推船','16:53–17:02   岔曲尾'])
ax.set_title('03   强弱起伏  /  1.6–4.2 kHz 内的 3–11 Hz 调制',loc='left',fontsize=13,pad=13)
ax.legend(loc='lower right',bbox_to_anchor=(1,1),ncol=3,fontsize=9)
fig.text(.081,.019,'起伏读数同时包含唱腔、拍频、板点和失真，不能单独作为音质评分。实录没有过载前的波形可供比对。',size=10,color='#655d55')
fig.savefig(dest/'重建对照.png',dpi=132)
print('DONE')
