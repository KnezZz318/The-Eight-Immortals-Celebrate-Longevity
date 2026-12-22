from mastering import *
from scipy.signal import butter,sosfiltfilt
y=excerpt(master,start,stop)
z=apply(y,1.015)
m=z-y
l=lambda m,f:sosfiltfilt(butter(3,f,fs=sr,output='sos'),m,axis=0)
t=start+np.arange(len(m))[:,None]/sr
shape=lambda a,b:.5-.5*np.cos(np.pi*np.clip((t-a)/(b-a),0,1))
body=shape(763.94,764.44)*(1-shape(766.58,767.1))
tail=shape(766.7,767.2)*(1-shape(769.40,770.15))
# Upper-band comparison, leave voice pitch and timing alone.
hi=l(m,8350)-l(m,3850)
md=l(m,2170)-l(m,750)
x=z+(.62*body+.18*tail)*hi-.09*body*md
e,report=bound(y,x.astype('f'))
print(measure_piece(e).tolist()[2:4])
audition(dirp/'试听E.flac',e[3*sr:-sr])
q=excerpt(master,750,781).copy()
for tag,part in [('改',decode(previewpath)*amp(4.6)),('亮',e[3*sr:-sr])]:
 v=q.copy()
 v[9*sr:24*sr]=part
 pieces=[v[round((i-750)*sr):round((i-750+3.8)*sr)].copy() for i in [751.85,763.93,775.89]]
 for r in pieces:
  r[:441]*=np.linspace(0,1,441)[:,None];r[-441:]*=np.linspace(1,0,441)[:,None]
 write(dirp/(tag+'过门比照.flac'),np.vstack(pieces),-5)
print('DONE')
