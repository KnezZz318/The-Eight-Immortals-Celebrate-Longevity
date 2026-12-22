from level import *
def control(p,makeup,ceiling=-.90,style=1.):
 # Estimate only gain above the true-peak ceiling. The quieter parts retain constant gain.
 req=np.maximum(0,p+makeup-ceiling)
 # The negative and positive window origins anticipate the pluck and release after it.
 def hold(sig,t1,t2):
  left,right=round(t1*.4),round(t2*.4)
  n=left+right+1
  return maximum_filter1d(sig,n,origin=left-n//2,mode='nearest')
 # Smooth lookahead of each stereo peak at two time scales.
 base=gaussian_filter1d(hold(req,55*style,33*style),5*style)
 slow=gaussian_filter1d(hold(req,103*style,67*style),10*style)
 envelope=.78*base+.22*slow
 return makeup-np.maximum(envelope,req)
def trial(p):
 for makeup in [4.35,4.7,5.,5.35,5.7,6.1]:
  g=control(p,makeup)
  print(makeup,'mean dB, sd, max step in 10ms, p10, median, p90, loudest',*np.round([g.mean(),g.std(),abs(g[4:]-g[:-4]).max(),*np.percentile(g,[10,50,90]),(p+g).max()],3))
def render(x,g):
 # One control value per 2.5 ms. Smooth interpolation with no latency or channel drift.
 z=PchipInterpolator(np.arange(len(g)),g)
 for a in range(0,len(x),441000):
  b=min(a+441000,len(x))
  u=np.clip((np.arange(a,b)+.5)/110.25-.5,0,len(g)-1)
  yield x[a:b]*amp(z(u)).astype('f')[:,None]
def meter(file):
 proc=sp.run(['ffmpeg','-v','info','-nostats','-nostdin','-hide_banner','-i',str(file),'-vn','-sn','-af','ebur128=peak=true:framelog=verbose','-f','null','-'],capture_output=True,check=True)
 s=proc.stderr.decode('utf8','replace').split('Summary:')[-1]
 return {k:float(re.search(q+r'\s*([.+0-9-]+)',s).group(1)) for k,q in [('LUFS','I:'),('LRA','LRA:'),('dBTP','Peak:')]}
if __name__=='__main__':trial(peaks(get()))
