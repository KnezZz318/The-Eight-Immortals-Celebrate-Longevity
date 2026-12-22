from grade import *
def test(t,dest,testfont=False):
 ass='font.ass' if testfont else 'render.ass'
 f=vf()+',setpts=PTS+'+str(t)+'/TB,ass='+ass+',setpts=PTS-STARTPTS'
 if not testfont:f+=',scale=832:624:in_color_matrix=bt709:out_color_matrix=bt601'
 r=sp.run(['ffmpeg','-v','info','-nostdin','-ss',str(t),'-i',str(picture),'-vf',f,'-frames:v','1','-update','1','-y',dest],cwd=d,capture_output=True)
 if r.returncode:print(r.stderr.decode(errors='replace')[-700:]);raise RuntimeError
 print(t,[z.split('fontselect:')[-1] for z in r.stderr.decode(errors='replace').splitlines() if 'fontselect:' in z][:6],flush=True)
if __name__=='__main__':
 if '--fonts' in sys.argv:test(15,'font.png',True)
 for t in (5,60,66,239,435,439,490,695,1002,1014.4):test(t,'check'+str(t)+'.png')
