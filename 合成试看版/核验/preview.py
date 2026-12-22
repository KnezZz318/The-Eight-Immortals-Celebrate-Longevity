from mux import *
sections=[(50.4,56.4),(616.4,629.8),(748.6,772.6),(991.92,1022.52)]
def extracts():
 for i,p in enumerate(captions):
  cont=ff('-i',movie,'-map',f'0:s:{i}','-c','copy','-f','ass','-').decode('utf8','replace')
  ref=p.read_text(encoding='utf-8-sig')
  assert Counter(tuple(l) for l in events(cont))==Counter(tuple(l) for l in events(ref))
  assert [l for l in cont.splitlines() if l.startswith('Style:')]==[l for l in ref.splitlines() if l.startswith('Style:')]
  (d/f'captions{i}.ass').write_text(cont,encoding='utf-8-sig')
 print('ASS match x2',flush=True)
def demo():
 inputs=[];fil=[];ls=[]
 for i,(a,b) in enumerate(sections):
  frames=round((b-a)*25); dur=frames/25
  inputs.extend(['-threads','3','-ss',a,'-t',dur+.2,'-i',movie])
  fil.append(f'[{i}:v]trim=end_frame={frames},settb=1/25,setpts=N+{round(a*25)},ass=captions0.ass,setpts=N[v{i}]')
  fil.append(f'[{i}:a]atrim=end_sample={frames*1764},asetpts=N/SR/TB,afade=t=in:d=0.035,afade=t=out:st={dur-.05}:d=0.05[a{i}]')
  ls.append(f'[v{i}][a{i}]')
 fil.append(''.join(ls)+f'concat=n={len(ls)}:v=1:a=1[vout][aout]')
 ff('-n',*inputs,'-filter_complex_threads','4','-filter_complex',';'.join(fil),'-map','[vout]','-map','[aout]','-map_metadata','-1','-map_chapters','-1','-c:v','libx264','-crf','15','-preset','veryfast','-threads','6','-pix_fmt','yuv420p','-color_range','tv','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-r','25','-c:a','aac','-b:a','256k','-movflags','+faststart','-metadata','title=八仙庆寿 · C2 选段，字幕与声音试看',sample)
 p=probe(sample)
 print('finished',[(s['codec_name'],s['start_time'],s['duration'],s.get('nb_frames')) for s in p['streams']],flush=True)
 assert int(p['streams'][0]['nb_frames'])==sum(round((b-a)*25) for a,b in sections)
def exact_sound():
 # Seek on the source FLAC's sample clock rather than rounded MKV millisecond timestamps.
 tmp=d/'sample-precise.mp4'
 args=[];filters=[];streams=''
 for i,(a,b) in enumerate(sections,1):
  n=round((b-a)*44100)
  args.extend(['-ss',a,'-t',round(b-a,3),'-i',audio])
  filters.append(f'[{i}:a]atrim=end_sample={n},asetpts=N/SR/TB,afade=t=in:d=0.035,afade=t=out:st={n/44100-.05:.3f}:d=0.05[a{i}]')
  streams+=f'[a{i}]'
 filters.append(streams+f'concat=n={len(sections)}:v=0:a=1[aa]')
 ff('-n','-i',sample,*args,'-filter_complex',';'.join(filters),'-map','0:v:0','-map','[aa]','-c:v','copy','-c:a','aac','-b:a','256k','-movflags','+faststart',tmp)
 assert all(abs(float(s['duration'])-74)<.002 for s in probe(tmp)['streams'])
 assert tmp.resolve().parent==d and sample.resolve().parent==dest
 tmp.replace(sample)
if __name__=='__main__':
 if '--sync' not in sys.argv:extracts();demo()
 exact_sound()
