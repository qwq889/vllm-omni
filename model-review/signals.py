from pathlib import Path
import numpy as np,subprocess as sp,csv,imageio_ffmpeg as ff
rows=[]
for p in sorted(Path('.').glob('*.mp4')):
 def dec(s):
  return sp.check_output([ff.get_ffmpeg_exe(),'-loglevel','error','-i',str(p)]+s.split()+['-'])
 v=np.frombuffer(dec('-pix_fmt gray -f rawvideo'),np.uint8).reshape(125,256,448).astype('f')
 dx=np.mean(abs(np.diff(v,axis=0)),axis=(1,2))
 a=np.frombuffer(dec('-ar 44100 -ac 2 -f f32le'),'<f4').reshape(-1,2)[:441000]
 rms=10*np.log10((a.reshape(100,4410,2)**2).mean((1,2))+1e-18)
 x=a.mean(axis=1);spec=abs(np.fft.rfft(x.reshape(100,-1)*np.hanning(4410),axis=1))**2
 bands=spec[:,50:450];tonal=np.max(bands,axis=1)/np.sum(bands,axis=1)
 ix=np.argsort(tonal)[-8:]
 if 'city' in p.stem:print(p.stem,'tone',[(int(i),int(np.argmax(bands[i])*10+500),round(float(tonal[i]),2)) for i in ix])
 if 'sea' in p.stem:print(p.stem,'rms peak per sec',np.round(rms.reshape(10,-1).max(1),1))
 rows.append(dict(id=p.stem,peak=abs(a).max(),rms_dbfs=10*np.log10((a*a).mean()),min_100ms_dbfs=rms.min(),max_100ms_dbfs=rms.max(),peak_time_s=np.argmax(rms)/10,clipped=int((abs(a)>=1).sum()),silent_100ms=int((rms<-80).sum()),frame_change_mean=dx.mean(),peak_frame_change=dx.max(),peak_frame_s=(np.argmax(dx)+1)/12.5,identical_frames=int((dx==0).sum())))
with open('signals.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
