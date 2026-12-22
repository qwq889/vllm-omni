from pathlib import Path
import csv,math,sys,hashlib,subprocess,os,re
import numpy as np
D=Path(__file__).resolve().parent
orig=D.parent/'originals'
try:
 import imageio_ffmpeg
 ff=imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:ff='ffmpeg'
def decode(p,fmt):
 return subprocess.check_output([ff,'-nostdin','-loglevel','error','-xerror','-i',str(p),*fmt.split(),'-'])
def read(p):
 v=np.frombuffer(decode(p,'-map 0:v:0 -pix_fmt rgb24 -f rawvideo'),np.uint8).reshape(125,256,448,3)
 x=np.frombuffer(decode(p,'-map 0:a:0 -ar 44100 -ac 2 -f f32le'),'<f4').reshape(-1,2)[:441000].astype(np.float64)
 assert x.shape==(441000,2) and np.isfinite(x).all()
 return v,x
def compare(a,b,v,x):
 w,y=read(b)
 power=lambda t:np.mean(t*t,dtype=np.float64)
 db=lambda q:10*math.log10(q)
 p=subprocess.run([ff,'-nostdin','-v','info','-xerror','-i',str(a),'-i',str(b),'-filter_complex','[0:v]format=gbrp[v0];[1:v]format=gbrp[v1];[v0][v1]ssim','-an','-f','null','-'],capture_output=True,check=True)
 ssim=float(re.findall(rb'All:([0-9.]+)',p.stderr)[-1])
 psnr=db(255**2/power(v.astype(np.float32)-w));snr=db(power(x)/power(x-y))
 return dict(psnr_db=psnr,ssim_rgb=ssim,snr_db=snr,delta_rms_db=db(power(y)/power(x)),video_pass=psnr>=30 and ssim>=.95,audio_pass=snr>=20,joint_pass=psnr>=30 and ssim>=.95 and snr>=20,sha256=hashlib.sha256(b.read_bytes()).hexdigest())
rows=[]
for scene in ['panda','city','sea']:
 a=orig/'A'/(scene+'.mp4')
 v,x=read(a)
 for g in 'BCDG':
  b=orig/g/(scene+'.mp4')
  rows.append(dict(scene=scene,group=g,**compare(a,b,v,x)))
  print(scene,g,*[round(rows[-1][key],4) for key in ['psnr_db','ssim_rgb','snr_db']],flush=True)
with (D/'recomputed.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
