from pathlib import Path
import collections,csv,hashlib,json,subprocess,statistics as st,math,re,sys
import numpy as np
root=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def writecsv(name,data):
 with (root/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def decode(f,args):
 return subprocess.check_output(['ffmpeg','-nostdin','-v','error','-xerror','-i',str(f)]+args.split()+['-'])
def signals(f):
 v=decode(f,'-map 0:v:0 -pix_fmt rgb24 -f rawvideo')
 a=decode(f,'-map 0:a:0 -ar 44100 -ac 2 -f f32le')
 assert len(v)==448*256*3*125 and len(a)>=441000*8
 return np.frombuffer(v,dtype=np.uint8),np.frombuffer(a,dtype='<f4').astype(np.float64)[:882000]
def qa(a,b):
 v,x=signals(a);w,y=signals(b)
 mse=np.mean(np.square(v.astype(np.float32)-w),dtype=np.float64)
 power=lambda t:np.mean(t*t)
 db=lambda z:float(10*np.log10(z))
 p=subprocess.run(['ffmpeg','-nostdin','-v','info','-xerror','-i',str(a),'-i',str(b),'-filter_complex','[0:v]format=gbrp[v0];[1:v]format=gbrp[v1];[v0][v1]ssim','-an','-f','null','-'],capture_output=True,text=True,check=True)
 ssim=float(re.findall(r'All:([0-9.]+)',p.stderr)[-1])
 return dict(mae=float(np.mean(np.abs(v.astype(np.int16)-w))),byte_equal=sha(a)==sha(b),rgb_equal=np.array_equal(v,w),audio_equal=np.array_equal(x,y),psnr_db=db(255**2/mse) if mse else 'inf',ssim_rgb=ssim,audio_snr_db=db(power(x)/power(x-y)) if power(x-y) else 'inf',delta_rms_db=db(power(y)/power(x)))

for g in 'BCDEFG':
 for scene in (['panda'] if g=='G' else ['panda','city','sea']):
  print(g,scene,qa(root/'out'/'A'/(scene+'.mp4'),root/'out'/g/(scene+'.mp4')))
