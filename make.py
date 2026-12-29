"""python3 make.py  ->  a-fabric-is-a-score.mp4 (7 s, 1080x1920, 30 fps)"""
import subprocess, sys, numpy as np
from scipy.io import wavfile
START = 100                     # the loop is opened at this frame, in the middle of the action
py = sys.executable
subprocess.run([py, 'loom.py'], check=True)
jobs = [subprocess.Popen([py, 'draw.py', str(a), str(b)]) for a, b in ((START, 210), (0, START))]
if any(j.wait() for j in jobs): sys.exit('render failed')
sr, a = wavfile.read('a.wav'); a = np.roll(a, -START * sr // 30, 0).astype(float)
a[:30] *= np.linspace(0, 1, 30)[:, None]; a[-60:] *= np.linspace(1, 0, 60)[:, None]
wavfile.write('cut.wav', sr, a.astype(np.int16))
open('list.txt', 'w').write(f'file p{START}.mp4\nfile p0.mp4\n')
subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'concat', '-i', 'list.txt', '-i', 'cut.wav', '-map', '0:v', '-map', '1:a', '-c:v', 'copy',
    '-af', 'lowpass=f=15000,volume=-1.5dB,aresample=176400,alimiter=limit=0.55:attack=2:release=50:level=false,aresample=44100',
    '-c:a', 'aac', '-b:a', '320k', '-shortest', '-movflags', '+faststart', 'a-fabric-is-a-score.mp4'], check=True)
print('done: a-fabric-is-a-score.mp4')
