"""녹음 받아쓰기 (faster-whisper, GPU). 사용: python transcribe.py 파일.m4a [모델=large-v3-turbo]
결과: 같은 폴더에 <이름>_받아쓰기.txt ([mm:ss] 문장)"""
import os, sys
from faster_whisper import WhisperModel
src = sys.argv[1]
name = sys.argv[2] if len(sys.argv) > 2 else "large-v3-turbo"
m = WhisperModel(name, device="cuda", compute_type="float16")
segs, info = m.transcribe(src, language="ko", beam_size=5, vad_filter=True,
                          initial_prompt="CLP 프로젝트, 360 카메라, 가상 투어, 포인트 클라우드, LingBot, Femto, GPS, 루프 클로징, 교수님 면담")
out = os.path.splitext(src)[0] + "_받아쓰기.txt"
with open(out, "w") as f:
    for s in segs:
        line = f"[{int(s.start // 60):02d}:{int(s.start % 60):02d}] {s.text.strip()}"
        print(line, flush=True); f.write(line + "\n")
print("저장:", out)
