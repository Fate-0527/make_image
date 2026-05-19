import os

# 1. [중요] KaggleHub가 다운로드 받을 기본 위치(캐시)를 변경합니다.
# 이 코드는 반드시 kagglehub를 import 하기 전이나, 적어도 download 함수 실행 전에 있어야 합니다.
os.environ['KAGGLEHUB_CACHE'] = "/data1/kaggle_cache"

import kagglehub
import shutil

print("🚀 LSDIR 데이터셋 다운로드를 시작합니다... (/data1 디스크 사용)")

# 2. 데이터셋 다운로드
# 이제 홈 폴더가 아니라 '/data1/kaggle_cache/...' 에 다운로드됩니다.
path = kagglehub.dataset_download("youssefalkashef/lsdir-image-restoration")

print(f"✅ 다운로드 완료! 저장된 캐시 경로: {path}")

# 3. 최종 작업 폴더로 이동 (원하는 이름으로 깔끔하게 정리)
destination = "/data1/LSDIR"

if not os.path.exists(destination):
    print(f"📦 데이터를 {destination} 으로 이동(Rename) 중...")
    
    # 같은 디스크(/data1) 내에서의 이동이므로 '잘라내기-붙여넣기'처럼 순식간에 끝납니다.
    shutil.move(path, destination)
    
    print("🎉 이동 완료! 이제 바로 사용하시면 됩니다.")
else:
    print(f"⚠️ 주의: {destination} 폴더가 이미 존재합니다.")
    print(f"파일은 여전히 다음 경로에 있습니다: {path}")