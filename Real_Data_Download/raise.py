import kagglehub
import shutil
import os

# 1. 데이터셋 다운로드 (자동으로 압축 해제됨)
# 처음 받을 땐 시간이 좀 걸리지만, 두 번째부터는 캐시된 경로를 바로 줍니다.
path = kagglehub.dataset_download("mrutyunjaybiswal/raisetiff-uncompressed-images-dataset-x300")

print("데이터셋이 저장된 위치:", path)

# 2. (선택사항) 다운로드된 데이터를 내가 원하는 폴더로 옮기기
# kagglehub은 기본적으로 숨겨진 캐시 폴더(~/.cache/kagglehub/...)에 저장합니다.
# 작업하기 편하게 현재 폴더의 'RAISE_DATA'로 복사하거나 옮기고 싶다면:

destination = "/data1/RAISE"

if not os.path.exists(destination):
    print(f"데이터를 {destination}으로 이동합니다...")
    shutil.move(path, destination) 
    # 혹은 복사를 원하면 shutil.copytree(path, destination)
    print("이동 완료!")
else:
    print(f"{destination} 폴더가 이미 존재합니다.")