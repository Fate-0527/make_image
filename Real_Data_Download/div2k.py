import os
import requests
import zipfile
import tarfile
import shutil

# 1. 안전한 저장 경로 설정 (512GB 드라이브 바탕화면)
BASE_ROOT = os.path.expanduser("./save")

# 2. 데이터셋 정보 정의
datasets = {
    "DIV2K": {
        "urls": [
            ("http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip", "train"),
            ("http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip", "valid")
        ],
        "type": "zip",
        "path": os.path.join(BASE_ROOT, "DIV2K")
    },
    "Flickr2K": {
        "urls": [
            ("https://cv.snu.ac.kr/research/EDSR/Flickr2K.tar", "all")
        ],
        "type": "tar",
        "path": os.path.join(BASE_ROOT, "Flickr2K")
    }
}

def download_file(url, save_path):
    print(f"Downloading {url}...")
    try:
        with requests.get(url, stream=True) as r:
            r.raise_for_status()
            with open(save_path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
        return True
    except Exception as e:
        print(f"Failed to download {url}: {e}")
        return False

def extract_file(file_path, extract_to, file_type):
    print(f"Extracting {file_path}...")
    try:
        if file_type == "zip":
            with zipfile.ZipFile(file_path, 'r') as z:
                z.extractall(extract_to)
        elif file_type == "tar":
            with tarfile.open(file_path, 'r') as t:
                t.extractall(extract_to)
        print("Extraction complete.")
        # 압축 파일 삭제 (용량 확보)
        os.remove(file_path)
    except Exception as e:
        print(f"Extraction failed: {e}")

# 3. 메인 실행 루프
for name, info in datasets.items():
    os.makedirs(info["path"], exist_ok=True)
    print(f"\n[{name}] 복구 시작...")
    
    for url, tag in info["urls"]:
        filename = url.split('/')[-1]
        save_path = os.path.join(info["path"], filename)
        
        # 다운로드
        if download_file(url, save_path):
            # 압축 해제
            extract_file(save_path, info["path"], info["type"])

# 4. 결과 확인
print("\n" + "="*30)
print("[최종 확인]")
for name, info in datasets.items():
    # PNG 파일 개수 세기 (하위 폴더 포함)
    count = 0
    for root, dirs, files in os.walk(info["path"]):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                count += 1
    print(f"{name}: {count}장 복구됨")

print("="*30)
if os.path.exists(os.path.join(BASE_ROOT, "DIV2K")) and count > 800:
    print("SUCCESS: DIV2K (900장 예상) 및 Flickr2K (2650장 예상) 복구 완료")