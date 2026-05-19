# DeepFake Dataset Download Repository

본 저장소는 연구에 필요한 다양한 공개 데이터셋(Real Data)을 다운로드하고 전처리하기 위한 스크립트들을 모아놓은 리포지토리입니다.

## 📂 디렉터리 구조 및 설명 (Directory Structure)

1. **`Real_Data_Download/` (실제 데이터 다운로드 스크립트)**
   - 다양한 공개 고화질 이미지 데이터셋을 자동으로 다운로드하거나 전처리하기 위한 파이썬 스크립트 모음입니다:
     - `clic.py`: CLIC (Challenge on Learned Image Compression) 데이터셋 다운로드.
     - `div2k.py`: DIV2K (DIVerse 2K resolution image) 데이터셋 다운로드.
     - `flickr2k.py`: Flickr2K 데이터셋 다운로드.
     - `lsdir.py` & `extract_lsdir.py`: LSDIR (Large-Scale Dataset for Image Restoration) 다운로드 및 프레임 추출.
     - `raise.py`: RAISE (Raw Images for System Evaluation) 데이터셋 다운로드.

---

## 🛠 Git 관리 및 정리 정책 (Git Management Policy)

데이터셋 다운로드 시 저장소 크기가 비대해지는 것을 방지하기 위해 다음과 같이 정리되었습니다:

1. **대용량 이미지 파일 및 아카이브 제외 (`.gitignore`)**:
   - 다운로드된 이미지 파일 형식 (`*.png`, `*.jpg`, `*.jpeg`, `*.tif` 등) 전체 제외.
   - 다운로드된 압축 파일 형식 (`*.zip`, `*.tar`, `*.gz` 등) 전체 제외.
2. **원격 저장소 설정**:
   - 본 리포지토리는 원격 저장소 `https://github.com/Fate-0527/DeepFake__Dataset.git`에 업로드하도록 설정되어 있습니다.
