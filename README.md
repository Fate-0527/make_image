# DeepFake Dataset & Generation Repository

본 저장소는 딥페이크 이미지 탐지 실험을 위한 합성 이미지 생성(Generation) 스크립트와 연구에 필요한 다양한 공개 데이터셋(Real Data)을 다운로드하고 전처리하는 스크립트들을 포함하고 있는 리포지토리입니다.

## 📂 디렉터리 구조 및 설명 (Directory Structure)

1. **`Real_Data_Download/` (실제 데이터 다운로드 스크립트)**
   - 다양한 공개 고화질 이미지 데이터셋을 자동으로 다운로드하거나 전처리하기 위한 파이썬 스크립트 모음입니다:
     - `clic.py`: CLIC (Challenge on Learned Image Compression) 데이터셋 다운로드.
     - `div2k.py`: DIV2K (DIVerse 2K resolution image) 데이터셋 다운로드.
     - `flickr2k.py`: Flickr2K 데이터셋 다운로드.
     - `lsdir.py` & `extract_lsdir.py`: LSDIR (Large-Scale Dataset for Image Restoration) 다운로드 및 프레임 추출.
     - `raise.py`: RAISE (Raw Images for System Evaluation) 데이터셋 다운로드.

2. **루트 폴더 (합성 이미지 생성 스크립트 - Make Image)**
   - COCO 캡션을 사용해 디퓨전 및 이미지 생성 모델(Stable Diffusion, FLUX, OpenJourney, Imagen/Veo, CogVideo, Nano Banana/Gemini)로 가짜 이미지 도메인을 구축하는 스크립트입니다:
     - `stable_diffusion_*.py`: Stable Diffusion 계열 생성 스크립트.
     - `flux_*.py`: FLUX 생성 스크립트.
     - `openjourney.py`: OpenJourney 생성 스크립트.
     - `imagen.py`: Imagen/Vertex AI 생성 스크립트.
     - `veo.py`: Veo 생성 스크립트.
     - `cogvideo.py`: CogVideo 생성 스크립트.
     - `run_nano_banana.py`: Nano Banana/Gemini 이미지 생성 스크립트.
     - `export_captions_to_excel.py`: COCO 캡션 엑셀 내보내기 유틸리티.
     - `image_align.py`: 이미지 정렬 유틸리티.
     - `random_compression.py`: 압축/노이즈 보강 유틸리티.
     - `captions_train2017.xlsx`: COCO 캡션 테이블 파일.

---

## 🛠 Git 관리 및 정리 정책 (Git Management Policy)

저장소 크기를 슬림하게 유지하고 보안을 지키기 위해 다음과 같이 정리되었습니다:

1. **대용량 이미지 파일 및 아카이브 제외 (`.gitignore`)**:
   - 다운로드되거나 생성된 이미지 파일 형식 (`*.png`, `*.jpg`, `*.jpeg`, `*.tif` 등) 전체 제외.
   - 다운로드된 압축 파일 형식 (`*.zip`, `*.tar`, `*.gz` 등) 전체 제외.
2. **비밀 키 및 로컬 자격 증명 제외**:
   - API 키, 서비스 계정 JSON 파일, Hugging Face 토큰은 절대 커밋하지 마세요.
   - Hugging Face 토큰 설정: `export HF_TOKEN="your_huggingface_token"`
   - Google/Vertex AI의 경우 `GOOGLE_APPLICATION_CREDENTIALS` 환경변수를 로컬 서비스 계정 JSON 키 파일로 설정하세요 (해당 JSON 키 파일은 자동으로 Git에서 제외됩니다).
