import vertexai
# ❗️ .preview 를 제거합니다. 
#    기능이 정식으로 'vertexai.generative_models' 모듈로 이동했을 것입니다.
from vertexai.generative_models import (
    GenerativeModel,
    VideoGenerationConfig  # ⬅️ .preview가 없는 메인 모듈에서 가져옵니다.
)
import time

# --- 1. 사용자님 프로젝트 설정 (완료) ---
PROJECT_ID = "nano-banana-478114"
REGION = "us-central1"
MODEL_ID = "veo-3.1-generate-preview"

# --- 2. 동영상 저장 위치 (GCS 버킷) ---
GCS_OUTPUT_DIR = "gs://lju-veo-outputs/outputs/" 

# --- 3. 동영상 생성 프롬프트 ---
prompt = "비 오는 날 서울 강남역 거리를 걷는 사람들의 시네마틱한 야경, 4K"

# --- 4. Vertex AI 실행 (원래 코드로 복귀) ---
try:
    print(f"Vertex AI 초기화 (Project: {PROJECT_ID})...")
    vertexai.init(project=PROJECT_ID, location=REGION)
    
    print(f"'{MODEL_ID}' 모델 로드 중...")
    model = GenerativeModel(MODEL_ID)
    
    # 5. 생성 옵션 정의 (GCS 버킷 주소 포함)
    print(f"VideoGenerationConfig 설정 (Output: {GCS_OUTPUT_DIR})...")
    generation_config = VideoGenerationConfig(
        gcs_output_directory=GCS_OUTPUT_DIR
        # fps=24, 
        # video_length="short", 
        # aspect_ratio="16:9" 
    )

    print("\n" + "="*50)
    print(f"'{prompt}' 동영상 생성을 요청합니다...")
    print("="*50)

    # 6. 비동기 생성 요청
    response = model.generate_content_async(
        prompt,
        generation_config=generation_config
    )

    print("\n✅ 요청 성공! 작업이 백그라운드에서 시작되었습니다.")
    print("이제 작업이 완료될 때까지 기다립니다 (몇 분 정도 걸릴 수 있습니다)...")

    # 7. 작업 완료 기다리기 (Polling)
    final_result = response.result()

    print("\n🎉 작업 완료!")

    # 8. 결과 확인
    video_uri = final_result.candidates[0].content.parts[0].file_data.file_uri
    print(f"생성된 동영상 GCS 경로: {video_uri}")
    print("\n이제 Google Cloud 콘솔의 GCS 버킷에서 이 파일을")
    print("이재웅님의 'data1/DeepFake/veo' 폴더로 다운로드하세요!")

except Exception as e:
    print(f"\n❌ 오류가 발생했습니다: {e}")