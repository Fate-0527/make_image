import os
import json
import io
import time
import glob
from PIL import Image
from tqdm import tqdm
from google import genai
from google.genai import types

# --- [설정 변수] ---
JSON_KEY_PATH = "my_json.json"
COCO_JSON_PATH = "/data1/COCO2017/annotations/captions_train2017.json"
OUTPUT_DIR = "/data1/DeepFake/FAKE/nano_banana"
PROJECT_ID = "dulcet-helper-478309-q4"
LOCATION = "us-central1"
MODEL_NAME = "gemini-2.5-flash-image"
FILE_PREFIX = "nano_banana"

# ⭐️ 시작 인덱스 (여기서부터 시작합니다)
START_INDEX = 2334 

# ⭐️ 목표 생성 개수 (총 파일 개수가 이 숫자가 되면 멈춥니다)
TARGET_COUNT = 10000 
# ------------------

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = JSON_KEY_PATH

def load_prompts_from_coco_json(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if 'annotations' in data:
            prompts = [item['caption'].strip() for item in data['annotations']]
            print(f"✅ JSON 로드 성공: 총 {len(prompts)}개의 캡션 확보")
            return prompts
        else:
            print("❌ JSON 구조 오류")
            return None
    except Exception as e:
        print(f"❌ 오류 발생: {e}")
        return None

def get_current_png_count(directory):
    """현재 디렉토리에 있는 .png 파일 개수를 셉니다."""
    if not os.path.exists(directory):
        return 0
    # glob을 사용하여 png 파일만 빠르게 카운트
    return len(glob.glob(os.path.join(directory, "*.png")))

if __name__ == "__main__":
    # 1. 프롬프트 로드
    prompt_list = load_prompts_from_coco_json(COCO_JSON_PATH)
    if prompt_list is None: exit()

    # 2. 저장 폴더 생성
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"📂 저장 폴더 생성: {OUTPUT_DIR}")

    # 3. 현재 상태 확인
    current_count = get_current_png_count(OUTPUT_DIR)
    print(f"📊 현재 저장된 이미지: {current_count}장 / 목표: {TARGET_COUNT}장")

    if current_count >= TARGET_COUNT:
        print("🎉 이미 목표 개수를 달성했습니다! 작업을 종료합니다.")
        exit()

    # 4. 클라이언트 연결
    try:
        client = genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)
    except Exception as e:
        print(f"❌ 클라이언트 연결 오류: {e}")
        exit()

    print(f"📌 생성 시작... (시작 인덱스: {START_INDEX}, 남은 개수: {TARGET_COUNT - current_count}장)")

    # 5. 생성 루프 (수정됨: START_INDEX 부터 시작)
    # range를 사용하여 1540번부터 끝까지 순회합니다.
    for i in tqdm(range(START_INDEX, len(prompt_list)), desc="🖼️ 진행 중"):
        
        prompt = prompt_list[i] # 해당 인덱스의 프롬프트 가져오기

        # [종료 조건] 실시간으로 개수 체크
        if current_count >= TARGET_COUNT:
            print(f"\n🚀 목표 개수 {TARGET_COUNT}장을 달성했습니다. 종료합니다.")
            break

        if not prompt: continue

        # 파일명 결정 (인덱스 i는 1540부터 시작하므로 파일명도 1540부터 생성됨)
        file_name = f"{FILE_PREFIX}_{i:06d}.png"
        save_path = os.path.join(OUTPUT_DIR, file_name)

        # ⭐️ [핵심] 이미 존재하는 파일이면 건너뛰기 (Resume 기능)
        if os.path.exists(save_path):
            continue

        # --- API 호출 및 재시도 로직 ---
        while True:
            try:
                response = client.models.generate_content(
                    model=MODEL_NAME,
                    contents=[prompt],
                    config=types.GenerateContentConfig()
                )

                image_saved = False
                if response.parts:
                    for part in response.parts:
                        if part.inline_data is not None:
                            image = Image.open(io.BytesIO(part.inline_data.data))
                            image.save(save_path)
                            image_saved = True
                            
                            current_count += 1 # 카운트 증가
                            # tqdm.write(f"👉 성공({current_count}/{TARGET_COUNT}): {file_name}")
                            
                            # 속도 조절 (너무 빠르면 429 에러 자주 뜸)
                            time.sleep(2) 
                            break 
                
                if image_saved:
                    break # while True 탈출 -> 다음 프롬프트로
                else:
                    # 이미지가 안 넘어온 경우 (보안 필터 등)
                    fail_reason = "No Image Data"
                    if response.parts and response.parts[0].text:
                        fail_reason = response.parts[0].text
                    
                    tqdm.write(f"⚠️ 거부됨(Index {i}): {fail_reason}")
                    # 이 프롬프트는 포기하고 다음으로 넘어감 (break while)
                    break 

            except Exception as e:
                error_msg = str(e)
                
                # 429 (Too Many Requests) 또는 할당량 초과 시 대기
                if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
                    tqdm.write(f"⏳ 할당량 초과. 30초 대기 후 재시도합니다... (현재 {current_count}장)")
                    time.sleep(30)
                    # continue가 없어도 while True라서 다시 try로 감
                else:
                    # 그 외 알 수 없는 에러는 로그 남기고 건너뜀
                    tqdm.write(f"❌ 에러 발생 (Index {i}): {error_msg}")
                    break

    print("\n🎉 모든 작업이 완료되었습니다.")