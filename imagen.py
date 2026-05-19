import os
import json
import io
import time
from PIL import Image
from tqdm import tqdm
from google import genai
from google.genai import types

# --- [설정 변수] ---
JSON_KEY_PATH = "my-key-file.json"
COCO_JSON_PATH = "/data1/COCO2017/annotations/captions_train2017.json"
OUTPUT_DIR = "/data1/DeepFake/imagen"
PROJECT_ID = "tranquil-tiger-478310-a7"
LOCATION = "us-central1"
MODEL_NAME = "iamgen"
FILE_PREFIX = "imagen"
# ------------------

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = JSON_KEY_PATH

def load_prompts_from_coco_json(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if 'annotations' in data:
            prompts = [item['caption'].strip() for item in data['annotations']]
            print(f"✅ 로드 성공: 총 {len(prompts)}개의 캡션을 가져왔습니다.")
            return prompts
        else:
            print("❌ JSON 구조 오류")
            return None
    except Exception as e:
        print(f"❌ 오류 발생: {e}")
        return None

if __name__ == "__main__":
    prompt_list = load_prompts_from_coco_json(COCO_JSON_PATH)
    if prompt_list is None: exit()

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"📂 저장 폴더 확인: {OUTPUT_DIR}")

    try:
        client = genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)
    except Exception as e:
        print(f"❌ 클라이언트 연결 오류: {e}")
        exit()

    print(f"📌 생성 시작... (모델: {MODEL_NAME})")
    print("⏳ 16번부터 시작합니다. (429 에러 시 무한 재시도)")
    
    for i, prompt in enumerate(tqdm(prompt_list, desc="🖼️ 생성 중")):
        
        # ==========================================
        # [수정됨] 0~15번은 건너뛰고 16번부터 시작
        if i < 16: 
            continue
        # ==========================================

        if not prompt: continue

        file_name = f"{FILE_PREFIX}_{i:06d}.png"
        save_path = os.path.join(OUTPUT_DIR, file_name)

        # 혹시 이미 만들어진 파일이 있다면 건너뜀 (안전장치)
        if os.path.exists(save_path):
            continue

        # 무한 재시도 루프 (성공할 때까지)
        while True:
            try:
                response = client.models.generate_content(
                    model=MODEL_NAME,
                    contents=[prompt],
                    config=types.GenerateContentConfig()
                )

                image_saved = False
                for part in response.parts:
                    if part.inline_data is not None:
                        image = Image.open(io.BytesIO(part.inline_data.data))
                        image.save(save_path)
                        image_saved = True
                        
                        tqdm.write(f"👉 생성 성공: {file_name}")
                        time.sleep(5) # 성공 후 5초 휴식
                        break 
                
                if image_saved:
                    break # 성공했으니 while 탈출 -> 다음 번호(i+1)로 이동
                
                else:
                    # 이미지가 없는 경우 (모델 거부 등)
                    fail_reason = "Unknown"
                    if response.parts and response.parts[0].text:
                        fail_reason = response.parts[0].text
                    
                    tqdm.write(f"⚠️ 생성 실패(이미지 없음): {fail_reason}")
                    with open(os.path.join(OUTPUT_DIR, "error_log.txt"), "a") as err_f:
                        err_f.write(f"Index {i} Failed: {prompt}\n")
                    break # 재시도해도 안 될 테니 탈출

            except Exception as e:
                error_msg = str(e)
                
                # 429 에러(할당량 초과)는 무조건 재시도
                if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
                    tqdm.write(f"⏳ 할당량 초과(429) - {file_name}. 30초 후 다시 시도합니다...")
                    time.sleep(30)
                    # continue 없이 루프 돌면 다시 try 실행됨
                else:
                    # 그 외 에러는 포기하고 넘어감
                    tqdm.write(f"❌ 기타 에러 (Index {i}): {error_msg}")
                    with open(os.path.join(OUTPUT_DIR, "error_log.txt"), "a") as err_f:
                        err_f.write(f"Index {i} Error: {error_msg}\n")
                    break

    print("\n🎉 모든 작업이 완료되었습니다.")