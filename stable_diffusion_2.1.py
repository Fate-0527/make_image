import os
import json
import torch
from diffusers import StableDiffusionPipeline
from tqdm import tqdm
from huggingface_hub import login # ⬅️ [추가] 로그인 모듈

# --- 🔐 [필수] Hugging Face 로그인 ---
# 환경변수 HF_TOKEN에 본인의 토큰을 설정해주세요. (Read 권한 권장)
# 토큰 발급: https://huggingface.co/settings/tokens
hf_token = os.environ.get("HF_TOKEN")
if hf_token:
    login(token=hf_token)
else:
    print("⚠️ HF_TOKEN이 설정되지 않아 Hugging Face 로그인을 건너뜁니다.")
# --- 설정 변수 ---
# ⚠️ 수정됨: 사진 속 경로를 기반으로 COCO JSON 파일 경로를 지정했습니다.
# 보통 annotations 폴더 안에 'captions_train2017.json' 이름으로 있습니다.
# 만약 파일명이 다르다면 이 부분을 수정해주세요.
json_file_path = "/data1/COCO2017/annotations/captions_train2017.json"

# 모델을 미리 저장해 둔 경로
model_path =  "stabilityai/stable-diffusion-2-1"
# 이미지를 저장할 출력 디렉터리 경로
output_dir = "/data1/DeepFake/std_2.1"
# 파일명 접두사
file_prefix = "std_2.1_"

# --- 1. JSON 파일 읽기 (Loading) ---
def load_prompts_from_coco_json(file_path):
    """COCO 형식의 JSON 파일을 읽어 캡션(프롬프트) 리스트를 반환합니다."""
    try:
        print(f"📂 JSON 파일 로드 중...: {file_path}")
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        # COCO 데이터셋 구조: data['annotations'] 리스트 안에 'caption' 키가 있음
        if 'annotations' in data:
            prompts = [item['caption'].strip() for item in data['annotations']]
            print(f"✅ 로드 성공: 총 {len(prompts)}개의 캡션을 가져왔습니다.")
            return prompts
        else:
            print("❌ JSON 구조가 예상과 다릅니다. ('annotations' 키를 찾을 수 없음)")
            return None
            
    except FileNotFoundError:
        print(f"❌ 파일을 찾을 수 없습니다: {file_path}")
        print("👉 경로에 'captions_train2017.json' 파일이 있는지 확인해주세요.")
        return None
    except Exception as e:
        print(f"❌ 오류 발생: {e}")
        return None

# --- 메인 실행 ---
# 1. 프롬프트 리스트 로드 (JSON 함수 사용)
prompt_list = load_prompts_from_coco_json(json_file_path)

if prompt_list is not None:
    # 출력 디렉터리 생성 확인
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"📂 출력 디렉터리 생성: {output_dir}")

    total_count = len(prompt_list)
    print(f"📌 총 {total_count}개의 프롬프트로 이미지 생성을 시작합니다.")

    # 2. 모델 로드
    try:
        pipe = StableDiffusionPipeline.from_pretrained(model_path, torch_dtype=torch.float16)
        pipe = pipe.to("cuda")
        # 속도 최적화를 위한 xformers (설치되어 있다면 활성화 추천)
        # pipe.enable_xformers_memory_efficient_attention() 
    except Exception as e:
        print(f"❌ 모델 로드 오류: {e}")
        exit()

    # 3. 전체 프롬프트를 순회하며 이미지 생성
    for i, prompt in enumerate(tqdm(prompt_list, desc="🖼️ 이미지 생성 중")):
        
        if not prompt:
            continue

        try:
            # Stable Diffusion 이미지 생성
            image = pipe(prompt).images[0]
            
            # 이미지 저장
            # 덮어쓰기를 방지하기 위해 인덱스를 파일명에 포함
            file_name_png = f"{file_prefix}_{i:06d}.png" # 10만개 이상일 수 있으므로 6자리 확보
            file_path_png = os.path.join(output_dir, file_name_png)
            
            image.save(file_path_png)

        except Exception as e:
            print(f"\n⚠️ {i+1}번째 이미지 생성 중 오류: {e}")
            continue

    print(f"\n🎉 생성 완료. 저장 위치: **{output_dir}**")
