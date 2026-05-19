import os
import json
import torch
from diffusers import FluxPipeline
from tqdm import tqdm

# --- [설정 변수] ---
json_file_path = "/data1/COCO2017/annotations/captions_train2017.json"
output_dir = "/data1/DeepFake/FAKE/test_flux_repeat" # 결과를 따로 저장하기 위해 폴더명 변경
CACHE_DIR = "/data1/huggingface_cache"
model_path = "black-forest-labs/FLUX.1-dev"
file_prefix = "flux_dev_repeat"

# 분석을 위해 사용할 특정 프롬프트의 인덱스
TARGET_PROMPT_INDEX = 0 
# 반복 생성할 이미지 수
REPEAT_COUNT = 5

def load_prompts(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if 'annotations' in data:
            return [item['caption'].strip() for item in data['annotations']]
    except Exception as e:
        print(f"Error: {e}")
        return None

if __name__ == "__main__":
    # 1. 프롬프트 로드
    prompts = load_prompts(json_file_path)
    if not prompts: exit()

    # 분석할 하나의 프롬프트 선택
    prompt = prompts[TARGET_PROMPT_INDEX]
    if not prompt:
        print("프롬프트가 비어있습니다.")
        exit()

    # 폴더 생성
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"📌 FLUX 반복 생성 시작 (생성 횟수: {REPEAT_COUNT})")
    print(f"🎯 선택된 프롬프트: {prompt}")
    print(f"📂 모델 저장 경로: {output_dir}")

    try:
        # ⭐️ 메모리 최적화 유지
        pipe = FluxPipeline.from_pretrained(
            model_path, 
            torch_dtype=torch.bfloat16,
            token=True,
            cache_dir=CACHE_DIR,
            low_cpu_mem_usage=True 
        )
        # VRAM 관리 자동화
        pipe.enable_model_cpu_offload() 
    except Exception as e:
        print(f"❌ 모델 로드 실패: {e}")
        exit()

    # ⭐️ 2. 동일한 프롬프트로 5번 반복 생성
    for i in tqdm(range(REPEAT_COUNT), desc="Generating"):
        # 다른 이미지를 얻기 위해 각각 다른 시드(seed) 적용
        seed = i 
        
        # 파일명 생성 (예: flux_dev_repeat_idx000000_seed0.png)
        filename = f"{file_prefix}_idx{TARGET_PROMPT_INDEX:06d}_seed{seed}.png"
        filepath = os.path.join(output_dir, filename)
        
        # 이미 존재하면 건너뛰기
        if os.path.exists(filepath): continue

        try:
            image = pipe(
                prompt,
                height=1024,
                width=1024,
                guidance_scale=3.5,
                num_inference_steps=50,
                max_sequence_length=512,
                # 시드를 다르게 주어 AI가 동일한 프롬프트에 대해 다른 변형을 주도록 설정
                generator=torch.Generator("cpu").manual_seed(seed) 
            ).images[0]
            image.save(filepath)
        except Exception as e:
            print(f"Error ({i}): {e}")
            continue
