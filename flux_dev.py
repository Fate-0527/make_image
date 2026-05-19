import os
import json
import torch
from diffusers import FluxPipeline
from tqdm import tqdm

# --- [설정 변수] ---
json_file_path = "/data1/COCO2017/annotations/captions_train2017.json"
output_dir = "/data1/DeepFake/FAKE/test_flux"
CACHE_DIR = "/data1/huggingface_cache"
model_path = "black-forest-labs/FLUX.1-dev"
file_prefix = "flux_dev"

# ⭐️ 시작 인덱스 (여기서부터 생성 시작)
START_INDEX = 0


# ⭐️ 목표 인덱스 (이 번호까지 생성하고 멈춤, 보통 10000)
TARGET_INDEX = 10000 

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

    # 폴더 생성
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"📌 FLUX 생성 시작 (구간: {START_INDEX} ~ {TARGET_INDEX})")
    print(f"📂 모델 캐시 경로: {CACHE_DIR}")

    try:
        # ⭐️ 메모리 최적화 유지 (절대 수정 금지)
        pipe = FluxPipeline.from_pretrained(
            model_path, 
            torch_dtype=torch.bfloat16,
            token=True,
            cache_dir=CACHE_DIR,
            low_cpu_mem_usage=True # 램 폭발 방지
        )
        # VRAM 관리 자동화
        pipe.enable_model_cpu_offload() 
    except Exception as e:
        print(f"❌ 모델 로드 실패: {e}")
        exit()

    # ⭐️ 2. 반복문 수정: START_INDEX 부터 시작하도록 변경
    # range(시작, 끝)을 사용하여 중간부터 돌 수 있게 함
    for i in tqdm(range(START_INDEX, len(prompts)), desc="Generating"):
        
        # 목표 개수 도달하면 종료
        if i >= TARGET_INDEX:
            print(f"🎉 목표 인덱스({TARGET_INDEX})에 도달하여 종료합니다.")
            break

        prompt = prompts[i]
        if not prompt: continue
        
        # 파일명 생성 (인덱스 번호 유지)
        filename = f"{file_prefix}_{i:06d}.png"
        filepath = os.path.join(output_dir, filename)
        
        # 이미 존재하면 건너뛰기 (Resume 기능)
        if os.path.exists(filepath): continue

        try:
            image = pipe(
                prompt,
                height=1024,
                width=1024,
                guidance_scale=3.5,
                num_inference_steps=50,
                max_sequence_length=512,
                generator=torch.Generator("cpu").manual_seed(0)
            ).images[0]
            image.save(filepath)
        except Exception as e:
            print(f"Error ({i}): {e}")
            # 메모리 부족 등으로 터지면 루프가 멈추지 않게 continue 처리할 수도 있음
            continue