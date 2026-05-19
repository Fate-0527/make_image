import os
import json
import torch
from diffusers import StableDiffusion3Pipeline
from tqdm import tqdm

# --- [설정 변수] ---
json_file_path = "/data1/COCO2017/annotations/captions_train2017.json"
output_dir = "/data1/DeepFake/FAKE/std_3.5_large_turbo"
CACHE_DIR = "/data1/huggingface_cache"

model_path = "stabilityai/stable-diffusion-3.5-large-turbo"
file_prefix = "std_3.5_large_turbo"

# ⭐️ 시작 인덱스 (여기서부터 생성 시작)
START_INDEX = 4402

# ⭐️ 목표 인덱스 (이 번호까지 생성하고 멈춤)
TARGET_INDEX = 5000 

def load_prompts(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if 'annotations' in data:
            return [item['caption'].strip() for item in data['annotations']]
    except Exception as e:
        print(f"Error reading JSON: {e}")
        return None

if __name__ == "__main__":
    prompts = load_prompts(json_file_path)
    if not prompts: exit()

    os.makedirs(output_dir, exist_ok=True)
    
    print(f"📌 SD 3.5 Turbo 생성 시작 (구간: {START_INDEX} ~ {TARGET_INDEX})")
    print(f"📂 모델 캐시 경로: {CACHE_DIR}")

    try:
        # ⭐️ 메모리 최적화 유지
        pipe = StableDiffusion3Pipeline.from_pretrained(
            model_path, 
            torch_dtype=torch.bfloat16, 
            cache_dir=CACHE_DIR,
            low_cpu_mem_usage=True # 램 폭발 방지
        )
        # VRAM 관리 자동화
        pipe.enable_model_cpu_offload() 
        
    except Exception as e:
        print(f"❌ 모델 로드 실패: {e}")
        exit()

    # ⭐️ 반복문 수정: START_INDEX 부터 시작
    for i in tqdm(range(START_INDEX, len(prompts)), desc="Generating"):
        
        # 목표 인덱스 도달 시 종료
        if i >= TARGET_INDEX:
            print(f"🎉 목표 인덱스({TARGET_INDEX})에 도달하여 종료합니다.")
            break

        prompt = prompts[i]
        if not prompt: continue
        
        # 파일명 생성 (인덱스 번호 유지: std_3.5_large_turbo_002334.png)
        filename = f"{file_prefix}_{i:06d}.png"
        filepath = os.path.join(output_dir, filename)
        
        # 이미 존재하면 건너뛰기
        if os.path.exists(filepath): continue

        try:
            # Turbo 세팅 (Step 4, Guidance 0.0)
            image = pipe(
                prompt=prompt,
                num_inference_steps=4,
                guidance_scale=0.0,
                max_sequence_length=512,
                generator=torch.Generator("cpu").manual_seed(0)
            ).images[0]
            
            image.save(filepath)
            
        except Exception as e:
            print(f"Error ({i}): {e}")
            continue