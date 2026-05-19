import torch
from diffusers import CogVideoXPipeline
from diffusers.utils import export_to_video

# --- 설정 ---
# 서버 VRAM이 24GB 이상이면 '5b', 16GB 정도면 '2b' 추천
# MODEL_ID = "THUDM/CogVideoX-5b" 
MODEL_ID = "THUDM/CogVideoX-2b" 

def generate_5sec_video(prompt):
    print(f"🚀 [5초 설정] 모델 로드 중... ({MODEL_ID})")
    
    # 1. 모델 로드 (bfloat16으로 메모리 절약)
    pipe = CogVideoXPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16
    )
    
    # 2. 필수 최적화 (이거 없으면 터질 수도 있음)
    pipe.enable_model_cpu_offload() # GPU 메모리 부족 시 CPU로 일부 이관
    pipe.vae.enable_tiling()        # VRAM 피크 방지 (필수)

    print("🎥 5초 영상 생성 시작...")
    
    # 3. 시간 계산: 41프레임 / 8fps = 약 5.1초
    # (기본값 49프레임보다 더 빨리 생성됨)
    video = pipe(
        prompt=prompt,
        num_videos_per_prompt=1,
        num_inference_steps=50,  # 퀄리티 (낮추면 더 빨라짐, 최소 30)
        num_frames=41,           # [중요] 5초 길이에 맞춘 프레임 수
        guidance_scale=6.0,
        generator=torch.Generator("cuda").manual_seed(42)
    ).frames[0]

    # 4. 저장 (fps=8 기준)
    filename = "output_5sec.mp4"
    export_to_video(video, filename, fps=8)
    print(f"✅ 저장 완료: {filename} (약 5.1초)")

if __name__ == "__main__":
    # 테스트 프롬프트
    prompt = "A student looking at a smartphone screen with a surprised expression, high quality, 4k, realistic"
    
    try:
        generate_5sec_video(prompt)
    except Exception as e:
        print(f"❌ 에러 발생: {e}")
        print("👉 VRAM 부족 시 'THUDM/CogVideoX-2b' 모델을 사용하세요.")