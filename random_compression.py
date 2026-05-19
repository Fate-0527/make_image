import os
import glob
import random
from PIL import Image
from tqdm import tqdm

def apply_random_compression(input_dir, output_dir, min_q=65, max_q=95):
    """
    폴더 내의 모든 이미지를 읽어 무작위 JPEG 압축을 가한 뒤 저장합니다.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # jpg, png, jpeg 등 모든 이미지 파일 검색
    valid_extensions = ('*.png', '*.jpg', '*.jpeg')
    image_paths = []
    for ext in valid_extensions:
        image_paths.extend(glob.glob(os.path.join(input_dir, "**", ext), recursive=True))

    print(f"총 {len(image_paths)}장의 이미지를 변환합니다. (대상: {input_dir})")

    for img_path in tqdm(image_paths, desc="압축 진행 중"):
        try:
            # 1. 이미지 로드 및 RGB 변환 (PNG의 투명도 채널 등 제거)
            img = Image.open(img_path).convert('RGB')
            
            # 2. 65 ~ 95 사이의 무작위 압축률 설정
            quality = random.randint(min_q, max_q)
            
            # 3. 새 파일명 설정 (무조건 .jpg로 변경)
            filename = os.path.basename(img_path)
            name_without_ext = os.path.splitext(filename)[0]
            new_filename = f"{name_without_ext}.jpg"
            save_path = os.path.join(output_dir, new_filename)
            
            # 4. 압축 적용하여 저장
            img.save(save_path, 'JPEG', quality=quality)
            
        except Exception as e:
            print(f"Error processing {img_path}: {e}")

# ==========================================
# 실행 예시 (경로는 본인 환경에 맞게 수정하세요)
# ==========================================
if __name__ == "__main__":
    random.seed(42) # 재현성을 위한 시드 고정
    
    # 1. FAKE 이미지들 강제 압축 (PNG -> 무작위 JPG)
    apply_random_compression("/data1/DeepFake/FAKE/nano_banana", "/data1/DeepFake/FAKE/nano_banana_jpg")
    apply_random_compression("/data1/DeepFake/FAKE/flux_dev", "/data1/DeepFake/FAKE/flux_dev_jpg")
    apply_random_compression("/data1/DeepFake/FAKE/std_3.5_large_turbo", "/data1/DeepFake/FAKE/std_3.5_large_turbo_jpg")
    
    # 2. REAL 이미지들 다중 압축 (COCO JPG -> 무작위 JPG 덮어쓰기)
    apply_random_compression("/data1/DeepFake/REAL/COCO2017", "/data1/DeepFake/REAL/COCO2017_jpg")
    
    print("모든 데이터의 무작위 JPEG 압축 전처리가 완료되었습니다.")