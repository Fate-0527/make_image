import os
import pandas as pd
import shutil

# ==========================================
# 1. 경로 설정 (본인 환경에 맞게 수정)
# ==========================================
# 이전 대화에서 업로드하셨던 파일명 기준입니다.
CSV_PATH = "/home/deepfake/workspace/make_image/captions_train2017.xlsx"  
COCO_REAL_IMG_DIR = "/data1/DeepFake/train2017"         # 원본 COCO 이미지가 잔뜩 들어있는 폴더
OUTPUT_PAIRED_REAL_DIR = "/data1/DeepFake/REAL/COCO2017"  # 0.jpg, 1.jpg 형태로 저장될 새 폴더

os.makedirs(OUTPUT_PAIRED_REAL_DIR, exist_ok=True)

# ==========================================
# 2. 데이터 로드 및 1:1 매칭 복사
# ==========================================
df = pd.read_excel(CSV_PATH)
print(df.head())
print(f"총 {len(df)}개의 데이터 페어링을 시작합니다...")

success_count = 0
fail_count = 0

# idx가 0, 1, 2... 순서대로 진행되며 이는 Fake 이미지의 파일명과 일치합니다.
for idx, row in df.iterrows():
    img_id = int(row['이미지ID'])
    
    # COCO 원본 파일명 규칙: 12자리 숫자 패딩 (예: 000000318556.jpg)
    real_img_filename = f"{img_id:012d}.jpg"
    source_path = os.path.join(COCO_REAL_IMG_DIR, real_img_filename)
    
    # Fake 이미지 인덱스(idx)와 동일한 이름으로 저장 (예: 0.jpg, 1.jpg)
    target_path = os.path.join(OUTPUT_PAIRED_REAL_DIR, f"{idx}.jpg")
    
    if os.path.exists(source_path):
        shutil.copy2(source_path, target_path)
        success_count += 1
    else:
        print(f"[경고] 원본 이미지를 찾을 수 없습니다: {source_path}")
        fail_count += 1

print(f"\n✅ 페어링 완료! 성공: {success_count}건 / 실패: {fail_count}건")
print(f"이제 '{OUTPUT_PAIRED_REAL_DIR}' 폴더와 Fake 이미지 폴더들을 1:1로 비교할 수 있습니다.")