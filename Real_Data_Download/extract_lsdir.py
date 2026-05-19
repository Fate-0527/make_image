import os
import glob
import io
import pandas as pd
from PIL import Image
from tqdm import tqdm

# =========================================================
# [설정] 경로를 맞춰주세요!
# =========================================================

# 1. Parquet 파일들이 들어있는 폴더 (이 안을 다 뒤집니다)
SOURCE_DIR = "/data1/LSDIR" 

# 2. 이미지가 풀려나올 저장소
SAVE_DIR = "/data1/Deepfake/REAL/LSDIR"

# =========================================================

def extract_all_parquets():
    # 1. 모든 .parquet 파일 찾기 (하위 폴더 포함)
    # glob을 사용하여 .parquet로 끝나는 모든 파일 검색
    search_pattern = os.path.join(SOURCE_DIR, "**", "*.parquet")
    parquet_files = glob.glob(search_pattern, recursive=True)
    
    # 2. 순서대로 정렬 (part-000 -> part-001 순서 보장)
    parquet_files.sort()
    
    if not parquet_files:
        print(f"❌ '{SOURCE_DIR}' 안에 .parquet 파일이 하나도 없습니다!")
        return

    print(f"📦 총 {len(parquet_files)}개의 Parquet 파일을 찾았습니다.")
    os.makedirs(SAVE_DIR, exist_ok=True)

    global_count = 0 # 전체 이미지 번호 (000001.png ...)

    # 3. 파일 하나씩 순회하며 처리
    for p_idx, p_file in enumerate(parquet_files):
        print(f"\n[{p_idx+1}/{len(parquet_files)}] 처리 중: {os.path.basename(p_file)}")
        
        try:
            # 엔진은 pyarrow 사용
            df = pd.read_parquet(p_file, engine='pyarrow')
            
            # 데이터프레임 한 줄씩 이미지 변환
            # tqdm으로 진행률 표시
            for _, row in tqdm(df.iterrows(), total=len(df), desc="이미지 추출 중"):
                try:
                    # 컬럼 찾기 (보통 'image' 아니면 'data')
                    img_data = row.get('image') or row.get('data')
                    
                    if img_data is None:
                        continue

                    # {'bytes': ...} 형태인지, 그냥 b'...' 인지 확인
                    if isinstance(img_data, dict) and 'bytes' in img_data:
                        img_bytes = img_data['bytes']
                    else:
                        img_bytes = img_data

                    # 바이너리 -> 이미지
                    image = Image.open(io.BytesIO(img_bytes))
                    
                    # 저장 (전역 카운터 사용)
                    filename = f"lsdir_{global_count:07d}.png"
                    save_path = os.path.join(SAVE_DIR, filename)
                    
                    image.save(save_path)
                    global_count += 1
                    
                except Exception as e:
                    # 깨진 이미지는 패스
                    pass
            
            # 메모리 정리를 위해 변수 삭제 (대용량 처리 시 도움됨)
            del df

        except Exception as e:
            print(f"⚠️ 파일 읽기 에러 ({os.path.basename(p_file)}): {e}")

    print("\n" + "="*40)
    print(f"🎉 모든 작업 완료!")
    print(f"총 추출된 이미지: {global_count}장")
    print(f"저장 위치: {SAVE_DIR}")

if __name__ == "__main__":
    extract_all_parquets()