import json
import pandas as pd

# --- [설정 변수] ---
COCO_JSON_PATH = "/data1/COCO2017/annotations/captions_train2017.json"
OUTPUT_EXCEL_PATH = "/home/deepfake/workspace/make_image/captions_train2017.xlsx"
# ------------------

def load_captions_from_coco_json(file_path):
    """COCO JSON에서 캡션 데이터를 로드합니다."""
    try:
        print(f"📂 JSON 파일 로드 중: {file_path}")
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if 'annotations' not in data:
            print("❌ JSON 구조 오류: 'annotations' 키가 없습니다.")
            return None
        
        annotations = data['annotations']
        print(f"✅ 로드 성공: 총 {len(annotations)}개의 캡션을 가져왔습니다.")
        return annotations
    
    except Exception as e:
        print(f"❌ 오류 발생: {e}")
        return None

def save_to_excel(annotations, output_path):
    """캡션 데이터를 엑셀 파일로 저장합니다."""
    try:
        # DataFrame 생성
        df = pd.DataFrame(annotations)
        
        # 컬럼 순서 정리 (index, id, image_id, caption)
        df.insert(0, 'index', range(len(df)))
        df = df[['index', 'id', 'image_id', 'caption']]
        
        # 컬럼명 한글화 (선택사항)
        df.columns = ['인덱스', '캡션ID', '이미지ID', '캡션']
        
        print(f"📝 엑셀 파일 저장 중: {output_path}")
        df.to_excel(output_path, index=False, engine='openpyxl')
        print(f"✅ 저장 완료! ({len(df)}개 행)")
        
        # 미리보기
        print("\n📊 데이터 미리보기 (상위 5개):")
        print(df.head().to_string())
        
    except Exception as e:
        print(f"❌ 엑셀 저장 오류: {e}")

if __name__ == "__main__":
    # 캡션 로드
    annotations = load_captions_from_coco_json(COCO_JSON_PATH)
    
    if annotations is None:
        exit()
    
    # 엑셀로 저장
    save_to_excel(annotations, OUTPUT_EXCEL_PATH)
    
    print("\n🎉 작업 완료!")
