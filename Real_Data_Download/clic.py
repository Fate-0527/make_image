import tensorflow_datasets as tfds
import tensorflow as tf
from PIL import Image
import os
import numpy as np

# 저장할 위치 설정 (최종 PNG 저장소)
SAVE_DIR = "/data1/CLIC"

# [중요!] TFDS가 다운로드하고 지지고 볶는 임시 공간도 /data1으로 지정해야 함
TFDS_DATA_DIR = "/data1/tfds_data" 

def save_images_from_split(dataset, split_name):
    # 저장 경로: ./CLIC/train, ./CLIC/test 등
    split_dir = os.path.join(SAVE_DIR, split_name)
    os.makedirs(split_dir, exist_ok=True)
    
    print(f"🚀 '{split_name}' 데이터셋 처리 중... ({split_dir})")
    
    count = 0
    for i, example in enumerate(dataset):
        image_tensor = example['image']
        image_np = image_tensor.numpy()
        img = Image.fromarray(image_np)
        
        filename = f"clic_{split_name}_{count:04d}.png"
        save_path = os.path.join(split_dir, filename)
        
        img.save(save_path)
        count += 1
        
        if count % 100 == 0:
            print(f"   ...{count}장 저장 완료")

    print(f"✅ '{split_name}' 완료! 총 {count}장 저장됨.")

def main():
    print("📥 TensorFlow Datasets에서 CLIC 다운로드를 시작합니다...")
    
    splits = ['train', 'test', 'validation']
    
    try:
        # [수정된 부분] data_dir 옵션을 추가하여 /data1에 다운로드하도록 강제
        builder = tfds.builder('clic', data_dir=TFDS_DATA_DIR)
        
        # 여기서 download_dir 설정을 안 하면 여전히 /root/tensorflow_datasets로 갈 수 있음
        # 하지만 data_dir을 위에서 설정했으므로 데이터는 거기로 갑니다.
        builder.download_and_prepare()
        
        for split in splits:
            if split in builder.info.splits:
                # as_dataset 할 때도 data_dir 명시 권장 (필수는 아니지만 안전)
                ds = builder.as_dataset(split=split, shuffle_files=False)
                save_images_from_split(ds, split)
            else:
                print(f"ℹ️ '{split}' 스플릿은 이 데이터셋에 없습니다.")
                
    except Exception as e:
        print(f"⚠️ 에러 발생: {e}")

if __name__ == "__main__":
    main()