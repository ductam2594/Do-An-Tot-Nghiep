import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os
import shutil

# --- CẤU HÌNH ---
MODEL_PATH = 'tea_mobilenet.pth'        # Model 99% của bạn
SOURCE_FOLDER = 'data_segment' # Kho ảnh gốc
TARGET_ROOT = 'dataset_mobilenet/data'  # Nơi chứa 2 folder đích
TARGET_COUNT = 4000                     # <--- ĐÃ SỬA: Mục tiêu mỗi bên 4000 ảnh
CONFIDENCE_THRESHOLD = 0.90             # Chỉ lấy ảnh nào AI chắc chắn trên 90%

CLASS_NAMES = ['harvestable', 'not_ready']

def main():
    print("🚀 ĐANG KHỞI ĐỘNG AI ĐỂ LỌC ẢNH TỰ ĐỘNG (MỤC TIÊU: 4000/CLASS)...")
    
    # 1. Load Model
    device = torch.device("cpu")
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, 2)
    
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    except:
        print("❌ Lỗi: Không tìm thấy file tea_mobilenet.pth. Bạn đã train chưa?")
        return
        
    model.to(device)
    model.eval()

    # 2. Bộ xử lý ảnh
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 3. Kiểm tra số lượng hiện tại
    path_harvest = os.path.join(TARGET_ROOT, 'harvestable')
    path_notready = os.path.join(TARGET_ROOT, 'not_ready')
    
    # Tạo thư mục nếu chưa có
    os.makedirs(path_harvest, exist_ok=True)
    os.makedirs(path_notready, exist_ok=True)
    
    count_harvest = len(os.listdir(path_harvest))
    count_notready = len(os.listdir(path_notready))
    
    print(f"📊 Hiện tại: Harvestable={count_harvest} | Not_Ready={count_notready}")
    
    # 4. Duyệt qua kho ảnh unsorted
    if not os.path.exists(SOURCE_FOLDER):
        print(f"❌ Lỗi: Không tìm thấy thư mục nguồn '{SOURCE_FOLDER}'")
        return

    unsorted_files = os.listdir(SOURCE_FOLDER)
    print(f"📂 Tìm thấy {len(unsorted_files)} ảnh trong kho. Bắt đầu lọc...")
    
    added_h = 0
    added_n = 0
    
    for filename in unsorted_files:
        # Nếu đã đủ chỉ tiêu cả 2 bên thì dừng
        if count_harvest >= TARGET_COUNT and count_notready >= TARGET_COUNT:
            print("🎉 ĐÃ ĐẠT MỤC TIÊU 4000 ẢNH MỖI BÊN! DỪNG LẠI.")
            break
            
        filepath = os.path.join(SOURCE_FOLDER, filename)
        if not filename.lower().endswith(('.jpg', '.png', '.jpeg')): continue
        
        # Dự đoán
        try:
            img = Image.open(filepath).convert('RGB')
            input_tensor = preprocess(img).unsqueeze(0).to(device)
            
            with torch.no_grad():
                outputs = model(input_tensor)
                probs = torch.softmax(outputs, dim=1)
                score, preds = torch.max(probs, 1)
                
            class_id = preds.item()
            confidence = score.item()
            label = CLASS_NAMES[class_id]
            
            # Chỉ lấy ảnh nếu độ tin cậy > 90% (Để đảm bảo ảnh sạch)
            if confidence >= CONFIDENCE_THRESHOLD:
                if label == 'harvestable' and count_harvest < TARGET_COUNT:
                    shutil.copy(filepath, os.path.join(path_harvest, filename))
                    count_harvest += 1
                    added_h += 1
                elif label == 'not_ready' and count_notready < TARGET_COUNT:
                    shutil.copy(filepath, os.path.join(path_notready, filename))
                    count_notready += 1
                    added_n += 1
                    
        except Exception as e:
            print(f"Lỗi file {filename}: {e}")
            
        # Báo cáo tiến độ
        total_now = count_harvest + count_notready
        if total_now % 100 == 0:
            print(f"⏳ Đang lọc... Harvestable: {count_harvest}/{TARGET_COUNT} | Not_Ready: {count_notready}/{TARGET_COUNT}")

    print("-" * 30)
    print(f"✅ HOÀN THÀNH QUÁ TRÌNH QUÉT!")
    print(f"👉 Đã thêm tự động: {added_h} ảnh hái được, {added_n} ảnh chưa hái.")
    print(f"📊 Tổng kết số lượng: Harvestable={count_harvest} | Not_Ready={count_notready}")

if __name__ == "__main__":
    main()