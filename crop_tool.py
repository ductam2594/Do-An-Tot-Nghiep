import os
import cv2
import numpy as np
from ultralytics import YOLO

# --- CẤU HÌNH ---
SOURCE_FOLDER = 'datasets'      # Folder ảnh gốc
OUTPUT_FOLDER = 'data_segment'  # Folder lưu ảnh
MODEL_PATH = 'tea_detect.pt'    # Model YOLO Segmentation
CONF_THRESHOLD = 0.5            

def main():
    # 1. Load Model
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Lỗi: Không tìm thấy model {MODEL_PATH}")
        return
    
    print(f"🔄 Đang load model: {MODEL_PATH}...")
    try:
        model = YOLO(MODEL_PATH)
    except Exception as e:
        print(f"❌ Lỗi: {e}")
        return

    # 2. Tạo folder đích
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)
        print(f"✅ Đã tạo folder: {OUTPUT_FOLDER}")
    
    # 3. Lấy danh sách ảnh
    if not os.path.exists(SOURCE_FOLDER):
         print(f"❌ Không tìm thấy folder nguồn '{SOURCE_FOLDER}'")
         return

    files = os.listdir(SOURCE_FOLDER)
    image_files = [f for f in files if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    print(f"🔍 Tìm thấy {len(image_files)} ảnh. Bắt đầu xử lý...")

    total_segs = 0

    for file_index, file_name in enumerate(image_files):
        img_path = os.path.join(SOURCE_FOLDER, file_name)
        img = cv2.imread(img_path)
        if img is None: continue

        h_img, w_img, _ = img.shape

        # Chạy model
        results = model(img, conf=CONF_THRESHOLD, verbose=False)

        for result in results:
            if result.masks is None:
                continue # Bỏ qua nếu không có mask

            # Lấy thông tin mask và box
            masks_xy = result.masks.xy
            boxes = result.boxes.xyxy.cpu().numpy()

            for i, mask_points in enumerate(masks_xy):
                if len(mask_points) == 0: continue

                # --- BƯỚC 1: TẠO MASK ĐEN TRẮNG ---
                # Tạo một tấm mặt nạ đen xì
                mask_binary = np.zeros((h_img, w_img), dtype=np.uint8)
                
                # Vẽ hình búp chè màu trắng lên mặt nạ đó
                pts = np.array(mask_points, np.int32)
                pts = pts.reshape((-1, 1, 2))
                cv2.fillPoly(mask_binary, [pts], 255)

                # --- BƯỚC 2: TẠO ẢNH KẾT QUẢ NỀN TRẮNG (LOGIC MỚI) ---
                # Tạo một ảnh nền trắng tinh cùng kích thước ảnh gốc
                white_bg = np.full(img.shape, 255, dtype=np.uint8)
                
                # Kết hợp: Chỗ nào mask màu trắng -> Lấy ảnh gốc
                #          Chỗ nào mask màu đen   -> Lấy nền trắng
                # (Cần đổi mask sang 3 kênh màu để khớp với ảnh màu)
                mask_3ch = cv2.merge([mask_binary, mask_binary, mask_binary])
                
                # np.where(condition, giá_trị_nếu_đúng, giá_trị_nếu_sai)
                final_img = np.where(mask_3ch == 255, img, white_bg)

                # --- BƯỚC 3: CẮT NHỎ (CROP) ---
                box = boxes[i]
                x1, y1, x2, y2 = map(int, box)
                
                # Giới hạn biên
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w_img, x2), min(h_img, y2)

                final_crop = final_img[y1:y2, x1:x2]

                if final_crop.size == 0: continue

                # Lưu ảnh
                base_name = os.path.splitext(file_name)[0]
                save_name = f"{base_name}_white_{i}.jpg" # Lưu jpg cho nhẹ
                save_path = os.path.join(OUTPUT_FOLDER, save_name)
                
                cv2.imwrite(save_path, final_crop)
                total_segs += 1

        if (file_index + 1) % 10 == 0:
            print(f"⏳ Đã xử lý {file_index + 1} ảnh -> Tạo được {total_segs} búp nền trắng.")

    print("-" * 30)
    print(f"✅ XONG! Tổng cộng: {total_segs} búp.")
    if total_segs == 0:
        print("⚠️ CẢNH BÁO: Không có ảnh nào được tạo. Hãy chắc chắn 'tea_detect.pt' là model SEGMENTATION.")

if __name__ == "__main__":
    main()