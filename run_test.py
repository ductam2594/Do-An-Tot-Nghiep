import os
import cv2
import numpy as np
from ultralytics import YOLO
import random

# --- CẤU HÌNH ---
model_path = 'tea_detect.pt'
folder_anh = 'datasets/images/train'
CONF_THRESHOLD = 0.4 # Ngưỡng độ tin cậy

# Hàm tạo màu ngẫu nhiên cho từng lớp (để vẽ viền cho đẹp)
def get_random_color():
    return (random.randint(50, 255), random.randint(50, 255), random.randint(50, 255))

def main():
    print("⏳ Đang tải model...")
    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f"❌ Lỗi: {e}")
        return

    # Lấy 1 ảnh bất kỳ để test
    try:
        files = [f for f in os.listdir(folder_anh) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    except FileNotFoundError:
         print(f"❌ Lỗi: Không tìm thấy thư mục '{folder_anh}'")
         return
         
    if not files:
        print(f"❌ Không tìm thấy ảnh nào trong thư mục '{folder_anh}'!")
        return

    test_image_path = os.path.join(folder_anh, files[0])
    print(f"🚀 Đang nhận diện ảnh: {test_image_path}")
    
    # CHẠY NHẬN DIỆN
    # retina_masks=True: Rất quan trọng để tọa độ viền được mượt mà
    results = model.predict(test_image_path, conf=CONF_THRESHOLD, retina_masks=True) 
    result = results[0]

    # Tạo một bản sao của ảnh gốc để bắt đầu vẽ lên
    final_image = result.orig_img.copy()

    # --- KIỂM TRA VÀ VẼ SEGMENT THỦ CÔNG ---
    if result.masks is None:
        print("⚠️ CẢNH BÁO: Không phát hiện được búp chè nào.")
    else:
        num_detected = len(result.masks)
        print(f"✅ Tìm thấy {num_detected} búp chè. Đang vẽ viền và nhãn...")
        
        # Lấy các thông tin cần thiết
        # masks.xy là danh sách các điểm tọa độ của đường viền bao quanh segment
        contours_xy = result.masks.xy 
        boxes = result.boxes # Thông tin hộp chứa nhãn và độ tin cậy
        class_names = result.names # Tên các lớp (VD: 0: 'tea-bud')

        # Duyệt qua từng đối tượng phát hiện được
        for i in range(num_detected):
            # 1. Lấy thông tin nhãn và độ tin cậy
            cls_id = int(boxes[i].cls[0].item())
            conf_score = boxes[i].conf[0].item()
            label_text = f"{class_names[cls_id]} {conf_score:.2f}"
            
            # Chọn màu vẽ (Ví dụ: màu xanh lá sáng cho nổi bật trên nền lá cây)
            # color = get_random_color() # Nếu muốn mỗi cái một màu
            color = (0, 255, 0) # Màu BGR: Xanh lá cây cố định

            # 2. VẼ ĐƯỜNG VIỀN (SEGMENT OUTLINE)
            # Lấy tọa độ các điểm viền của đối tượng thứ i
            cnt = contours_xy[i].astype(np.int32) # Chuyển về số nguyên
            # isClosed=True: Vẽ đường khép kín
            # thickness=2: Độ dày nét vẽ
            cv2.polylines(final_image, [cnt], isClosed=True, color=color, thickness=2)

            # 3. VẼ NHÃN (LABEL)
            # Tìm vị trí để đặt nhãn (thường lấy điểm cao nhất của viền)
            if len(cnt) > 0:
                # Tìm điểm có y nhỏ nhất (cao nhất trên ảnh)
                top_point = tuple(cnt[cnt[:, 1].argmin()])
                text_pos = (top_point[0], top_point[1] - 5) # Đặt nhãn nhích lên trên một chút

                # Cấu hình font chữ
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.6
                font_thickness = 1
                text_color = (255, 255, 255) # Chữ màu trắng

                # Vẽ nền đen mờ cho chữ dễ đọc hơn (tùy chọn)
                (text_w, text_h), _ = cv2.getTextSize(label_text, font, font_scale, font_thickness)
                cv2.rectangle(final_image, (text_pos[0], text_pos[1] - text_h - 5), (text_pos[0] + text_w, text_pos[1] + 5), color, -1)
                
                # Viết chữ lên
                cv2.putText(final_image, label_text, text_pos, font, font_scale, text_color, font_thickness, cv2.LINE_AA)

    # --- LƯU ẢNH ---
    output_filename = "ket_qua_test.jpg"
    cv2.imwrite(output_filename, final_image)
    
    print(f"✅ Đã lưu ảnh kết quả: {output_filename}")
    print("👉 Mở file này lên: Bạn sẽ thấy chỉ có đường viền bao quanh búp chè và nhãn tên, bên trong rỗng.")

if __name__ == "__main__":
    main()