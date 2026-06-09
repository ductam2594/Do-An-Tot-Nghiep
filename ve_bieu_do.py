import matplotlib.pyplot as plt

# ==========================================
# 1. BIỂU ĐỒ TRÒN (Pie Chart) - Dữ liệu Phân loại
# ==========================================
# Cấu hình dữ liệu
labels_pie = ['Hái được (Harvest)', 'Chưa đạt (Not Ready)']
sizes_pie = [3000, 3000] # Số liệu hoàn hảo của bạn
colors = ['#2ecc71', '#e74c3c'] # Màu: Xanh lá, Đỏ

# Vẽ biểu đồ
plt.figure(figsize=(7, 7))
plt.pie(sizes_pie, labels=labels_pie, colors=colors, autopct='%1.1f%%', startangle=90, textprops={'fontsize': 12})
plt.title('Tỷ lệ phân bố dữ liệu huấn luyện MobileNetV3', fontsize=14, fontweight='bold', pad=20)

# Lưu thành file ảnh
plt.savefig('bieu_do_tron_mobilenet.png', dpi=300, bbox_inches='tight')
print("✅ Đã lưu: bieu_do_tron_mobilenet.png")
plt.close()


# ==========================================
# 2. BIỂU ĐỒ CỘT (Bar Chart) - Dữ liệu YOLOv8
# ==========================================
# Cấu hình dữ liệu (Bạn hãy SỬA LẠI 3 con số dưới đây cho khớp với số ảnh lúc bạn train YOLO nhé)
labels_bar = ['Tập Huấn luyện (Train)', 'Tập Kiểm tra (Val)', 'Tập Thử nghiệm (Test)']
counts_bar = [5000, 1200, 485] # <--- THAY SỐ CỦA BẠN VÀO ĐÂY

# Vẽ biểu đồ
plt.figure(figsize=(9, 5))
bars = plt.bar(labels_bar, counts_bar, color=['#3498db', '#f1c40f', '#9b59b6'], width=0.6)
plt.title('Phân bố số lượng ảnh trong tập dữ liệu nhận diện búp chè', fontsize=14, fontweight='bold', pad=15)
plt.ylabel('Số lượng ảnh', fontsize=12)

# Thêm con số hiện ngay trên đỉnh mỗi cột cho chuyên nghiệp
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 50, int(yval), ha='center', va='bottom', fontweight='bold')

# Lưu thành file ảnh
plt.savefig('bieu_do_cot_yolo.png', dpi=300, bbox_inches='tight')
print("✅ Đã lưu: bieu_do_cot_yolo.png")
plt.close()

print("-" * 50)
print("🎉 Hoàn tất! Hãy mở thư mục ra, lấy 2 file ảnh vừa tạo chèn thẳng vào Word/Slide nhé!")