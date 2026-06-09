import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, random_split
import os
import time
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import classification_report
import numpy as np
import copy

# --- CẤU HÌNH (NHƯ CŨ) ---
DATA_DIR = 'dataset_mobilenet/data'
SAVE_PATH = 'tea_mobilenet.pth'      # File này sẽ luôn chứa Model TỐT NHẤT
SAVE_CHART = 'results_mobilenet.png' # Lưu biểu đồ training
NUM_EPOCHS = 25
BATCH_SIZE = 16                      # <--- Giữ nguyên 16 như ý bạn

def main():
    print(f"🚀 TRAINING MOBILENET V3 - CHẾ ĐỘ 'BEST ONLY' (NHƯ YOLO)")
    print(f"👉 Model tốt nhất sẽ được lưu đè vào: {SAVE_PATH}")
    
    if not os.path.exists(DATA_DIR):
        print(f"❌ LỖI: Không tìm thấy folder '{DATA_DIR}'")
        return

    # 1. Chuẩn bị dữ liệu
    data_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    try:
        full_dataset = datasets.ImageFolder(DATA_DIR, transform=data_transforms)
    except:
        print("❌ Lỗi đọc dữ liệu! Kiểm tra lại folder dataset_mobilenet/data")
        return

    class_names = full_dataset.classes
    print(f"✅ Class: {class_names}") 

    # Chia tập train/val
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    # Worker = 2 để load nhanh hơn một chút, pin_memory=True tốt cho GPU
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    # 2. Khởi tạo Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 Device: {device}")
    
    model = models.mobilenet_v3_small(weights='DEFAULT')
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(class_names))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Biến lưu Best Model
    best_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict()) # Lưu trọng số tốt nhất
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    print("-" * 60)
    print("🔥 BẮT ĐẦU TRAINING...")
    start_time = time.time()

    for epoch in range(NUM_EPOCHS):
        print(f'\n📌 Epoch {epoch+1}/{NUM_EPOCHS}')
        
        # --- TRAIN ---
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        with tqdm(train_loader, unit="batch", desc="Train") as tepoch:
            for inputs, labels in tepoch:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                tepoch.set_postfix(loss=loss.item(), acc=100.*correct/total)

        history['train_loss'].append(running_loss / len(train_dataset))
        history['train_acc'].append(100 * correct / total)

        # --- VAL ---
        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0.0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_acc = 100 * val_correct / val_total
        history['val_loss'].append(val_loss / len(val_dataset))
        history['val_acc'].append(val_acc)
        
        print(f"   👉 Val Acc: {val_acc:.2f}% (Best: {best_acc:.2f}%)")

        # --- LOGIC QUAN TRỌNG: CHỈ LƯU NẾU TỐT HƠN (BEST) ---
        if val_acc > best_acc:
            best_acc = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save(model.state_dict(), SAVE_PATH) # Lưu ngay lập tức
            print("   💾 Đã cập nhật Model tốt nhất mới!")

    # --- KẾT THÚC: VALIDATE LẠI CÁI TỐT NHẤT (NHƯ YOLO) ---
    print("\n" + "="*60)
    print("🔍 ĐANG KIỂM TRA LẠI MODEL TỐT NHẤT (VALIDATING BEST)...")
    print("="*60)
    
    # Load lại trọng số tốt nhất
    model.load_state_dict(best_model_wts)
    model.eval()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(val_loader, desc="Validating"):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # IN BẢNG BÁO CÁO CUỐI CÙNG (DÙNG ĐỂ NỘP)
    print("\n" + "📊 BẢNG KẾT QUẢ CỦA MODEL TỐT NHẤT:")
    print(f"{'Metric':<15} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<10}")
    print("-" * 65)
    
    # Sửa lỗi target_names nếu class không khớp index
    report = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True)
    
    for cls_name in class_names:
        metrics = report[cls_name]
        print(f"{cls_name:<15} {metrics['precision']:.3f}      {metrics['recall']:.3f}      {metrics['f1-score']:.3f}      {metrics['support']:<10}")
    
    print("-" * 65)
    print(f"{'Accuracy':<15} {'':<10} {'':<10} {report['accuracy']:.3f}      {len(val_dataset):<10}")
    
    macro = report['macro avg']
    print(f"{'Macro Avg':<15} {macro['precision']:.3f}      {macro['recall']:.3f}      {macro['f1-score']:.3f}      {macro['support']:<10}")
    
    weighted = report['weighted avg']
    print(f"{'Weighted Avg':<15} {weighted['precision']:.3f}      {weighted['recall']:.3f}      {weighted['f1-score']:.3f}      {weighted['support']:<10}")
    print("=" * 65)

    # Lưu biểu đồ
    plot_history(history, SAVE_CHART)
    print(f"✅ Xong! File '{SAVE_PATH}' bây giờ là phiên bản tốt nhất (Acc: {best_acc:.2f}%)")

def plot_history(history, save_path):
    epochs = range(1, len(history['train_loss']) + 1)
    plt.figure(figsize=(14, 6))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_acc'], 'b-o', label='Train')
    plt.plot(epochs, history['val_acc'], 'r-o', label='Val (Best)')
    plt.title('Accuracy'); plt.legend(); plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_loss'], 'b-o', label='Train')
    plt.plot(epochs, history['val_loss'], 'r-o', label='Val')
    plt.title('Loss'); plt.legend(); plt.grid(True)

    plt.tight_layout()
    plt.savefig(save_path)
    # plt.show() # Tắt show nếu chạy trên server không màn hình

if __name__ == '__main__':
    main()