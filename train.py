import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import sys
 
sys.path.insert(0, os.path.dirname(__file__))
from src.efficientnet.b0 import efficientnet_b0

def main():
    # ── 설정 ───────────────────────────────────────────────
    EPOCHS      = 30
    BATCH_SIZE  = 128
    LR          = 0.01
    NUM_CLASSES = 10        # CIFAR-10
    DATA_DIR    = "./data"
    SAVE_PATH   = "./checkpoints/b0_cifar10_best.pth"
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # ── 데이터 ─────────────────────────────────────────────
    # CIFAR-10은 32×32 → 224×224로 resize
    train_transform = transforms.Compose([
        transforms.Resize(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(224, padding=28),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                            (0.2023, 0.1994, 0.2010)),
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                            (0.2023, 0.1994, 0.2010)),
    ])
    
    train_dataset = datasets.CIFAR10(DATA_DIR, train=True,  download=True, transform=train_transform)
    val_dataset   = datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                            num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=4, pin_memory=True)
    
    # ── 모델 ───────────────────────────────────────────────
    model = efficientnet_b0(num_classes=NUM_CLASSES).to(device)
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Parameters: {total_params:.2f}M")
    
    # ── 옵티마이저 & 스케줄러 ────────────────────────────────
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    
    os.makedirs("checkpoints", exist_ok=True)
    
    
    # ── 학습 함수 ──────────────────────────────────────────
    def train_one_epoch(epoch: int):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
    
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]", leave=False)
        for imgs, labels in pbar:
            imgs, labels = imgs.to(device), labels.to(device)
    
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
    
            total_loss += loss.item() * imgs.size(0)
            correct    += outputs.argmax(1).eq(labels).sum().item()
            total      += imgs.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}")
    
        return total_loss / total, 100.0 * correct / total
    
    
    # ── 검증 함수 ──────────────────────────────────────────
    @torch.no_grad()
    def validate():
        model.eval()
        total_loss, correct, total = 0.0, 0, 0
    
        for imgs, labels in tqdm(val_loader, desc="Validating", leave=False):
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
    
            total_loss += loss.item() * imgs.size(0)
            correct    += outputs.argmax(1).eq(labels).sum().item()
            total      += imgs.size(0)
    
        return total_loss / total, 100.0 * correct / total
    
    
    # ── 메인 루프 ──────────────────────────────────────────
    best_acc = 0.0
    print("\n🚀 Training start!\n")
    
    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(epoch)
        val_loss,   val_acc   = validate()
        scheduler.step()
    
        print(f"Epoch [{epoch+1:02d}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.2f}%  |  "
            f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.2f}%  "
            f"LR: {scheduler.get_last_lr()[0]:.6f}")
    
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"  ✅ Best model saved! (val acc: {best_acc:.2f}%)")
    
    print(f"\n🏁 Training done! Best val acc: {best_acc:.2f}%")
    
if __name__ == "__main__":
    main()