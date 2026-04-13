import os
import sys
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from src.efficientnet.b0 import efficientnet_b0

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}\n")

model = efficientnet_b0(num_classes=10).to(device)
model.eval()

# ──────────────────────────────────────────────────────
# 테스트 1: 모델 동작 확인 (shape, 파라미터 수)
# ──────────────────────────────────────────────────────
print("=" * 50)
print("TEST 1: 모델 구조 확인")
print("=" * 50)

total_params     = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total parameters    : {total_params:,} ({total_params/1e6:.2f}M)")
print(f"Trainable parameters: {trainable_params:,} ({trainable_params/1e6:.2f}M)")

# 각 배치 사이즈별 output shape 확인
print("\n[Output shape 확인]")
for batch_size in [1, 4, 16]:
    x = torch.randn(batch_size, 3, 224, 224).to(device)
    with torch.no_grad():
        out = model(x)
    print(f"  Input: {tuple(x.shape)}  →  Output: {tuple(out.shape)}")

# 각 스테이지 중간 출력 shape 확인
print("\n[스테이지별 중간 출력 shape]")
x = torch.randn(1, 3, 224, 224).to(device)
with torch.no_grad():
    x_stem = model.stem(x)
    print(f"  Stem    output: {tuple(x_stem.shape)}")
    x_cur = x_stem
    for name, block in model.blocks.named_children():
        x_cur = block(x_cur)
        print(f"  {name:25s}: {tuple(x_cur.shape)}")
    x_out = model.head(x_cur)
    print(f"  Head    output: {tuple(x_out.shape)}")

print("\n✅ TEST 1 통과!\n")


# ──────────────────────────────────────────────────────
# 테스트 2: 임의 이미지로 추론 테스트
# ──────────────────────────────────────────────────────
print("=" * 50)
print("TEST 2: 임의 이미지 추론 테스트")
print("=" * 50)

transform = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010)),
])

def predict(image: Image.Image):
    x = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        probs  = F.softmax(logits, dim=1)[0]
    top5 = probs.topk(5)
    return list(zip(
        [CIFAR10_CLASSES[i] for i in top5.indices.tolist()],
        top5.values.tolist()
    ))

# 랜덤 노이즈 이미지 (학습 전이라 의미없는 결과가 나오는게 정상)
print("\n[랜덤 노이즈 이미지 (학습 전 — 결과는 의미없음)]")
random_img = Image.fromarray(
    np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
)
results = predict(random_img)
print("  Top-5 예측:")
for cls, prob in results:
    bar = "█" * int(prob * 40)
    print(f"    {cls:12s} {prob*100:5.1f}%  {bar}")

# 단색 이미지 (빨강, 초록, 파랑)
print("\n[단색 이미지 테스트]")
for color_name, color_rgb in [("빨강", (255, 0, 0)), ("초록", (0, 255, 0)), ("파랑", (0, 0, 255))]:
    solid_img = Image.fromarray(
        np.full((32, 32, 3), color_rgb, dtype=np.uint8)
    )
    results = predict(solid_img)
    top1_cls, top1_prob = results[0]
    print(f"  {color_name} 이미지 → Top-1: {top1_cls} ({top1_prob*100:.1f}%)")

# 체크포인트 있으면 로드해서 재테스트
ckpt_path = "./checkpoints/b0_cifar10_best.pth"
if os.path.exists(ckpt_path):
    print(f"\n[학습된 체크포인트 발견: {ckpt_path}]")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    print("  체크포인트 로드 완료 — 랜덤 이미지 재추론:")
    results = predict(random_img)
    for cls, prob in results:
        bar = "█" * int(prob * 40)
        print(f"    {cls:12s} {prob*100:5.1f}%  {bar}")
else:
    print(f"\n  (체크포인트 없음 — 학습 후 재실행하면 학습된 모델로 테스트 가능)")

print("\n✅ TEST 2 통과!")
print("\n🎉 모든 테스트 완료!")