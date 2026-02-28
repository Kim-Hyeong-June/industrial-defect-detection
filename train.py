import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from src.datasets.mvtec_dataset import MVTecDataset
from src.models.autoencoder import AutoEncoder

#device = "cuda" if torch.cuda.is_available() else "cpu"

device = (
    torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cpu")
)

transform = transforms.Compose([
    transforms.Resize((256,256)),
    transforms.ToTensor()
])

dataset = MVTecDataset(
    "data/capsule",
    transform
)

# torch.Size([4, 3, 256, 256])
loader = DataLoader(dataset, batch_size=4, shuffle=True)

model = AutoEncoder().to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
epochs = 50

# 학습 초반에는 모델이 MSE Loss를 최소화하기 위해 평균 픽셀 값을 출력하는 
# collapse 현상이 발생하였다.
# epoch 수를 증가시키면서 데이터의 공간적 구조와 패턴을 점진적으로 
# 학습하여 정상적인 reconstruction 결과를 얻을 수 있었다.
for epoch in range(epochs):
    model.train()
    total_loss = 0

    for images in loader:
        images = images.to(device)

        outputs = model(images)
        loss = criterion(outputs, images)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    avg_loss = total_loss / len(loader)

    print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.6f}")

# ✅ 학습 끝난 후 저장
# industrial-defect-detection/autoencoder.pth   ✅ 여기

torch.save(model.state_dict(), "autoencoder.pth")
print("Model saved!")
