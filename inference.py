#inference.py 학습된 모델로 판단 수행
#모델 로드 -> 정상 error 분포 계산 -> threshold 생성 -> 
# 새 이미지 입력 -> 정상 / 불량 판정 -> heatmap 생성
# ✅ 여기서 분포 확인

import numpy as np
import matplotlib.pyplot as plt
import torch
import os
from torch.utils.data import DataLoader
from torchvision import transforms

from src.datasets.mvtec_dataset import MVTecDataset
from src.models.autoencoder import AutoEncoder


print('\n----- Test Data ------')


device = (
    torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cuda")
    if torch.cuda.is_available()
    else torch.device("cpu")
)

print("Device:", device)

transforms = transforms.Compose([
    transforms.Resize((256,256)),
    transforms.ToTensor()
])

train_dataset = MVTecDataset(
    "data/capsule",
    transforms,
    phase="train"
)

loader = DataLoader(train_dataset , batch_size = 8)

# -----------------------
# model load
# -----------------------
model = AutoEncoder().to(device)

model.load_state_dict(
    torch.load("autoencoder.pth", map_location=device)
)

model.eval()

# -----------------------
# inference
# -----------------------

errors = []

with torch.no_grad():
    
    for images in loader:   # ✅ 여기 수정
        
        images = images.to(device)

        outputs = model(images)

        loss = torch.mean(
            (outputs - images) ** 2,
            dim=[1,2,3]
        )

        errors.extend(loss.cpu().numpy())

print("Normal samples:", len(errors))
print("Done!")

threshold = np.percentile(errors , 95)
print("threshold : " , threshold)


plt.hist(errors, bins=50)
plt.title("Normal Error Distribution")
plt.xlabel("Reconstruction Error")
plt.ylabel("Count")
plt.savefig("results/normal_error_distribution.png")
plt.close()

print("\n--- Test inference ----")

test_dataset = MVTecDataset(
    "data/capsule",
    transforms,
    phase="test"
)

test_loader = DataLoader(test_dataset , batch_size = 1)

os.makedirs("results" , exist_ok= True)

index = 0

with torch.no_grad():
    for images in test_loader:

        images = images.to(device)
        outputs = model(images)

        error = torch.mean(
            (outputs - images) ** 2 , dim = [1,2,3]
        ).item()

        if error > threshold:
            status = "Anomaly"
            print(f"🚨 Anomaly detected | error={error:.6f}")
        
        else:
            status = "Normal"
            print(f"✅ Normal | error={error:.6f}")
        # -----------------------
        error_map = torch.mean(
            (outputs - images) ** 2,
            dim=1,
            keepdim=True
        )

        heatmap = error_map[0].cpu().squeeze().numpy()

        plt.imshow(heatmap, cmap="jet")
        plt.colorbar()
        plt.title(f"{status} | error={error:.6f}")
        plt.savefig(f"results/result_{index}_{status}.png")
        plt.close()

        index += 1

print("\nInference Completed.")

